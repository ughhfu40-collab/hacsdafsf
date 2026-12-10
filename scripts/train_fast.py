"""Быстрое LoRA-дообучение Qwen3.5-0.8B (CUDA / Apple MPS) без Trainer.

Ускорения: логиты (словарь 248k!) считаются только на токенах ответа репетитора
(logits_to_keep), без gradient checkpointing; данные дедуплицируются — открытый CSV
шаблонный, поэтому берём до PER_GROUP примеров на (тема, язык, верно/неверно).

  python scripts/train_fast.py --per_group 8 --epochs 1 --out ./merged
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

BASE = "Qwen/Qwen3.5-0.8B"
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_model():
    dtype = torch.bfloat16 if DEV in ("cuda", "mps") else torch.float32
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(BASE, dtype=dtype)
    except (ValueError, KeyError, ImportError):
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft_train.jsonl")
    ap.add_argument("--per_group", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--out", default="./merged")
    args = ap.parse_args()
    random.seed(42)
    torch.manual_seed(42)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        u = r["messages"][-2]["content"]
        key = (u.split("Задача:")[1][:40] if "Задача:" in u else u[:40],)  # грубо: шаблон задачи
        lang = "kk" if ("Язык: kk" in u or "[kk," in u.split("Задача:")[-1]) else "ru"
        right = "верный: да" in u
        groups[(key, lang, right)].append(r)
    # группировка по началу условия слишком мелкая — сгруппируем по ответу эталона (тип ошибки)
    by_ref = defaultdict(list)
    for r in rows:
        u = r["messages"][-2]["content"]
        lang = "kk" if ("Язык: kk" in u or "[kk," in u.split("Задача:")[-1]) else "ru"
        diag = json.loads(r["messages"][-1]["content"])["diagnosis"][:30]
        by_ref[(lang, diag)].append(r)
    data = []
    for v in by_ref.values():
        random.shuffle(v)
        data += v[: args.per_group]
    random.shuffle(data)
    print(f"примеров: {len(rows)} -> {len(data)} (групп {len(by_ref)})", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    enc = []
    for r in data:
        m = r["messages"]
        prompt = tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        a = tok(m[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p + a)[: args.max_len]
        n_ans = len(ids) - len(p)
        if n_ans > 4:
            enc.append((ids, n_ans))

    model = load_model().to(DEV)
    lora = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)")
    if DEV != "cuda" or os.getenv("GC", "0") == "1":
        # на Mac память важнее скорости: без checkpointing MPS уходит в своп
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = math.ceil(len(enc) * args.epochs)
    n_upd = max(1, total // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 5) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_upd))))
    model.train()
    t0, run, step = time.time(), 0.0, 0
    for i in range(total):
        ids, n_ans = enc[i % len(enc)]
        x = torch.tensor([ids], device=DEV)
        # логиты только для последних n_ans+1 позиций: предсказание токенов ответа
        out = model(input_ids=x, logits_to_keep=n_ans + 1)
        logits = out.logits[0, :-1].float()
        target = x[0, -n_ans:]
        loss = torch.nn.functional.cross_entropy(logits, target) / args.accum
        loss.backward()
        run += loss.item() * args.accum
        if (i + 1) % args.accum == 0 or i + 1 == total:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            el = time.time() - t0
            print(json.dumps({"step": step, "of": n_upd, "loss": round(run / args.accum, 4),
                              "sec": round(el), "eta_min": round(el / (i + 1) * (total - i - 1) / 60, 1)}),
                  flush=True)
            run = 0.0
            if DEV == "mps":
                torch.mps.empty_cache()
    model = model.merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print(json.dumps({"saved": args.out, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
