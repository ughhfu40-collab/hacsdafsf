"""Запасной путь дообучения без Soup: TRL + PEFT (LoRA) на data/sft_train.jsonl -> ./merged.

Модель грузится в исходной архитектуре (Qwen3.5 опубликована как image-text-to-text),
LoRA вешается только на языковую часть. Сохранённая папка имеет ту же структуру, что
оригинал, поэтому convert_hf_to_gguf.py из llama.cpp конвертирует её без правок.

  python scripts/train_trl.py --epochs 3 --out ./merged
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, AutoTokenizer

BASE = "Qwen/Qwen3.5-0.8B"


DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_model():
    if DEVICE == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    else:
        dtype = torch.bfloat16 if DEVICE == "mps" else torch.float32
    kw = dict(dtype=dtype)
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(BASE, **kw)
    except (ValueError, KeyError, ImportError):
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(BASE, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft_train.jsonl")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--out", default="./merged")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=-1)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    model = load_model().to(DEVICE)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # только линейные слои языковой модели (не vision-энкодер)
    lora = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.data, split="train")

    def encode(ex):
        msgs = ex["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        full = prompt + msgs[-1]["content"] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False)["input_ids"][: args.max_len]
        labels = [-100] * len(p_ids) + ids[len(p_ids):]  # учим только ответ репетитора
        return {"input_ids": ids, "labels": labels[: len(ids)]}

    ds = ds.map(encode, remove_columns=ds.column_names)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id or 0
        return {
            "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
        }

    from transformers import Trainer, TrainingArguments
    targs = TrainingArguments(
        output_dir="./trl-out", num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        max_steps=args.max_steps, lr_scheduler_type="cosine",
        warmup_steps=10, logging_steps=int(os.getenv("LOG_STEPS", "20")), save_strategy="no", report_to=[],
        bf16=DEVICE == "cuda" and torch.cuda.is_bf16_supported(), fp16=False,
        remove_unused_columns=False, seed=42)
    Trainer(model=model, args=targs, train_dataset=ds, data_collator=collate).train()

    merged = model.merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    try:
        AutoProcessor.from_pretrained(BASE).save_pretrained(args.out)
    except Exception:  # noqa: BLE001 — процессор нужен только для полноты папки
        pass
    print(json.dumps({"saved": args.out}))


if __name__ == "__main__":
    main()
