"""train.csv -> data/sft_train.jsonl + data/sft_val.jsonl (формат messages, тот же промпт, что в сервисе).

python scripts/prepare_data.py [--val 0.1] [--extra data/synthetic.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# подсказка «откуда число ученика» — только при ответе: дообучение на ней не дало выигрыша (см. SOLUTION.md)
import os  # noqa: E402
os.environ.setdefault("ORIGIN_HINT", "0")

from app.leak import is_same_answer, leaks_answer  # noqa: E402
from app.tutor import build_messages, reference_json  # noqa: E402


def good(row: dict) -> bool:
    if not row.get("ref_diagnosis") or not row.get("ref_hints"):
        return False
    hints = [h for h in row["ref_hints"].split("|") if h.strip()]
    if not 1 <= len(hints) <= 4:
        return False
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return True
    text = " ".join([row["ref_diagnosis"], row["ref_hints"], row["ref_check"]])
    return not leaks_answer(text, row["correct_answer"], row["task"])


def to_example(row: dict) -> dict:
    return {"messages": [*build_messages(row, []),
                         {"role": "assistant", "content": reference_json(row)}]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--extra", action="append", default=[], help="доп. CSV того же формата (синтетика)")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    extra = []
    for p in args.extra:  # синтетика идёт только в обучение — val.csv остаётся прежним
        with open(p, encoding="utf-8") as f:
            extra += [r for r in csv.DictReader(f) if good(r)]
    kept = [r for r in rows if good(r)]
    print(f"всего {len(rows)}, оставлено {len(kept)} (отброшено {len(rows) - len(kept)})")

    # val разбиваем по темам частично: держим 3 темы целиком вне train — имитация «новых тем»
    random.seed(args.seed)
    topics = sorted({r["topic"] for r in kept})
    held_topics = set(random.sample(topics, k=min(3, len(topics))))
    rest = [r for r in kept if r["topic"] not in held_topics]
    random.shuffle(rest)
    n_val = int(len(rest) * args.val)
    val = rest[:n_val] + [r for r in kept if r["topic"] in held_topics]
    train = rest[n_val:] + extra
    random.shuffle(train)
    if extra:
        print(f"+ синтетика: {len(extra)}")

    for name, part in (("sft_train", train), ("sft_val", val)):
        out = ROOT / "data" / f"{name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(to_example(r), ensure_ascii=False) + "\n")
        print(f"{out.relative_to(ROOT)}: {len(part)}")
    # train-часть в CSV — пул few-shot для честной оценки на val (POOL_CSV=data/pool_train.csv)
    with (ROOT / "data" / "pool_train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(train[0].keys()))
        w.writeheader()
        w.writerows(train)
    # val ещё и в CSV — чтобы гонять по нему бенч и своего судью
    with (ROOT / "data" / "val.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(val[0].keys()))
        w.writeheader()
        w.writerows(val)
    print("отложенные темы:", ", ".join(sorted(held_topics)))

    # Вариант «как в сервисе» (FEWSHOT_K=2 + порог похожести): половина примеров — с 2 похожими
    # задачами той же темы в промпте (учимся переносить объяснение), половина — без примеров
    # (так сервис отвечает на новые темы: учимся разбирать ошибку самостоятельно).
    from app.tutor import _words
    pool = [dict(r, _w=_words(r["task"])) for r in train]
    out = ROOT / "data" / "sft_train_fs.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in train:
            shots = []
            if random.random() < 0.5:
                q = _words(r["task"])
                cands = [p for p in pool if p["language"] == r["language"] and p["task"] != r["task"]
                         and p["topic"] == r["topic"] and p["is_correct"] == r["is_correct"]]
                cands.sort(key=lambda p: len(q & p["_w"]) / (len(q | p["_w"]) or 1), reverse=True)
                shots = cands[:2]
            ex = {"messages": [*build_messages(r, shots),
                               {"role": "assistant", "content": reference_json(r)}]}
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{out.relative_to(ROOT)}: {len(train)} (с примерами в промпте)")


if __name__ == "__main__":
    main()
