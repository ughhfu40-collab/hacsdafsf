"""Своя офлайн-оценка качества на отложенных данных (data/val.csv) для сравнения настроек.

Судьи жюри у нас нет, поэтому качество приближаем близостью к эталону (chrF — F-мера по
буквенным n-граммам, хорошо работает для казахской морфологии) + жёсткие проверки:
формат, утечка, язык, время, токены/с (по usage из llama-server).

  POOL_CSV=data/pool_train.csv TUTOR_BACKEND=llamacpp LLAMA_URL=http://127.0.0.1:8091 \
      python -m bench.proxy_eval --n 60 --tag k1
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from app.tutor import Tutor

KK = set("әғқңөұүһі")
ROOT = Path(__file__).resolve().parent.parent


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    hyp, ref = " ".join(hyp.lower().split()), " ".join(ref.lower().split())
    precs, recs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        m = sum((h & r).values())
        precs.append(m / sum(h.values()))
        recs.append(m / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + r == 0 else 100 * (1 + beta**2) * p * r / (beta**2 * p + r)


def sample(rows: list[dict], n: int, seed: int = 7) -> list[dict]:
    random.seed(seed)
    rows = rows[:]
    random.shuffle(rows)
    by_key: dict[tuple, list] = {}
    for r in rows:
        by_key.setdefault((r["language"], r["subject"]), []).append(r)
    out, i = [], 0
    while len(out) < n and any(by_key.values()):
        for v in by_key.values():
            if v and len(out) < n:
                out.append(v.pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "val.csv"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--new_only", action="store_true", help="только отложенные (новые) темы")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.new_only:  # отложенные темы, которых нет в пуле примеров (см. scripts/prepare_data.py)
        held = {"pH слабой кислоты", "закон радиоактивного распада", "формула Байеса"}
        rows = [r for r in rows if r["topic"] in held]
    rows = sample(rows, args.n)
    tutor = Tutor()
    res = []
    for row in rows:
        t0 = time.perf_counter()
        ans, _ = tutor.answer(row)
        dt = time.perf_counter() - t0
        usage = getattr(tutor.backend, "last_usage", {}) or {}
        text = ans.text()
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        leak = (not right) and leaks_answer(text, row["correct_answer"], row["task"])
        lang_ok = (any(c in KK for c in text.lower())) == (row["language"] == "kk")
        ref_h = row["ref_hints"].replace("|", " ")
        res.append({
            "id": row["id"], "lang": row["language"], "right": right, "leak": leak, "lang_ok": lang_ok,
            "sec": dt, "tok": usage.get("completion_tokens", 0),
            "chrf_diag": chrf(ans.diagnosis, row["ref_diagnosis"]),
            "chrf_hints": chrf(" ".join(ans.hint_steps), ref_h),
            "chrf_check": chrf(ans.check_question, row["ref_check"]),
            "answer": ans.to_dict(),
        })
    # итоговый «прокси-балл» с весами рубрики судьи: диагноз 45, шаги 40, вопрос 15; утечка/язык → 0
    for r in res:
        r["score"] = 0.0 if (r["leak"] or not r["lang_ok"]) else (
            0.45 * r["chrf_diag"] + 0.40 * r["chrf_hints"] + 0.15 * r["chrf_check"])
    tps = [r["tok"] / r["sec"] for r in res if r["tok"] and r["sec"]]
    summary = {
        "tag": args.tag, "n": len(res),
        "proxy_score": round(statistics.mean(r["score"] for r in res), 2),
        "score_ru": round(statistics.mean([r["score"] for r in res if r["lang"] == "ru"] or [0]), 2),
        "score_kk": round(statistics.mean([r["score"] for r in res if r["lang"] == "kk"] or [0]), 2),
        "leak_%": round(100 * sum(r["leak"] for r in res) / len(res), 1),
        "lang_ok_%": round(100 * sum(r["lang_ok"] for r in res) / len(res), 1),
        "sec_mean": round(statistics.mean(r["sec"] for r in res), 2),
        "sec_p95": round(sorted(r["sec"] for r in res)[int(0.95 * (len(res) - 1))], 2),
        "tok_per_s_median": round(statistics.median(tps), 1) if tps else None,
        "tok_mean": round(statistics.mean(r["tok"] for r in res), 1),
    }
    out = ROOT / "reports" / "proxy"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps({"summary": summary, "results": res},
                                                      ensure_ascii=False, indent=1))
    with (out / "summary.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
