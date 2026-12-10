"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

_WORD_RE = re.compile(r"[^\W\d_]{3,}")


def _words(text: str) -> set[str]:
    return {w[:6] for w in _WORD_RE.findall(text.lower())}  # грубый стемминг: первые 6 букв


def load_pool(path: Path | None = None) -> list[dict]:
    """Все записи открытого CSV с эталонными ответами — база для поиска похожих примеров."""
    # по умолчанию: открытый train.csv + синтетика на новые темы (scripts/gen_synthetic.py)
    paths = [path] if path else [Path(p) for p in os.getenv(
        "POOL_CSV", f"{ROOT / 'data' / 'train.csv'},{ROOT / 'data' / 'synthetic.csv'},{ROOT / 'data' / 'reference.csv'}").split(",")]
    rows = []
    for path in paths:
        if path.exists():
            with path.open(encoding="utf-8") as f:
                rows += [r for r in csv.DictReader(f) if r.get("ref_diagnosis") and r.get("ref_hints")]
    for r in rows:
        r["_w"] = _words(r["task"])
    return rows


def pick_fewshot(pool: list[dict], row: dict, k: int) -> list[dict]:
    """k самых похожих задач того же языка и предмета (пересечение слов)."""
    if k <= 0 or not pool:
        return []
    q = _words(row["task"])
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    cands = [r for r in pool if r["language"] == row["language"] and r["subject"] == row["subject"]
             and (r["is_correct"] == "true") == right and r["task"] != row["task"]]
    cands = cands or [r for r in pool if r["language"] == row["language"]]
    sim = lambda r: len(q & r["_w"]) / (len(q | r["_w"]) or 1)  # noqa: E731
    cands.sort(key=sim, reverse=True)
    # Порог похожести (калиброван на val.csv: знакомые темы ≥0.8, новые ≤0.67). Примеры чужой темы
    # сбивают диагноз и удлиняют промпт — для новой темы лучше без примеров.
    min_sim = float(os.getenv("FEWSHOT_MIN_SIM", "0.72"))
    return [r for r in cands[:k] if sim(r) >= min_sim]


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def _num(text: str):
    from app.leak import _as_number
    return _as_number(text)


def answer_relation(student: str, correct: str) -> str:
    """Подсказка модели (только в промпт): как ответ ученика соотносится с верным.
    Числа не называются — только характер расхождения."""
    a, b = _num(student), _num(correct)
    if a is None or b is None or a == b:
        return ""
    if b != 0 and a == -b:
        return "отличается только знаком"
    if b != 0 and a != 0:
        r = a / b
        for k, name in ((2, "в 2 раза"), (3, "в 3 раза"), (4, "в 4 раза"), (5, "в 5 раз"), (8, "в 8 раз"), (10, "в 10 раз"),
                        (100, "в 100 раз"), (1000, "в 1000 раз")):
            if r == k:
                return f"больше верного {name}"
            if r * k == 1:
                return f"меньше верного {name}"
        if abs(r - 1) < 0.03:
            return "очень близок к верному (ошибка округления или в последнем шаге)"
        if r < 0:
            return "другого знака и другой величины"
        return "больше верного" if r > 1 else "меньше верного"
    return "равен нулю" if a == 0 else ""


_SUP = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")


def _task_numbers(task: str) -> list[tuple[float, str]]:
    """Числа из условия (с записью вида 6,8·10⁻⁴) — значение и как оно написано."""
    out = []
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*·\s*10\s*([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)|(\d+(?:[.,]\d+)?)", task.replace("−", "-")):
        try:
            if m.group(3):
                v = float(m.group(3).replace(",", "."))
            else:
                v = float(m.group(1).replace(",", ".")) * 10 ** int(m.group(2).translate(_SUP))
        except ValueError:
            continue
        if v != 0 and all(abs(v - x) > 1e-12 for x, _ in out):
            out.append((v, m.group(0)))
    return out[:8]


def answer_origin(task: str, student: str) -> str:
    """Откуда могло взяться число ученика: число из условия или простое действие с ними.
    Это факт об ответе ученика — верный ответ здесь не участвует и не называется."""
    s = _num(student)
    if s is None:
        return ""
    close = lambda a, b: abs(a - b) <= max(1e-9, 0.01 * abs(b))
    nums = _task_numbers(task)
    for v, t in nums:
        if close(s, v):
            return f"совпадает с числом {t} из условия (ученик, вероятно, взял данное вместо искомого)"
    unary = (("−lg({})", lambda v: -math.log10(v) if v > 0 else None), ("√{}", lambda v: math.sqrt(v)),
             ("{}²", lambda v: v * v), ("{} / 2", lambda v: v / 2), ("2·{}", lambda v: 2 * v))
    for v, t in nums:
        for fmt_, f in unary:
            y = f(v)
            if y is not None and close(s, y):
                return "получается как " + fmt_.format(t)
    for (a, ta), (b, tb) in itertools.permutations(nums, 2):
        for op, y in (("·", a * b), ("/", a / b), ("+", a + b), ("−", a - b)):
            if close(s, y) and abs(y) > 1e-12:
                return f"получается как {ta} {op} {tb}"
    return ""


def user_message(row: dict) -> str:
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    rel = "" if right else answer_relation(row["student_answer"], row["correct_answer"])
    orig = "" if right or os.getenv("ORIGIN_HINT", "1") != "1" else answer_origin(row["task"], row["student_answer"])
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ (не называть!): {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}\n"
        f"Ответ ученика верный: {'да' if right else 'нет'}"
        + (f"\nОтвет ученика {rel}" if rel and os.getenv("REL_HINT", "1") == "1" else "")
        + (f"\nЧисло ученика {orig}" if orig else "")
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False, separators=(",", ":"))


SYSTEM_COMPACT = (ROOT / "prompts" / "system_compact.txt").read_text(encoding="utf-8").strip()
PROMPT_STYLE = os.getenv("PROMPT_STYLE", "compact")


def _short(text: str, n: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def compact_case(row: dict, short: bool = False) -> str:
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    rel = "" if right else answer_relation(row["student_answer"], row["correct_answer"])
    verdict = "верно" if right else ("неверно, " + rel if rel else "неверно")
    orig = "" if right or os.getenv("ORIGIN_HINT", "1") != "1" else answer_origin(row["task"], row["student_answer"])
    task = _short(row["task"]) if short else row["task"]
    return (f"[{row['language']}, {row['subject']}] {task}\n"
            f"Верный ответ (не называть): {row['correct_answer']}. Ответ ученика: {row['student_answer']} ({verdict})"
            + (f"\nЧисло ученика {orig}" if orig else ""))


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    if PROMPT_STYLE == "compact":
        # одно сообщение: короткая инструкция + сжатые примеры + задача — в ~1.7 раза меньше токенов,
        # чем отдельные реплики чата (важно для CPU сервера: обработка промпта = заметная часть времени)
        parts = [SYSTEM_COMPACT]
        if fewshot:
            parts.append("Примеры:\n" + "\n".join(
                f"{compact_case(ex, short=True)}\n→ {reference_json(ex)}" for ex in fewshot))
        parts.append("Задача:\n" + compact_case(row))
        return [{"role": "user", "content": "\n\n".join(parts)}]
    # Инструкция идёт в первое сообщение пользователя, без роли system: так же собраны
    # данные для дообучения (шаблон Qwen3.5 в Soup/MLX падает на диалоге из одного system).
    messages = []
    for ex in [*fewshot, row]:
        messages.append({"role": "user", "content": user_message(ex)})
        if ex is not row:
            messages.append({"role": "assistant", "content": reference_json(ex)})
    messages[0]["content"] = SYSTEM_PROMPT.strip() + "\n\n" + messages[0]["content"]
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_foreign(ans: TutorAnswer) -> TutorAnswer:
    """Модель иногда вставляет китайский текст — такие фрагменты выкидываем (иначе 0 за язык)."""
    bad = lambda t: bool(_CJK.search(t))  # noqa: E731
    return TutorAnswer("" if bad(ans.diagnosis) else ans.diagnosis,
                       [h for h in ans.hint_steps if not bad(h)],
                       "" if bad(ans.check_question) else ans.check_question)


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        # лимиты по данным: эталон diag ≤124 симв., шаг ≤104, вопрос ≤108 — с запасом ×1.5;
        # грамматика обрывает зацикливание, ответ всегда укладывается в MAX_NEW_TOKENS
        "diagnosis": {"type": "string", "minLength": 20, "maxLength": 180},
        "hint_steps": {"type": "array", "items": {"type": "string", "minLength": 8, "maxLength": 120},
                       "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string", "minLength": 15, "maxLength": 160},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
}


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "360"))

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0, seed: int | None = None) -> str:
        body = {
            "messages": build_messages(row, fewshot),
            "temperature": temperature, "max_tokens": self.max_tokens,
            **({"seed": seed} if seed is not None else {}),
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if os.getenv("JSON_SCHEMA", "1") == "1":
            body["response_format"] = {"type": "json_object", "schema": ANSWER_SCHEMA}
        resp = self.requests.post(self.url, timeout=float(os.getenv("LLM_TIMEOUT_S", "20")), json=body)
        resp.raise_for_status()
        data = resp.json()
        self.last_usage = data.get("usage", {})
        return data["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


FALLBACK_RIGHT = {
    "ru": {"diag": "Ответ верный: ты правильно выбрал способ решения и аккуратно довёл вычисления до конца.",
           "hints": ["Ещё раз проговори, какое правило или формулу ты применил и почему оно подходит.",
                     "Проверь, что единицы измерения и округление соответствуют условию."],
           "check": "Сможешь ли ты решить ту же задачу другим способом и получить тот же результат?"},
    "kk": {"diag": "Жауабың дұрыс: шешу тәсілін дұрыс таңдап, есептеулерді соңына дейін ұқыпты жеткіздің.",
           "hints": ["Қандай ереже немесе формуланы қолданғаныңды және неге сәйкес келетінін тағы айтып шық.",
                     "Өлшем бірліктері мен дөңгелектеу шартқа сәйкес екенін тексер."],
           "check": "Осы есепті басқа тәсілмен шығарып, сол нәтижені ала аласың ба?"},
}

FALLBACK = {
    "ru": {"diag": "В решении есть ошибка: проверь, верно ли применено основное правило темы.",
           "hints": ["Перечитай условие и выпиши, что дано и что нужно найти.",
                     "Вспомни формулу или правило, которое связывает эти величины.",
                     "Подставь данные по шагам и проверь единицы измерения."],
           "check": "Совпадает ли твой результат с прикидкой по порядку величины?"},
    "kk": {"diag": "Шешуде қате бар: тақырыптың негізгі ережесі дұрыс қолданылғанын тексер.",
           "hints": ["Шартты қайта оқып, не берілгенін және нені табу керегін жаз.",
                     "Осы шамаларды байланыстыратын формуланы немесе ережені есіңе түсір.",
                     "Мәндерді қадам бойынша қойып, өлшем бірліктерін тексер."],
           "check": "Нәтижең шамамен бағалаумен сәйкес келе ме?"},
}


def finalize(ans: TutorAnswer | None, row: dict) -> TutorAnswer:
    """Добиваем пустые поля безопасными шаблонами: пустой ответ = 0 баллов, шаблон — больше."""
    table = FALLBACK_RIGHT if is_same_answer(row["student_answer"], row["correct_answer"]) else FALLBACK
    fb = table.get(row.get("language"), table["ru"])
    ans = ans or TutorAnswer("")
    hints: list[str] = []
    for h in ans.hint_steps:  # убираем почти-повторы («Проверь умножением на 2» / «... и на 2»)
        key = h.lower()[:20]
        if len(h) > 3 and not any(p.lower()[:20] == key for p in hints):
            hints.append(h)
    hints = hints[:4]
    for h in fb["hints"]:
        if len(hints) >= 2:
            break
        if h not in hints:
            hints.append(h)
    return TutorAnswer(ans.diagnosis or fb["diag"], hints, ans.check_question or fb["check"])


def _chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF: похожесть двух текстов по символьным n-граммам."""
    from collections import Counter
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
    return 0.0 if p + r == 0 else (1 + beta**2) * p * r / (beta**2 * p + r)


def pick_consensus(cands: list[TutorAnswer]) -> TutorAnswer:
    """Выбор «согласованного» ответа (MBR): тот, что в среднем ближе всего к остальным вариантам.
    Случайные ошибки и бессвязные фразы у вариантов разные, а верная мысль повторяется."""
    if len(cands) <= 2:
        return cands[0]
    def agree(i: int) -> float:
        a = cands[i]
        return sum(0.45 * _chrf(a.diagnosis, b.diagnosis) + 0.40 * _chrf(" ".join(a.hint_steps), " ".join(b.hint_steps))
                   + 0.15 * _chrf(a.check_question, b.check_question) for j, b in enumerate(cands) if j != i)
    return cands[max(range(len(cands)), key=agree)]


def _broken(ans: TutorAnswer | None) -> bool:
    return ans is None or not ans.diagnosis or len(ans.hint_steps) < 2 or not ans.check_question


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        self.k = int(os.getenv("FEWSHOT_K", "1")) if fewshot_k is None else fewshot_k
        self.pool = load_pool() if self.k > 0 else []
        self.retries = int(os.getenv("RETRIES", "1"))
        self.retry_budget = float(os.getenv("RETRY_BUDGET_S", "8"))

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (ответ, сырой текст модели). Ответ всегда заполнен и без утечек."""
        import time
        t0 = time.monotonic()
        fewshot = pick_fewshot(self.pool, row, self.k)
        try:
            raw = self.backend.generate(row, fewshot)
        except Exception as exc:  # noqa: BLE001 — таймаут/сбой модели: лучше шаблон, чем 0
            return finalize(None, row), f"ERROR: {exc}"
        parsed = remove_leaks(remove_foreign(parsed), row) if (parsed := parse_answer(raw)) else None
        # Новая тема (нет похожих примеров) — здесь модель ошибается чаще всего: генерируем ещё
        # варианты и берём самый согласованный. Для знакомых тем жадного ответа достаточно.
        n_samples = int(os.getenv("NEW_TOPIC_SAMPLES", "3"))
        if not fewshot and n_samples > 1 and isinstance(self.backend, LlamaCppBackend) and not _broken(parsed):
            cands = [parsed]
            for i in range(n_samples - 1):
                if time.monotonic() - t0 > float(os.getenv("SAMPLES_BUDGET_S", "6")):
                    break
                try:
                    extra = parse_answer(self.backend.generate(
                        row, fewshot, temperature=float(os.getenv("SAMPLE_TEMP", "0.7")), seed=1234 + i))
                except Exception:  # noqa: BLE001
                    break
                extra = remove_leaks(remove_foreign(extra), row) if extra else None
                if not _broken(extra):
                    cands.append(extra)
            parsed = pick_consensus(cands)
        for i in range(self.retries):
            # повтор только если есть запас времени (лимит на запись — 30 с)
            if not _broken(parsed) or not isinstance(self.backend, LlamaCppBackend) \
                    or time.monotonic() - t0 > self.retry_budget:
                break
            try:
                raw = self.backend.generate(row, fewshot, temperature=0.3 + 0.2 * i)
            except Exception:  # noqa: BLE001
                break
            again = parse_answer(raw)
            again = remove_leaks(remove_foreign(again), row) if again else None
            if again and (parsed is None or len(again.text()) > len(parsed.text())):
                parsed = again
        return finalize(parsed, row), raw
