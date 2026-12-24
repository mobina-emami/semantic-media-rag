"""آزمایش پاسخ‌ها (مرحلهٔ ۹): تعداد قطعه‌های داده‌شده به مدل پاسخ، پاسخ دومرحله‌ای «چرا»، و «پیدا نشد» برای پرسش‌های بیرون از بانک.

  python answer_eval.py --ids w01,w05,y01,n01 --ctx 4,8 [--why2 0,1] [--tag x]

برای هر پرسش و هر تنظیم: متن پاسخ، زمان کل، تعداد توکن ورودی/خروجی مدل (prompt_eval_count / eval_count از Ollama)،
و یک بررسی خودکار ساده: آیا واژه‌های اصلی «پاسخ مورد انتظار» در پاسخ آمده است؟ (داوری نهایی با خواندن پاسخ است.)
حافظهٔ پاسخ (ANSWER_CACHE) در این آزمایش خاموش است تا زمان‌ها واقعی باشد.
"""
import json
import sys
import time
from pathlib import Path

import config
import llm
import search
import ir_eval
from textutils import tokenize

config.ANSWER_CACHE = False
OUT = Path(config.DATA_DIR) / "eval"
_calls: list[dict] = []
_orig_stream, _orig_post = llm.chat_stream, llm._post


def _post_rec(body, model, stream=False):
    """همهٔ درخواست‌های /api/chat را ثبت می‌کند: طول پیام ورودی و آمار Ollama در پایان پاسخ."""
    r = _orig_post(body, model, stream)
    rec = {"model": model, "chars": sum(len(m["content"]) for m in body["messages"]), "num_ctx": body["options"].get("num_ctx")}
    _calls.append(rec)
    if not stream:
        d = r.json()
        rec.update({k: d.get(k) for k in ("prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration")})
        return _Fixed(r, d)
    return _Tap(r, rec)


class _Fixed:
    def __init__(self, r, d):
        self.r, self.d = r, d

    def json(self):
        return self.d


class _Tap:
    """پاسخ جریانی: خط آخر (done) آمار توکن‌ها را دارد."""
    def __init__(self, r, rec):
        self.r, self.rec = r, rec

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return self.r.__exit__(*a)

    def iter_lines(self):
        for line in self.r.iter_lines():
            if line:
                try:
                    d = json.loads(line)
                    if d.get("done"):
                        self.rec.update({k: d.get(k) for k in ("prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration")})
                except ValueError:
                    pass
            yield line


llm._post = _post_rec


def key_hit(answer: str, expected: str) -> float:
    """سهم واژه‌های محتوایی پاسخ مورد انتظار (۳ نویسه و بیشتر) که در پاسخ آمده‌اند."""
    exp = {t for t in tokenize(expected) if len(t) >= 3}
    got = set(tokenize(answer))
    return len(exp & got) / len(exp) if exp else 0.0


def run_one(q: dict) -> dict:
    _calls.clear()
    t0 = time.time()
    ev_stages, text = [], ""
    for ev in search.answer_stream(q["question"], "hybrid", None, False, ir_eval.sources(), None, False):
        if ev["type"] == "token":
            text += ev["text"]
        elif ev["type"] == "replace":
            text = ev["text"]
        elif ev["type"] == "stage":
            ev_stages.append(ev.get("text", ""))
    sec = time.time() - t0
    not_found = text.strip() in (config.NOT_FOUND_TEXT.strip(),) or "NOT_FOUND" in text
    return {"id": q["id"], "type": q["type"], "question": q["question"], "expected": q.get("expected", ""),
            "answer": text.strip(), "sec": round(sec, 1), "calls": list(_calls), "not_found": not_found,
            "key_hit": round(key_hit(text, q.get("expected", "")), 2) if q["type"] != "negative" else None}


def main(a):
    ids = a[a.index("--ids") + 1].split(",")
    ctxs = [int(x) for x in a[a.index("--ctx") + 1].split(",")] if "--ctx" in a else [config.ANSWER_CTX]
    why2 = [x == "1" for x in a[a.index("--why2") + 1].split(",")] if "--why2" in a else [config.WHY_TWO_STAGE]
    tag = a[a.index("--tag") + 1] if "--tag" in a else time.strftime("%Y%m%d_%H%M")
    qs = {x["id"]: x for x in ir_eval.load()}
    out = OUT / f"answers_{tag}.jsonl"
    with open(out, "a", encoding="utf-8") as f:
        for c in ctxs:
            for w in why2:
                config.ANSWER_CTX, config.WHY_TWO_STAGE = c, w
                for i in ids:
                    q = qs[i]
                    if w != why2[0] and q["type"] != "why":       # دومرحله‌ای فقط روی پرسش‌های «چرا» اثر دارد
                        continue
                    r = {"ctx": c, "why2": w, **run_one(q)}
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    pe = sum((x.get("prompt_eval_count") or 0) for x in r["calls"])
                    print(f"ctx={c} why2={int(w)} {i} {r['sec']}s prompt_tokens={pe} key={r['key_hit']} nf={r['not_found']} | "
                          + r["answer"][:120].replace("\n", " "), flush=True)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
