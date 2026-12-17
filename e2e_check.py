"""آزمون سرتاسری (end-to-end) پروژه روی یک ویدیوی واقعی، از راه همان سایت (سرور باید روشن باشد).

  python e2e_check.py ingest "https://www.aparat.com/v/XXXX"     # لینک => دانلود => رونویسی => تصویر => ایندکس، با زمان هر مرحله
  python e2e_check.py dump   "https://www.aparat.com/v/XXXX"     # متن قطعه‌ها (گفتار و تصویر) برای نوشتن پرسش‌های ارزیابی
  python e2e_check.py eval   e2e_questions.json                  # Recall@1/5، MRR، nDCG@5 و زمان هر روش + کیفیت پاسخ LLM

فایل پرسش‌ها:
{"source": "https://www.aparat.com/v/XXXX",
 "items": [{"q": "...", "type": "fact|paraphrase|english|visual|negative", "time": [شروع, پایان] یا null,
            "keywords": ["واژه‌هایی که باید در پاسخ باشد"]}]}
type=negative: موضوعی که در ویدیو نیست؛ پاسخ درست «صحبت نشده» است (ضد توهم).
خروجی: data/e2e/*.json و گزارش Markdown در data/e2e/report_*.md
"""
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

import requests

import config
from textutils import normalize

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = os.getenv("E2E_URL", "http://127.0.0.1:8000").rstrip("/")
OUT = config.DATA_DIR / "e2e"
TOL = 20                      # ثانیه تلورانس بازهٔ زمانی
MODES = [("bm25", False), ("dense", False), ("hybrid", False), ("hybrid", True), ("hybrid_rerank", False), ("hybrid_rerank", True)]
ASK_MODE = os.getenv("E2E_ASK_MODE", "hybrid")                 # حالت پیش‌فرض سایت (v4.13): ترکیبی بدون گسترش
ASK_EXPAND = os.getenv("E2E_ASK_EXPAND", "0") == "1"
_SPEAKER = re.compile(r"(?<![A-Za-z])[A-Z][a-z]{2,}, ?\d")       # «Ali, 04:14»: نام گوینده‌ای که در ویدیو نیست
COPY_CHARS = 80                                                 # پاسخی که ۸۰ نویسهٔ پشت‌سرهم از یک منبع را کپی کرده و بلند است = رونوشت، نه پاسخ


def _copied(ans, sources):
    """پاسخ به‌جای جواب، تکهٔ بلندی از متن منبع است؟"""
    a = _norm(ans)
    if len(a) < 250:
        return False
    for s in sources or []:
        t = _norm(s.get("snippet") or "")
        for i in range(0, max(0, len(t) - COPY_CHARS), 20):
            if t[i:i + COPY_CHARS] in a:
                return True
    return False
NOT_FOUND_HINTS = ("صحبت نشده", "گفته نشده", "اشاره نشده", "NOT_FOUND", "مطرح نشده", "اطلاعاتی", "پیدا نشد")


def _get(path, **kw):
    r = requests.get(BASE + path, timeout=kw.pop("timeout", 30), **kw)
    r.raise_for_status()
    return r.json()


def _post(path, body, timeout=600):
    r = requests.post(BASE + path, json=body, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"{path} {r.status_code}: {r.text[:300]}")
    return r.json()


def _key(url):
    import hashlib
    return hashlib.sha1(url.encode()).hexdigest()[:12]


def _save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def server_info():
    try:
        m = _get("/api/models")
    except Exception as e:
        sys.exit(f"❌ سرور روی {BASE} در دسترس نیست ({e}). اول سرور را روشن کنید.")
    print(f"✅ سرور: {BASE}  | نسخهٔ جستجو: {m.get('version', '?')}")
    return m


# ------------------------------------------------------------------ ingest
def ingest(url, force=False):
    info = server_info()
    rep = {"url": url, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "models": info, "stages": [], "checks": {}}
    # مرحلهٔ ۱-۲: لینک‌یابی (ریجکس + LLM) روی HTML همان صفحه
    try:
        import crawler
        import media_finder
        t0 = time.time()
        html = crawler.fetch(url)
        cands = media_finder.collect_candidates(html, url)[1] if html else []
        rep["checks"]["link_finder"] = {"html": bool(html), "candidates": [c["url"] for c in cands][:10],
                                        "seconds": round(time.time() - t0, 1)}
        print(f"🔗 لینک‌یابی روی HTML صفحه: {len(cands)} لینک ویدیو/صوت ({time.time() - t0:.1f} ث)")
        for c in cands[:5]:
            print("    ", c["url"])
    except Exception as e:
        rep["checks"]["link_finder"] = {"error": str(e)[:200]}
        print(f"⚠️ لینک‌یابی: {e}")
    lib = {v["source"]: v for v in _get("/api/library")}
    if url in lib:
        if not force:
            sys.exit("⚠️ این ویدیو قبلاً پردازش شده. برای آزمون کامل از اول:  python e2e_check.py ingest URL --force")
        print("🗑 حذف نسخهٔ قبلی برای آزمون از اول...")
        _post("/api/delete", {"source": url})
    job = _post("/api/ingest", {"source": url, "visual": True})
    jid, t_start, last_stage, seen = job["id"], time.time(), None, 0
    print(f"▶️ کار {jid} شروع شد")
    while True:
        time.sleep(2)
        j = next((x for x in _get("/api/jobs?log=400") if x["id"] == jid), None)
        if not j:
            continue
        now = time.time() - t_start
        if j["stage"] != last_stage:
            if rep["stages"]:
                rep["stages"][-1]["seconds"] = round(now - rep["stages"][-1]["at"], 1)
            rep["stages"].append({"stage": j["stage"], "at": round(now, 1)})
            print(f"  [{now:7.1f} ث] مرحله: {j['stage']}")
            last_stage = j["stage"]
        log = j.get("log") or []
        for line in log[seen:] if len(log) >= seen else log:
            if any(s in line for s in ("🖼", "⚠️", "❌", "🗂", "📥", "🔗")):
                print("     ", line[:140])
        seen = len(log)
        if j["status"] != "running":
            break
    total = time.time() - t_start
    if rep["stages"] and "seconds" not in rep["stages"][-1]:
        rep["stages"][-1]["seconds"] = round(total - rep["stages"][-1]["at"], 1)
    rep.update(status=j["status"], final_stage=j["stage"], total_seconds=round(total, 1), log_tail=(j.get("log") or [])[-30:])
    lib = {v["source"]: v for v in _get("/api/library")}
    rep["library"] = lib.get(url)
    tf = config.TRANSCRIPT_DIR / f"{_key(url)}.json"
    if tf.exists():
        segs = json.loads(tf.read_text(encoding="utf-8")).get("segments", [])
        dur = segs[-1]["end"] if segs else 0
        tr = sum(s.get("seconds", 0) for s in rep["stages"] if "رونویسی" in s["stage"])
        vis = sum(s.get("seconds", 0) for s in rep["stages"] if "تصویر" in s["stage"])
        rep["audio"] = {"duration_sec": round(dur, 1), "segments": len(segs), "words": sum(len(s["text"].split()) for s in segs),
                        "transcribe_sec": round(tr, 1), "rtf": round(tr / dur, 2) if dur else None, "visual_wait_sec": round(vis, 1)}
    p = _save(f"ingest_{_key(url)}.json", rep)
    print(f"\n{'✅' if j['status'] == 'done' else '❌'} وضعیت: {j['status']} — {j['stage']}")
    print(f"⏱ کل زمان: {total / 60:.1f} دقیقه")
    if rep.get("audio"):
        a = rep["audio"]
        print(f"🎙 طول صدا {a['duration_sec'] / 60:.1f} دقیقه، {a['segments']} جمله، {a['words']} واژه؛ "
              f"رونویسی {a['transcribe_sec']:.0f} ث (RTF={a['rtf']}: هر دقیقه صدا ≈ {(a['rtf'] or 0) * 60:.0f} ثانیه)")
    if rep.get("library"):
        print(f"🗂 قطعه‌ها: {rep['library'].get('speech_chunks')} گفتار، {rep['library'].get('visual_chunks')} تصویر")
    print(f"📄 جزئیات: {p}")


# ------------------------------------------------------------------ dump
def dump(url):
    server_info()
    ch = _get("/api/chunks", params={"source": url})
    if not ch:
        sys.exit("قطعه‌ای پیدا نشد (اول ingest).")
    lines = []
    for c in ch:
        al = "; ".join(" = ".join(str(x) for x in a if x) for a in c.get("aliases") or [])
        lines.append(f"[{c['kind']} {c['start']:.0f}-{c['end']:.0f}] {c['text']}" + (f"\n   واژه‌ها: {al}" if al else ""))
    txt = "\n\n".join(lines)
    p = OUT / f"chunks_{_key(url)}.txt"
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\n📄 {len(ch)} قطعه => {p}")


# ------------------------------------------------------------------ eval
def _rel(hit, src, tr):
    if hit["url"] != src:
        return False
    return True if not tr else (hit["start"] <= tr[1] + TOL and hit["end"] >= tr[0] - TOL)


def _pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else 0


def _norm(t):
    return normalize(t).replace("آ", "ا").lower()


def evaluate(qfile):
    info = server_info()
    spec = json.loads(Path(qfile).read_text(encoding="utf-8"))
    src, items = spec["source"], spec["items"]
    pos = [it for it in items if it.get("type") != "negative"]
    res = {"source": src, "version": info.get("version"), "date": time.strftime("%Y-%m-%d %H:%M"), "modes": {}, "per_question": []}
    print(f"\n📊 بازیابی: {len(pos)} پرسش مثبت × {len(MODES)} روش (k=5، کل کتابخانه)")
    per_q = {i: {"q": it["q"], "type": it.get("type", "")} for i, it in enumerate(items)}
    for mode, exp in ([] if os.getenv("E2E_ASK_ONLY") == "1" else MODES):     # E2E_ASK_ONLY=1: فقط پاسخ‌ها
        name = mode + ("+expand" if exp else "")
        r1, r5, rr, nd, ms = [], [], [], [], []
        for i, it in enumerate(items):
            if it.get("type") == "negative":
                continue
            try:
                out = _post("/api/retrieve", {"question": it["q"], "mode": mode, "k": 5, "expand": exp})
            except Exception as e:
                print(f"  ❌ {name}: {it['q'][:40]}: {e}")
                continue
            rels = [1 if _rel(h, src, it.get("time")) else 0 for h in out["hits"]]
            first = next((k + 1 for k, r in enumerate(rels) if r), None)
            r1.append(1 if rels[:1] == [1] else 0)
            r5.append(1 if first else 0)
            rr.append(1 / first if first else 0)
            dcg = sum(r / math.log2(k + 2) for k, r in enumerate(rels))
            idcg = sum(1 / math.log2(k + 2) for k in range(sum(rels)))      # همین تعداد نتیجهٔ درست در بهترین چینش
            nd.append(dcg / idcg if idcg else 0)
            ms.append(out["ms"])
            per_q[i][name] = {"rank": first, "ms": out["ms"],
                              "top": [f"{h['kind']}@{h['start']:.0f}s {h['score']}" + (" ✓" if r else "") for h, r in zip(out["hits"], rels)]}
        n = max(1, len(r5))
        res["modes"][name] = {"R@1": sum(r1) / n, "R@5": sum(r5) / n, "MRR": sum(rr) / n, "nDCG@5": sum(nd) / n,
                              "p50_ms": statistics.median(ms) if ms else 0, "p95_ms": _pct(ms, 95)}
        m = res["modes"][name]
        print(f"  {name:<22} R@1={m['R@1']:.2f}  R@5={m['R@5']:.2f}  MRR={m['MRR']:.2f}  nDCG@5={m['nDCG@5']:.2f}  "
              f"زمان p50={m['p50_ms'] / 1000:.1f}ث p95={m['p95_ms'] / 1000:.1f}ث")
    ask_name = ASK_MODE + ("+expand" if ASK_EXPAND else "")
    print(f"\n💬 پاسخ کامل (حالت پیش‌فرض سایت: {ask_name}) برای {len(items)} پرسش")
    ans_ok, neg_ok, ans_ms, halluc = [], [], [], []
    for i, it in enumerate(items):
        t0 = time.time()
        try:
            out = _post("/api/ask", {"question": it["q"], "mode": ASK_MODE, "expand": ASK_EXPAND, "k": 5, "clean": False}, timeout=900)
        except Exception as e:
            print(f"  ❌ {it['q'][:50]}: {e}")
            continue
        sec = time.time() - t0
        ans_ms.append(sec * 1000)
        a = out.get("answer", "")
        nf = any(h in a for h in NOT_FOUND_HINTS) and len(a) < 120
        copied = _copied(a, out.get("sources"))
        speaker = bool(_SPEAKER.search(a))
        why = []
        if it.get("type") == "negative":
            good = nf
            neg_ok.append(good)
            if not nf:
                why.append("توهم: پاسخ به پرسش بی‌ربط")
        else:
            kws = it.get("keywords") or []
            good = (not nf) and (not kws or any(_norm(k) in _norm(a) for k in kws)) and not copied and not speaker
            ans_ok.append(good)
            why += (["«صحبت نشده» با وجود جواب"] if nf else []) + (["کپی متن به‌جای پاسخ"] if copied else [])
        if speaker:
            why.append("توهم: نام گوینده")
        halluc.append(bool(speaker or (it.get("type") == "negative" and not nf)))
        cited = bool(re.search(r"\[\d+\]", a))
        top = (out.get("sources") or [{}])[0]
        per_q[i]["answer"] = {"text": a[:400], "ok": good, "cited": cited, "sec": round(sec, 1), "why": why,
                              "top_source": f"{top.get('kind', '')} {top.get('time', '')} {top.get('score', '')}"}
        print(f"  {'✅' if good else '❌'} [{it.get('type', '')}] {it['q'][:45]} ({sec:.0f}ث) {'، '.join(why)}\n      => {a[:150]!r}")
    res["answers"] = {"positive_ok": sum(ans_ok) / max(1, len(ans_ok)), "negative_ok": sum(neg_ok) / max(1, len(neg_ok)),
                      "n_pos": len(ans_ok), "n_neg": len(neg_ok), "mode": ask_name, "hallucinations": sum(halluc),
                      "p50_sec": statistics.median(ans_ms) / 1000 if ans_ms else 0, "p95_sec": _pct(ans_ms, 95) / 1000}
    res["per_question"] = list(per_q.values())
    stamp = time.strftime("%Y%m%d_%H%M")
    _save(f"eval_{stamp}.json", res)
    md = report_md(res, items)
    p = OUT / f"report_{stamp}.md"
    p.write_text(md, encoding="utf-8")
    a = res["answers"]
    print(f"\nپاسخ‌های درست: {a['positive_ok']:.0%} از {a['n_pos']} | «صحبت نشده» درست برای پرسش‌های بی‌ربط: {a['negative_ok']:.0%} از {a['n_neg']}"
          f" | توهم: {a['hallucinations']} | زمان پاسخ p50={a['p50_sec']:.0f}ث p95={a['p95_sec']:.0f}ث")
    print(f"📄 گزارش: {p}")


def report_md(res, items):
    L = [f"# گزارش ارزیابی سرتاسری — {res['date']}", "", f"- منبع: {res['source']}", f"- نسخه: {res['version']}",
         f"- {len(items)} پرسش ({sum(1 for i in items if i.get('type') == 'negative')} پرسش بی‌ربط برای سنجش توهم)", "",
         "## بازیابی (k=5، در کل کتابخانه)", "", "| روش | R@1 | R@5 | MRR | nDCG@5 | زمان p50 | زمان p95 |", "|---|---|---|---|---|---|---|"]
    for name, m in res["modes"].items():
        L.append(f"| {name} | {m['R@1']:.2f} | {m['R@5']:.2f} | {m['MRR']:.2f} | {m['nDCG@5']:.2f} | {m['p50_ms'] / 1000:.1f} ث | {m['p95_ms'] / 1000:.1f} ث |")
    a = res["answers"]
    L += ["", f"## پاسخ LLM (حالت پیش‌فرض سایت: {a.get('mode', '')})", "", f"- پاسخ درست برای پرسش‌های مرتبط: {a['positive_ok']:.0%} ({a['n_pos']} پرسش)",
          f"- «صحبت نشده» برای پرسش‌های بی‌ربط: {a['negative_ok']:.0%} ({a['n_neg']} پرسش)",
          f"- توهم (پاسخ به پرسش بی‌ربط یا نام گویندهٔ ساختگی): {a.get('hallucinations', 0)}",
          f"- زمان پاسخ: p50={a['p50_sec']:.0f} ث، p95={a['p95_sec']:.0f} ث", "", "## جزئیات هر پرسش", ""]
    for q in res["per_question"]:
        L.append(f"### [{q['type']}] {q['q']}")
        for k, v in q.items():
            if isinstance(v, dict) and "rank" in v:
                L.append(f"- {k}: رتبهٔ اولین نتیجهٔ درست = {v['rank'] or '—'} ({v['ms']} ms) — " + " | ".join(v["top"]))
        if q.get("answer"):
            L.append(f"- پاسخ ({'درست' if q['answer']['ok'] else 'نادرست'}، {q['answer']['sec']} ث{'، ' + '، '.join(q['answer'].get('why') or []) if q['answer'].get('why') else ''}): {q['answer']['text']}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "ingest":
        ingest(a[1], force="--force" in a)
    elif len(a) >= 2 and a[0] == "dump":
        dump(a[1])
    elif len(a) >= 2 and a[0] == "eval":
        evaluate(a[1])
    else:
        print(__doc__)
