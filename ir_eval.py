"""ارزیابی بازیابی روی کتابخانهٔ شاهنامه (گفتارها، گنجور، کتاب) — درس بازیابی اطلاعات.

  python ir_eval.py pool                 # نتایج ۱۰تایی همهٔ روش‌ها روی هم (pooling) => data/eval/pool.json برای برچسب‌زنی
  python ir_eval.py run [tune|test|all]  # جدول مقایسه => data/eval/results_*.json و .md
  python ir_eval.py run test --methods hybrid,hybrid_prf

پرسش‌ها: eval_questions.json ؛ برچسب‌ها: eval_labels.json  {"w01": {"<کلید بخش>": 2|1|0}}
  ۲ = به پرسش پاسخ می‌دهد، ۱ = مرتبط/بخشی از پاسخ، ۰ = نامرتبط. بخشی که برچسب ندارد نامرتبط حساب می‌شود (روش pooling).
ویس‌های چت خصوصی هرگز در ارزیابی نمی‌آیند (فقط گفتارها، گنجور و کتاب).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import config
import search
from textutils import tokenize

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "eval"
K = 10


def key(p: dict) -> str:
    """کلید پایدار هر بخش (مستقل از شناسهٔ بانک برداری، تا بانک‌های تازه هم با همین برچسب‌ها سنجیده شوند)."""
    ex = p.get("extra") or {}
    url = p["source_url"]
    if "ganjoor.net" in url:
        return "gj:" + url.rstrip("/").rsplit("/", 1)[-1] + "#" + str(ex.get("seq"))
    if url.lower().endswith(".pdf"):
        return "book#" + str(ex.get("seq"))
    name = os.path.basename(url).split("_", 1)[-1]
    return f"{name}@{int(p.get('start') or 0)}"


# ---------- معیارها ----------
def metrics(ranked: list[str], labels: dict, k: int = K) -> dict:
    """ranked: کلیدهای بخش به ترتیب؛ labels: {کلید: درجه}. مرتبط = درجهٔ ≥ ۱.
    HitRate@5: دست‌کم یک مرتبط در ۵ تای اول. Precision@5. Recall@10: سهم همهٔ مرتبط‌های داوری‌شده که در ۱۰ تای اول آمدند.
    MRR. AP@10 (میانگین دقت تا ۱۰؛ مخرج = کمینهٔ تعداد مرتبط‌ها و ۱۰). nDCG@5 با درجه‌ها، ترتیب ایده‌آل از همهٔ مرتبط‌های داوری‌شده."""
    rel = {k_: g for k_, g in labels.items() if g >= 1}
    R = len(rel)
    r = ranked[:k]
    hits = [1 if x in rel else 0 for x in r]
    out = {"hit5": float(any(hits[:5])), "p5": sum(hits[:5]) / 5,
           "r10": (sum(hits) / R) if R else 0.0,
           "mrr": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)}
    ap, n = 0.0, 0
    for i, h in enumerate(hits):
        if h:
            n += 1
            ap += n / (i + 1)
    out["ap"] = ap / min(R, k) if R else 0.0
    dcg = sum((2 ** rel.get(x, 0) - 1) / math.log2(i + 2) for i, x in enumerate(r[:5]))
    ideal = sorted(rel.values(), reverse=True)[:5]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    out["ndcg5"] = dcg / idcg if idcg else 0.0
    return out


NAMES = {"hit5": "HitRate@5", "p5": "P@5", "r10": "Recall@10", "mrr": "MRR", "ap": "MAP", "ndcg5": "nDCG@5"}


# ---------- روش‌ها ----------
_SRC = None


def sources():
    """همهٔ منابع کتابخانه به‌جز ویس‌های چت."""
    global _SRC
    if _SRC is None:
        _SRC = sorted({d["payload"]["source_url"] for d in search._all_docs()["docs"]
                       if d["payload"].get("kind") != "voice"})
    return _SRC


_TFIDF = {}


def tfidf_lnc_ltc(q: str, k: int = K) -> list[dict]:
    """لکچر ۶: سند lnc (۱+log tf، بی idf، نرمال کسینوسی) · پرسش ltc (۱+log tf × idf، نرمال کسینوسی)؛ روی واژه‌های همان BM25."""
    b = search._all_docs()
    if _TFIDF.get("n") != len(b["docs"]) or _TFIDF.get("stem") != config.BM25_STEM:
        N, df, post, norm = len(b["docs"]), {}, {}, []
        for i, d in enumerate(b["model"].doc_freqs):
            w = {t: 1 + math.log10(c) for t, c in d.items()}
            norm.append(math.sqrt(sum(v * v for v in w.values())) or 1)
            for t, v in w.items():
                df[t] = df.get(t, 0) + 1
                post.setdefault(t, []).append((i, v))
        _TFIDF.update(n=N, stem=config.BM25_STEM, df=df, post=post, norm=norm)
    T = _TFIDF
    qt = search._bm25_toks(tokenize(q))
    tf = {}
    for t in qt:
        tf[t] = tf.get(t, 0) + 1
    qw = {t: (1 + math.log10(c)) * math.log10(T["n"] / T["df"][t]) for t, c in tf.items() if t in T["df"]}
    qn = math.sqrt(sum(v * v for v in qw.values())) or 1
    sc = {}
    for t, w in qw.items():
        for i, v in T["post"][t]:
            sc[i] = sc.get(i, 0.0) + (w / qn) * (v / T["norm"][i])
    allowed = set(sources())
    top = sorted((i for i in sc if b["docs"][i]["payload"]["source_url"] in allowed), key=lambda i: -sc[i])[:k]
    return [{**b["docs"][i], "score": sc[i]} for i in top]


def _set_stem(on: bool):
    config.BM25_STEM = on                              # search._all_docs نسخهٔ هر حالت را جدا نگه می‌دارد


RERANKER = os.getenv("EVAL_RERANKER", "BAAI/bge-reranker-v2-m3")
_RR0 = (config.RERANK_MODEL, config.RERANK_ENABLED, config.RERANK_POOL)


def _set_rerank(on: bool):
    """hybrid_rerank: Reranker واقعی (cross-encoder) روی EVAL_RERANK_POOL نامزد اول؛ بقیهٔ روش‌ها: تنظیم خود برنامه."""
    if on:
        config.RERANK_MODEL, config.RERANK_ENABLED = RERANKER, True
        config.RERANK_POOL = int(os.getenv("EVAL_RERANK_POOL", "20"))
    else:
        config.RERANK_MODEL, config.RERANK_ENABLED, config.RERANK_POOL = _RR0


def run_method(m: str, q: str, k: int = K) -> tuple[list[dict], dict]:
    """خروجی: (نتایج، زمان هر مرحله به ثانیه)."""
    t0 = time.time()
    tm = {}
    _set_stem(m != "bm25_nostem" and m != "tfidf_nostem")
    if m.startswith("tfidf"):
        hits = tfidf_lnc_ltc(q, k)
    else:
        mode = {"bm25": "bm25", "bm25_nostem": "bm25", "dense": "dense",
                "hybrid_cos": "hybrid_rerank", "hybrid_rerank": "hybrid_rerank"}.get(m, "hybrid")
        _set_rerank(m == "hybrid_rerank")
        src, flt, exp = sources(), None, False
        if m == "hybrid_auto":
            t1 = time.time()
            info, flt, src, exp, _why = search.auto_plan(q, src, None, False)
            tm["auto_filter"] = time.time() - t1
        if m == "hybrid_expand":
            exp = True
        prf = m == "hybrid_prf"
        hits = search.retrieve(q, mode, k, exp, sources=src, filters=flt, prf=prf)
    tm["total"] = time.time() - t0
    return hits, tm


METHODS = ["tfidf", "bm25_nostem", "bm25", "dense", "hybrid", "hybrid_auto", "hybrid_expand", "hybrid_prf"]
EXTRA = ["hybrid_cos", "hybrid_rerank"]          # فقط با --methods
LABEL_FA = {"tfidf": "TF-IDF (lnc.ltc)", "bm25_nostem": "BM25 بی ریشه‌یابی", "bm25": "BM25 + ریشه‌یابی",
            "dense": "برداری (dense)", "hybrid": "ترکیبی (RRF)", "hybrid_auto": "ترکیبی + فیلتر خودکار نام",
            "hybrid_expand": "ترکیبی + گسترش با LLM", "hybrid_prf": "ترکیبی + بازخورد Rocchio (PRF)",
            "hybrid_cos": "ترکیبی + امتیاز کسینوسی و پاداش‌ها (بی Reranker)",
            "hybrid_rerank": "ترکیبی + Reranker (bge-reranker-v2-m3)"}


def load(split="all"):
    qs = json.load(open(ROOT / "eval_questions.json", encoding="utf-8"))
    return [x for x in qs if split == "all" or x["split"] == split]


def labels():
    p = ROOT / "eval_labels.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def snippet(text: str, q: str, n: int = 700) -> str:
    """پنجرهٔ n نویسه‌ای دور جایی که بیشترین واژهٔ پرسش آمده (برای خواندن و برچسب‌زنی)."""
    if len(text) <= n:
        return text
    qt = {t for t in tokenize(q) if len(t) > 2}
    best, bi = -1, 0
    for i in range(0, len(text) - n + 1, 100):
        s = sum(t in text[i:i + n] for t in qt)
        if s > best:
            best, bi = s, i
    return ("…" if bi else "") + text[bi:bi + n] + "…"


def cmd_pool(methods):
    OUT.mkdir(parents=True, exist_ok=True)
    qs = [x for x in load() if x["type"] != "negative"]
    old = json.load(open(OUT / "pool.json", encoding="utf-8")) if (OUT / "pool.json").exists() else {}
    # افزایشی: قطعه‌های استخر قبلی با همان ترتیب می‌مانند (شمارهٔ برچسب‌ها عوض نمی‌شود)؛ قطعهٔ تازه ته فهرست می‌آید
    got = {x["id"]: {it["key"]: it for it in old.get(x["id"], {}).get("items", [])} for x in qs}
    for m in methods:                                   # روش بیرونی: ساخت دوبارهٔ واژه‌نامهٔ BM25 فقط یک بار
        t = time.time()
        for x in qs:
            hits, _ = run_method(m, x["question"])
            for r, h in enumerate(hits[:K]):
                kk = key(h["payload"])
                g = got[x["id"]].setdefault(kk, {"key": kk, "title": h["payload"].get("title", ""), "by": {},
                                                 "text": snippet(h["payload"]["text"], x["question"])})
                g["by"][m] = r + 1
                if len(old) and kk not in {it["key"] for it in old.get(x["id"], {}).get("items", [])}:
                    g["new"] = True
        print(m, f"{time.time() - t:.0f}s", flush=True)
    pool = {x["id"]: {"question": x["question"], "expected": x["expected"], "items": list(got[x["id"]].values())} for x in qs}
    json.dump(pool, open(OUT / "pool.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("pool sizes:", [len(v["items"]) for v in pool.values()],
          "new unjudged:", sum(1 for v in pool.values() for it in v["items"] if it.get("new")))


def cmd_run(split, methods, tag="", with_neg=True):
    OUT.mkdir(parents=True, exist_ok=True)
    L = labels()
    qs = [x for x in load(split) if x["type"] != "negative" and x["id"] in L]
    negs = [x for x in load(split) if x["type"] == "negative"]
    res = {}
    for m in methods:
        per, times = {}, []
        neg = {}
        for x in qs + (negs if with_neg else []):
            hits, tm = run_method(m, x["question"])
            top = float(hits[0]["score"]) if hits else 0.0
            if x["type"] == "negative":                  # پرسش بیرون از بانک: فقط امتیاز بهترین نتیجه (برای «پیدا نشد»)
                neg[x["id"]] = top
                continue
            ranked = [key(h["payload"]) for h in hits]
            per[x["id"]] = {**metrics(ranked, L[x["id"]]), "sec": tm["total"], "top": top, "ranked": ranked}
            times.append(tm["total"])
        avg = {mk: sum(v[mk] for v in per.values()) / len(per) for mk in NAMES}
        by_type = {}
        for t in ("who_what", "why", "general"):
            ids = [x["id"] for x in qs if x["type"] == t]
            if ids:
                by_type[t] = {mk: sum(per[i][mk] for i in ids) / len(ids) for mk in ("hit5", "mrr", "ndcg5")}
        res[m] = {"avg": avg, "sec": sum(times) / len(times), "by_type": by_type, "per_q": per, "neg_top": neg}
        print(f"{m:<14}" + " ".join(f"{NAMES[mk]}={avg[mk]:.3f}" for mk in NAMES) + f"  {res[m]['sec']:.1f}s", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    name = f"results_{split}{('_' + tag) if tag else ''}_{stamp}"
    json.dump({"split": split, "n": len(qs), "collection": config.COLLECTION, "results": res},
              open(OUT / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = [f"# مقایسهٔ روش‌ها — بخش {split} ({len(qs)} پرسش) — بانک {config.COLLECTION}", "",
          "| روش | " + " | ".join(NAMES.values()) + " | ثانیه |", "|---|" + "---|" * (len(NAMES) + 1)]
    for m, r in res.items():
        md.append(f"| {LABEL_FA.get(m, m)} | " + " | ".join(f"{r['avg'][mk]:.3f}" for mk in NAMES) + f" | {r['sec']:.1f} |")
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(OUT / f"{name}.md")
    return res


def paired_stats(a: list[float], b: list[float], n: int = 10000, seed: int = 0) -> dict:
    """مقایسهٔ دو روش روی همان پرسش‌ها: آزمون جایگشت جفتی (تغییر تصادفی علامت تفاضل‌ها، دوطرفه)
    و بازهٔ اطمینان ۹۵٪ بوت‌استرپ برای میانگین تفاضل (a - b)."""
    import random
    rnd = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / len(d)
    obs = abs(m)
    hits = sum(1 for _ in range(n) if abs(sum(x if rnd.random() < .5 else -x for x in d)) / len(d) >= obs - 1e-12)
    boots = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return {"diff": m, "p": (hits + 1) / (n + 1), "lo": boots[int(.025 * n)], "hi": boots[int(.975 * n) - 1]}


def cmd_stats(files: list[str], split: str = "test", base: str = "hybrid", metrics_=("ndcg5", "mrr", "ap")):
    """همهٔ ردیف‌های یک یا چند فایل results_*.json در برابر روش پایه، فقط روی پرسش‌های بخش split."""
    sp = {x["id"]: x["split"] for x in load()}
    res = {}
    for f in files:
        res.update(json.load(open(f, encoding="utf-8"))["results"])
    B = res[base]["per_q"]
    ids = [i for i in B if split == "all" or sp.get(i) == split]
    md = [f"# معناداری در برابر «{LABEL_FA.get(base, base)}» — بخش {split} ({len(ids)} پرسش)", "",
          "تفاضل میانگین، بازهٔ ۹۵٪ بوت‌استرپ و p آزمون جایگشت جفتی (۱۰۰۰۰ بار). * یعنی p<0.05.", "",
          "| روش | " + " | ".join(NAMES.get(k, k) for k in metrics_) + " |", "|---|" + "---|" * len(metrics_)]
    for m, r in res.items():
        if m == base:
            continue
        P = r["per_q"]
        cells = []
        for k in metrics_:
            st = paired_stats([P[i][k] for i in ids if i in P], [B[i][k] for i in ids if i in P])
            cells.append(f"{st['diff']:+.3f} [{st['lo']:+.3f}، {st['hi']:+.3f}] p={st['p']:.2f}" + ("*" if st["p"] < .05 else ""))
        md.append(f"| {LABEL_FA.get(m, m)} | " + " | ".join(cells) + " |")
    out = OUT / f"stats_{split}_{base.replace(':', '-')}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return out


def cmd_rescore(files: list[str], out_name: str = "final_table"):
    """رتبه‌بندی‌های ذخیره‌شده (ranked) را با برچسب‌های فعلی دوباره امتیاز می‌دهد (بی اجرای دوبارهٔ روش‌ها)،
    جدول بخش تنظیم و آزمون را می‌نویسد و یک فایل results یکپارچه برای stats می‌سازد. نام ردیف: <برچسب فایل>:<روش>."""
    L = labels()
    sp = {x["id"]: x["split"] for x in load()}
    allres = {}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        tag = Path(f).stem.split("_")[2] if Path(f).stem.count("_") >= 3 else Path(f).stem
        for m, r in d["results"].items():
            per = {}
            for i, v in r["per_q"].items():
                if "ranked" not in v:
                    continue
                per[i] = {**metrics(v["ranked"], L.get(i, {})), "sec": v["sec"], "top": v.get("top"), "ranked": v["ranked"]}
            if per:
                allres[f"{tag}:{m}"] = {"per_q": per, "sec": r["sec"], "neg_top": r.get("neg_top", {})}
    md = []
    for split in ("tune", "test", "all"):
        md += [f"## بخش {split}", "", "| روش | " + " | ".join(NAMES.values()) + " | ثانیه |", "|---|" + "---|" * (len(NAMES) + 1)]
        for name, r in allres.items():
            ids = [i for i in r["per_q"] if split == "all" or sp.get(i) == split]
            avg = {k: sum(r["per_q"][i][k] for i in ids) / len(ids) for k in NAMES}
            tag, m = name.split(":", 1)
            md.append(f"| {tag} · {LABEL_FA.get(m, m)} | " + " | ".join(f"{avg[k]:.3f}" for k in NAMES) + f" | {r['sec']:.1f} |")
        md.append("")
    (OUT / f"{out_name}.md").write_text("\n".join(md), encoding="utf-8")
    json.dump({"results": allres}, open(OUT / f"{out_name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("\n".join(md))
    return allres


if __name__ == "__main__":
    a = sys.argv[1:]
    ms = METHODS
    if "--methods" in a:
        ms = a[a.index("--methods") + 1].split(",")
    tag = a[a.index("--tag") + 1] if "--tag" in a else ""
    if a and a[0] == "pool":
        cmd_pool(ms)
    elif a and a[0] == "rescore":
        cmd_rescore([x for x in a[1:] if x.endswith(".json")])
    elif a and a[0] == "stats":
        fs = [x for x in a[1:] if x.endswith(".json")]
        sp_ = next((x for x in a[1:] if x in ("tune", "test", "all")), "test")
        cmd_stats(fs, sp_, a[a.index("--base") + 1] if "--base" in a else "hybrid")
    elif a and a[0] == "run":
        cmd_run(a[1] if len(a) > 1 and not a[1].startswith("--") else "all", ms, tag)
    else:
        print(__doc__)
