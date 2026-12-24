"""بانک تازه با «خط زمینه» برای هر بخش (Contextual chunk) — بانک فعلی دست نمی‌خورد.

هر بخش یک خط زمینه می‌گیرد که فقط در ساخت بردار و BM25 به کار می‌رود (متن نمایش‌داده‌شده همان می‌ماند):
  گفتار دکتر محجوب: سودابه و عشق سیاوش | نام‌ها: سیاوش، سودابه، کاووس
نام‌ها = نام‌های همین بخش + نام‌های بخش پیش از آن در همان منبع (بخشی که فقط «او» می‌گوید هم نام را داشته باشد).

  python build_ctx.py                                  # از بانک فعلی، با مدل embedding فعلی => <بانک>__ctx
  python build_ctx.py --model bge-m3                   # همان بخش‌ها با bge-m3 (بی خط زمینه) => media_rag_bgem3
  python build_ctx.py --model bge-m3 --ctx             # bge-m3 + خط زمینه => media_rag_bgem3__ctx
  --to data/qdrant_exp                                 # بانک تازه در پوشهٔ جدا (سرور می‌تواند روشن بماند؛ فقط خواندن اول قفل لازم دارد)
خواندن بانک فعلی قفل فایل Qdrant را لازم دارد: سرور باید در آن لحظه خاموش باشد، یا اول یک‌بار --dump بگیرید.
"""
import sys
import time

from qdrant_client import models

import config
import indexer

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MAX_NAMES = 10


def _names(p: dict) -> list[str]:
    ex = p.get("extra") or {}
    ent = ex.get("entities") or {}
    if isinstance(ent, dict) and ent.get("person"):
        return list(ent["person"])
    return list(ex.get("entity_names") or [])


def ctx_line(p: dict, prev: dict | None) -> str:
    ex = p.get("extra") or {}
    url = p["source_url"]
    if "ganjoor.net" in url:
        head = "شاهنامه، " + p.get("title", "").split("»")[-1].strip()
        if ex.get("section"):
            head += "، " + str(ex["section"])
    elif url.lower().endswith(".pdf"):
        head = "کتاب آفرین فردوسی" + (f"، صفحهٔ {ex['page']}" if ex.get("page") else "")
    else:
        head = "گفتار دکتر محجوب دربارهٔ شاهنامه: " + p.get("title", "")
    names = []
    for n in _names(p) + (_names(prev) if prev else []):
        if n and n not in names:
            names.append(n)
    return head + (" | نام‌ها: " + "، ".join(names[:MAX_NAMES]) if names else "")


def add_ctx(points: list) -> int:
    """خط زمینه را در extra["ctx"] هر بخش (به‌جز ویس‌های چت) می‌گذارد. => تعداد."""
    by_src = {}
    for pt in points:
        by_src.setdefault(pt["payload"]["source_url"], []).append(pt)
    n = 0
    for src, lst in by_src.items():
        if lst[0]["payload"].get("kind") == "voice":
            continue
        lst.sort(key=lambda x: (float((x["payload"].get("extra") or {}).get("seq") or 0), float(x["payload"].get("start") or 0)))
        for i, pt in enumerate(lst):
            ex = dict(pt["payload"].get("extra") or {})
            ex["ctx"] = ctx_line(pt["payload"], lst[i - 1]["payload"] if i else None)
            pt["payload"] = {**pt["payload"], "extra": ex}
            n += 1
    return n


def _safe_embed(texts):
    """bge-m3 روی Ollama برای بعضی متن‌ها NaN می‌دهد و کل دسته با خطای 400 رد می‌شود: آن‌وقت یکی‌یکی،
    و متن مشکل‌دار با فاصله‌گذاری یا کوتاه‌شده دوباره (و در بدترین حالت فقط ۱۰۰۰ نویسهٔ اول)."""
    import numpy as np
    try:
        return indexer.embed(texts)
    except Exception:
        pass
    out = []
    for t in texts:
        for cand in (t, t + " .", " ".join(t.split()), t[:2000], t[:1000]):
            try:
                out.append(indexer.embed([cand])[0])
                if cand is not t:
                    print(f"  [بردار با متن اصلاح‌شده] {t[:60]!r}", flush=True)
                break
            except Exception:
                continue
        else:
            raise RuntimeError(f"بردار ساخته نشد: {t[:80]!r}")
    return np.asarray(out)


def main(a):
    src_col = config.COLLECTION
    model = a[a.index("--model") + 1] if "--model" in a else None
    ctx = "--ctx" in a or model is None
    if model:
        config.EMBED_PROVIDER, config.OLLAMA_EMBED_MODEL = "ollama", model
        config.EMBED_QUERY_PREFIX = config.EMBED_DOC_PREFIX = "auto"
        base = "media_rag_" + "".join(c for c in model.lower() if c.isalnum())
    else:
        base = src_col
    dst = base + ("__ctx" if ctx else "")
    import json
    from pathlib import Path
    dump = config.DATA_DIR / f"points_{src_col}.json"
    if dump.exists():
        pts = json.load(open(dump, encoding="utf-8"))
    else:
        c = indexer.client()
        pts, off = [], None
        while True:
            res, off = c.scroll(src_col, limit=256, offset=off, with_payload=True)
            pts += [{"id": p.id, "payload": p.payload} for p in res]
            if off is None:
                break
        json.dump(pts, open(dump, "w", encoding="utf-8"), ensure_ascii=False)
        c.close()
        indexer._client = None
    if "--dump" in a:
        print(f"{len(pts)} بخش => {dump}")
        return
    if "--to" in a:
        config.QDRANT_PATH = Path(a[a.index("--to") + 1])
        config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    c = indexer.client()
    for pt in pts:                                   # از بانکی که خودش خط زمینه دارد: پاک و دوباره ساخته شود
        ex = pt["payload"].get("extra") or {}
        if "ctx" in ex:
            pt["payload"] = {**pt["payload"], "extra": {k: v for k, v in ex.items() if k != "ctx"}}
    n_ctx = add_ctx(pts) if ctx else 0
    print(f"{src_col} => {dst}: {len(pts)} بخش، {n_ctx} با خط زمینه، مدل {config.embed_id()}")
    if c.collection_exists(dst):
        print(f"بانک {dst} از قبل هست؛ کاری نشد (برای ساخت دوباره، نام دیگری بدهید یا اول آن را جابه‌جا کنید)")
        return
    import vocab
    t0 = time.time()
    dim = None
    for i in range(0, len(pts), 64):
        part = pts[i:i + 64]
        vecs = _safe_embed([vocab.index_text(p["payload"]["text"], p["payload"].get("extra") or {}) for p in part])
        if dim is None:
            dim = len(vecs[0])
            c.create_collection(dst, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        c.upsert(dst, [models.PointStruct(id=p["id"], vector=v.tolist(), payload=p["payload"]) for p, v in zip(part, vecs)])
        done = i + len(part)
        el = time.time() - t0
        print(f"  {done}/{len(pts)}  {el:.0f}s  (باقی‌مانده حدود {el / done * (len(pts) - done):.0f}s)", flush=True)
    print(f"ساخته شد: {dst} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
