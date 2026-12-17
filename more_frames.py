"""تحلیل فریم‌های بیشتر یک ویدیو (بدون دانلود و رونویسی دوباره).

موقع پردازش ویدیو همهٔ فریم‌های تغییر صحنه در data/frames ذخیره می‌شوند، ولی فقط MAX_FRAMES_PER_VIDEO تا (پیش‌فرض ۲۴)
به مدل تصویری داده می‌شوند. پس ممکن است فریمِ «کفشدوزک» اصلاً دیده نشده باشد. این دستور فریم‌های ذخیره‌شده را
(تا سقف --max) دوباره با مدل تصویری فعلی تحلیل می‌کند و قطعه‌های تصویری قبلیِ همان ویدیو را جایگزین می‌کند.
اسم انگلیسی و فارسی همهٔ اشیای هر فریم هم ذخیره می‌شود (ladybug = کفشدوزک).

    python more_frames.py --list               # ویدیوها و تعداد فریم‌های ذخیره‌شده
    python more_frames.py 1                     # ویدیوی شمارهٔ ۱ فهرست
    python more_frames.py "حروف الفبا" --max 40  # با بخشی از عنوان یا لینک
    python more_frames.py all --max 30          # همهٔ ویدیوها
Ollama باید روشن باشد. روی CPU هر فریم حدود ۲۰ تا ۶۰ ثانیه طول می‌کشد. مدل دقیق‌تر: VISION_MODEL=qwen2.5vl:7b در .env
"""
import sys
import time

import config
import indexer
import pipeline
import visual_analyzer
from indexer import Chunk

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def videos() -> list[tuple[str, dict, int]]:
    out = []
    for url, e in pipeline._db().items():
        if url.startswith("telegram:") or e.get("kind") == "chat":
            continue
        n = len(visual_analyzer.saved_frames(config.FRAMES_DIR / pipeline.media_key(url)))
        out.append((url, e, n))
    return out


def _points(source: str):
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    c, off, pts = indexer.client(), None, []
    if not c.collection_exists(config.COLLECTION):
        return []
    flt = Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source))])
    while True:
        got, off = c.scroll(config.COLLECTION, scroll_filter=flt, limit=256, offset=off, with_payload=True)
        pts += got
        if off is None:
            return pts


def delete_visual(source: str):
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
    flt = Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source)),
                       FieldCondition(key="kind", match=MatchValue(value="visual"))])
    for name in indexer.all_collections():
        indexer.client().delete(name, points_selector=FilterSelector(filter=flt))


def redo(url: str, entry: dict, max_frames: int, log=print) -> int:
    frames = visual_analyzer.saved_frames(config.FRAMES_DIR / pipeline.media_key(url))
    if not frames:
        log(f"⚠️ فریمی از «{entry.get('title') or url}» روی دیسک نیست؛ ویدیو را حذف و دوباره اضافه کنید.")
        return 0
    pts = _points(url)
    if not pts:
        log(f"⚠️ «{entry.get('title') or url}» در بانک «{config.COLLECTION}» نیست (اول python reindex.py).")
        return 0
    first = pts[0].payload
    title, lang, page = first.get("title") or entry.get("title") or url, first.get("language") or "", first.get("page_url") or ""
    pick = visual_analyzer.pick_frames(frames, max_frames)
    log(f"🖼 «{title}»: {len(pick)} از {len(frames)} فریم ذخیره‌شده با {config.VISION_MODEL} تحلیل می‌شود...")
    t0 = time.time()

    def on_frame(i, n, t, r):
        what = "—" if not r else (r.get("title") or r.get("scene_description") or "")[:70]
        objs = ", ".join(str(o[0]) for o in (r or {}).get("objects") or [] if isinstance(o, (list, tuple)) and o)[:80]
        log(f"  {i}/{n} [{pipeline.fmt_time(t)}] {what}" + (f"  | {objs}" if objs else "") +
            f"  ({time.time() - t0:.0f} ثانیه)")
    vis = visual_analyzer.analyze_frames(pick, on_frame)
    if not vis:
        log("⚠️ مدل تصویری چیزی برنگرداند (Ollama روشن است؟)؛ قطعه‌های تصویری قبلی دست نخورد.")
        return 0
    delete_visual(url)
    new = [indexer.visual_to_chunk(v, url, title, lang) for v in vis]
    for c in new:
        c.page_url = page
    indexer.add_chunks(new)
    speech = [(str(p.id), Chunk(**{k: v for k, v in p.payload.items() if k in Chunk.__dataclass_fields__}))
              for p in pts if p.payload.get("kind") != "visual"]
    linked = indexer.relink([c for _, c in speech] + new, [i for i, _ in speech] + [""] * len(new)) if speech else 0
    db = pipeline._db()
    if url in db:
        db[url]["visual_chunks"] = len(new)
        pipeline._save(db)
    log(f"✅ {len(new)} قطعهٔ تصویری جایگزین شد" + (f"؛ {linked} قطعهٔ گفتار واژهٔ انگلیسی تصویر را گرفت" if linked else ""))
    return len(new)


def main(args):
    mx = config.MAX_FRAMES_PER_VIDEO
    if "--max" in args:
        i = args.index("--max")
        mx = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    vids = videos()
    if not args or args[0] == "--list":
        for k, (url, e, n) in enumerate(vids, 1):
            print(f"{k}. {e.get('title') or url}  |  فریم ذخیره‌شده: {n}  |  قطعهٔ تصویری فعلی: {e.get('visual_chunks', 0)}")
        if not args:
            print('\nمثال: python more_frames.py 1 --max 40')
        return
    q = " ".join(args)
    if q == "all":
        sel = vids
    elif q.isdigit() and 1 <= int(q) <= len(vids):
        sel = [vids[int(q) - 1]]
    else:
        sel = [v for v in vids if q in v[0] or q in (v[1].get("title") or "")]
    if not sel:
        print("ویدیویی پیدا نشد؛ python more_frames.py --list")
        return
    for url, e, _ in sel:
        redo(url, e, mx)
    print("حالا سرور را دوباره اجرا کنید (یا در سایت «تازه‌سازی» بزنید).")


if __name__ == "__main__":
    main(sys.argv[1:])
