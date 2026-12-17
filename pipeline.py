"""اتصال مراحل ۱ تا ۴ + CLI.
  python pipeline.py site https://example.com/lectures --max-pages 20
  python pipeline.py media https://youtu.be/XXXX
  python pipeline.py media "D:\\docs\\lecture.pdf"           (عکس یا PDF: جدول، عکس و متن)
  python pipeline.py chat "D:\\Telegram Desktop\\ChatExport_2026-11-19"   (ویس‌های یک پیوی)
  python pipeline.py ask "سؤال شما"
"""
import argparse
import sys
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import autotitle
import config
import doc_visuals
import indexer
import llm
import media_finder
import transcriber
import visual_analyzer
from crawler import crawl, fetch
from textutils import fmt_time


def _db() -> dict:
    return json.loads(config.PROCESSED_DB.read_text(encoding="utf-8")) if config.PROCESSED_DB.exists() else {}


def _save(db):
    config.PROCESSED_DB.write_text(json.dumps(db, ensure_ascii=False, indent=1), encoding="utf-8")


def list_library() -> list[dict]:
    """محتواهای کتابخانه + کارهای نیمه‌کاره (status: done | pending_index | partial)."""
    out = []
    for u, v in _db().items():
        st = "pending_index" if v.get("pending_index") else "done"
        if v.get("kind") == "chat" and v.get("pending_voices"):
            st = "pending_index"
        out.append({"source": u, "key": media_key(u), "status": st, **v})
    have = {x["source"] for x in out}
    out += [p for p in list_partials() if p["source"] and p["source"] not in have]
    return out


def _size(p: Path) -> int:
    try:
        if p.is_file():
            return p.stat().st_size
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    except OSError:
        pass
    return 0


def _rm(p: Path) -> int:
    """پاک کردن فایل یا پوشه و برگرداندن حجم آزادشده (بایت)."""
    n = _size(p)
    try:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()
    except OSError:
        return 0
    return n


def _inside(p: Path, root: Path) -> bool:
    try:
        return root.resolve() in p.resolve().parents
    except OSError:
        return False


def delete_media(source: str, delete_export: bool = False) -> dict:
    """حذف کامل یک محتوا: بردارها، رونوشت، فریم‌ها، فایل آپلودی/دانلودی و ویس‌هایی که خود برنامه از تلگرام گرفته،
    سپس فشرده‌سازی بانک برداری تا فضا واقعاً آزاد شود.
    فایل‌های خود کاربر (مثل پوشهٔ Export دستی تلگرام) فقط با delete_export=True پاک می‌شوند، و فقط فایل‌های ویسی که ثبت شده‌اند."""
    db = _db()
    key = media_key(source)
    if source not in db:
        if not _partial_path(key).exists():
            raise KeyError(source)
        db[source] = {}                                        # کار نیمه‌کاره: همان پاکسازی پایین
    part = load_partial(source)
    freed = 0
    if part.get("media") and _inside(Path(part["media"]), config.MEDIA_DIR):   # دانلود کار نیمه‌کاره
        freed += _rm(Path(part["media"]))
    freed += _rm(_partial_path(key))
    indexer.delete_source(source)                # از بانک همهٔ مدل‌های embedding
    freed += _rm(config.TRANSCRIPT_DIR / f"{key}.json")
    if source.startswith("telegram:"):
        import chat_voices
        rec = chat_voices.load_record(source)
        exp = Path(rec["export_dir"]) if rec.get("export_dir") else None
        if exp and _inside(exp, config.EXPORTS_DIR):              # ویس‌هایی که خود برنامه دانلود کرده: همیشه پاک می‌شوند
            freed += _rm(exp)
        elif delete_export:                                        # Export دستی کاربر: فقط فایل‌های ویس ثبت‌شده
            for v in rec.get("voices", {}).values():
                if v.get("file"):
                    freed += _rm(Path(v["file"]))
        freed += _rm(chat_voices.record_path(source))
    freed += _rm(config.FRAMES_DIR / key)
    for f in config.MEDIA_DIR.glob(f"{key}*"):                    # دانلود نیمه‌کاره
        freed += _rm(f)
    p = Path(source)
    if _inside(p, config.DATA_DIR / "uploads"):
        freed += _rm(p)
    del db[source]
    _save(db)
    if source.startswith("telegram:"):
        import chat_voices
        chat_voices.write_manifest()
    freed += indexer.compact()
    import search
    search._bm25["n"] = -1
    return {"deleted": source, "freed_mb": round(freed / 1e6, 1)}


def storage() -> dict:
    """حجم پوشه‌های داده (مگابایت)."""
    parts = {"vectors": config.QDRANT_PATH, "transcripts": config.TRANSCRIPT_DIR, "frames": config.FRAMES_DIR,
             "uploads": config.DATA_DIR / "uploads", "downloads": config.MEDIA_DIR, "chats": config.CHATS_DIR,
             "telegram_exports": config.EXPORTS_DIR, "partial": PARTIAL_DIR}
    out = {k: round(_size(v) / 1e6, 1) for k, v in parts.items()}
    out["total"] = round(_size(config.DATA_DIR) / 1e6, 1)
    return out


def cleanup() -> dict:
    """پاکسازی فایل‌هایی که به هیچ محتوای کتابخانه تعلق ندارند (پردازش‌های ناموفق، دانلودهای نیمه‌کاره، ...).
    فقط داخل پوشهٔ data؛ فایل‌های خود کاربر بیرون از آن دست نمی‌خورند."""
    import chat_voices
    db = _db()
    parts = []
    for f in PARTIAL_DIR.glob("*.json"):
        try:
            parts.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    keep = {Path(p["media"]).resolve() for p in parts if p.get("media")}   # فایل کارهای نیمه‌کاره برای ادامه لازم است
    keys = {media_key(u) for u in db} | {media_key(p.get("url", "")) for p in parts}
    freed, n = 0, 0
    for f in list(config.MEDIA_DIR.iterdir()):                    # دانلودها بعد از پردازش لازم نیستند
        if f.resolve() in keep:
            continue
        freed += _rm(f); n += 1
    for f in list(config.TRANSCRIPT_DIR.glob("*.json")):
        if f.stem not in keys:
            freed += _rm(f); n += 1
    for d in list(config.FRAMES_DIR.iterdir()):
        if d.name not in keys:
            freed += _rm(d); n += 1
    up = config.DATA_DIR / "uploads"
    if up.exists():
        used = {Path(u).resolve() for u in db if not u.startswith(("http", "telegram:"))} | keep
        for f in list(up.iterdir()):
            if f.resolve() not in used:
                freed += _rm(f); n += 1
    chats = {chat_voices.record_path(u).name for u in db if u.startswith("telegram:")}
    live_exports = set()
    for f in list(config.CHATS_DIR.glob("*.json")):
        if f.name.startswith("_"):
            continue
        if f.name not in chats:
            freed += _rm(f); n += 1
        else:
            try:
                live_exports.add(Path(json.loads(f.read_text(encoding="utf-8")).get("export_dir", "")).resolve())
            except Exception:
                pass
    for d in list(config.EXPORTS_DIR.iterdir()):
        if d.resolve() not in live_exports and not (d / ".exporting").exists():
            freed += _rm(d); n += 1
    chat_voices.write_manifest()
    freed += _rm(config.DATA_DIR / "clean_cache.json")
    import search
    search._clean_cache = None
    freed += indexer.compact()
    return {"files": n, "freed_mb": round(freed / 1e6, 1), "storage": storage()}


def _accepts_log(fn) -> bool:
    """آیا تابع progress متن زنده و درصد را هم می‌پذیرد؟ (سازگاری با progress(stage) قدیمی)"""
    import inspect
    try:
        ps = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind == p.VAR_POSITIONAL for p in ps) or len(ps) >= 3


class Stopped(Exception):
    """کاربر کار را متوقف کرد (دکمهٔ «توقف»)؛ پیشرفت تا همین‌جا ذخیره مانده است."""


class PendingIndex(Exception):
    """رونویسی کامل و ذخیره شد ولی ایندکس نشد (Ollama خاموش بود). با اجرای دوباره فقط ایندکس انجام می‌شود."""


PARTIAL_DIR = config.DATA_DIR / "partial"          # پیشرفت رونویسی‌های نیمه‌کاره (برای ادامه بعد از قطع)
PARTIAL_DIR.mkdir(parents=True, exist_ok=True)


def media_key(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:12]


def _partial_path(key: str) -> Path:
    return PARTIAL_DIR / f"{key}.json"


def load_partial(url: str) -> dict:
    p = _partial_path(media_key(url))
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def _save_partial(key: str, part: dict):
    tmp = _partial_path(key).with_suffix(".tmp")
    tmp.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_partial_path(key))                  # نوشتن اتمی: قطع برق/بستن برنامه فایل را خراب نکند


def list_partials() -> list[dict]:
    out = []
    for f in PARTIAL_DIR.glob("*.json"):
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        dur = p.get("duration") or 0
        out.append({"source": p.get("url", ""), "key": f.stem, "title": p.get("title") or p.get("url", ""),
                    "status": "partial", "done_sec": round(p.get("done_until", 0)),
                    "pct": int(100 * p.get("done_until", 0) / dur) if dur else None, "segments": len(p.get("segments", []))})
    return out


def _audio_seconds(path: Path) -> float:
    try:
        return transcriber._load_audio(path).size / 16000
    except Exception:
        return 0.0


def _auto_meta(url: str, title: str, text: str, up: bool, part: dict, key: str, stage, log, hint_llm: bool = True) -> dict:
    """عنوان معنی‌دار + چکیدهٔ یک‌خطی بعد از رونویسی (autotitle). اگر Ollama خاموش است فقط اسم فایل تمیز می‌شود
    و بار بعد (ادامه/ایندکس) با LLM ساخته می‌شود. خطا هرگز پردازش را متوقف نمی‌کند."""
    meta = part.get("auto")
    if meta:
        return meta
    try:
        llm_ok = up and config.LLM_PROVIDER != "none" and (config.AUTO_TITLE or config.AUTO_SUMMARY)
        if llm_ok:
            stage("عنوان و چکیده")
        meta = autotitle.make(url, title, text if llm_ok else "", hint_llm=hint_llm)
    except Exception as e:
        print(f"[autotitle] {e}")
        return {"title": title, "summary": "", "orig_name": ""}
    if llm_ok and not meta.get("error") and part.get("url"):      # فقط برای کارهای قابل ادامه (رسانه)
        part["auto"] = meta
        try:
            _save_partial(key, part)
        except Exception:
            pass
    if meta.get("changed"):
        log(f"🏷 عنوان: {meta['title']}")
    if meta.get("summary"):
        log(f"📝 چکیده: {meta['summary']}")
    return meta


def process_media(url: str, title: str = "", page_url: str = "", with_visual: bool = True, progress=None,
                  fix: bool | None = None, handwriting: bool = False) -> int:
    """progress(stage, text=None, pct=None): گزارش زندهٔ مرحله، متن تازه و درصد پیشرفت (برای سایت).
    قابل ادامه: هر چند ثانیه متن رونویسی‌شده در data/partial ذخیره می‌شود. اگر کار قطع شود (دکمهٔ توقف، بستن برنامه،
    قطع برق) و دوباره همان لینک/فایل داده شود، رونویسی از همان ثانیه ادامه پیدا می‌کند.
    اگر Ollama خاموش باشد، رونویسی انجام و ذخیره می‌شود و فقط ایندکس به اجرای بعدی (با Ollama روشن) می‌ماند."""
    if doc_visuals.is_document(url):                 # فایل عکس یا PDF: جدول، عکس و متن به‌جای گفتار
        return process_document(url, title, page_url, with_visual, progress, handwriting=handwriting)
    db = _db()
    if url in db and not db[url].get("pending_index"):
        print(f"[skip] قبلاً پردازش شده: {url}")
        return 0
    fix = config.TRANSCRIPT_FIX if fix is None else fix
    key = media_key(url)
    _t = ["", time.time()]

    def _p(stage):
        now = time.time()
        if _t[0]:
            print(f"[زمان] {_t[0]}: {now - _t[1]:.0f} ثانیه")
        _t[0], _t[1] = stage, now
        if progress:
            progress(stage)

    def _log(text, pct=None, stage=None):
        if rich:
            progress(stage or _t[0], text, pct)
        elif progress is None:
            print(text)
    rich = bool(progress) and _accepts_log(progress)
    part = load_partial(url)
    tfile = config.TRANSCRIPT_DIR / f"{key}.json"
    if not part and url in db and tfile.exists():     # رونوشت کامل هست، فقط ایندکس مانده بود
        t = json.loads(tfile.read_text(encoding="utf-8"))
        part = {"url": url, "title": t.get("title"), "language": t.get("language"), "segments": t.get("segments", []),
                "stage": "transcribed", "local": True}
    part = part or {"url": url, "segments": [], "done_until": 0.0}
    uses_llm = config.LLM_PROVIDER != "none"
    up = llm.ollama_up() if (config.EMBED_PROVIDER == "ollama" or (uses_llm and (with_visual or fix))) else True
    if not up:
        _log("⚠️ Ollama خاموش است: فقط رونویسی انجام و ذخیره می‌شود؛ تحلیل تصویر، اصلاح املا و ایندکس بعداً با Ollama روشن.")
        fix = False
        if uses_llm:
            with_visual = False
    media = Path(part["media"]) if part.get("media") else None
    need_media = part.get("stage") != "transcribed" or (with_visual and part.get("visual") is None)
    if need_media and not (media and media.is_file()):
        _p("دانلود / خواندن فایل")
        print(f"[3] دانلود و رونویسی: {url}")
        media, info = transcriber.download(url, need_video=with_visual)
        part.update(media=str(media), local=bool(info.get("local")), title=title or part.get("title") or info.get("title") or url)
        _save_partial(key, part)
    elif need_media:
        _log(f"📂 فایل قبلاً دانلود شده بود: {media.name}")
    title = title or part.get("title") or url
    part["title"] = title
    path = media
    if need_media:
        _log(f"📥 آماده شد: {title}")
    ex, vis_fut = ThreadPoolExecutor(max_workers=1), None

    def on_frame(i, n, t, r):
        what = "بدون محتوای آموزشی" if not r else f"{r.get('kind', '')}: {(r.get('title') or r.get('scene_description') or '')[:80]}"
        _log(f"🖼 فریم {i}/{n} ({fmt_time(t)}) — {what}")
    do_visual = with_visual and part.get("visual") is None and path is not None
    if do_visual and config.LOW_RAM != "1":           # تحلیل فریم‌ها هم‌زمان با رونویسی (Whisper روی CPU و مدل تصویری روی Ollama)
        print("[3b] تحلیل بصری فریم‌ها هم‌زمان با رونویسی...")
        vis_fut = ex.submit(visual_analyzer.analyze_video, path, config.FRAMES_DIR / key, on_frame)
    segs, lang = list(part.get("segments", [])), part.get("language") or ""
    if part.get("stage") != "transcribed":
        done = float(part.get("done_until") or 0)
        if not part.get("duration"):
            part["duration"] = _audio_seconds(path)
        if done > 0:
            _p("ادامهٔ رونویسی")
            _log(f"⏯ ادامه از {fmt_time(done)} ({len(segs)} جملهٔ قبلی ذخیره شده بود)")
            for s_ in segs[-3:]:
                _log(f"[{fmt_time(s_['start'])}] {s_['text']}")
        else:
            _p("رونویسی گفتار")
        transcriber.warnings.clear()
        last_save = [time.time()]

        old, live = list(segs), list(segs)

        def on_seg(s_, pct):
            if s_["start"] < done - 0.5:              # (اگر برش صدا ممکن نبود و از اول رونویسی شد) تکراری‌ها کنار می‌روند
                return
            live.append(s_)
            part.update(segments=live, done_until=s_["end"])
            if time.time() - last_save[0] > 3:
                _save_partial(key, part)
                last_save[0] = time.time()
            _log(f"[{fmt_time(s_['start'])}] {s_['text']}", pct)
        try:
            new, lang = transcriber.transcribe(path, on_segment=on_seg, start_at=done)
            segs = old + [x for x in new if x["start"] >= done - 0.5]
        finally:
            _save_partial(key, part)                  # توقف یا خطا: هر چه رونویسی شده بماند
        for w in transcriber.warnings:
            _log("⚠️ " + w)
        if config.LOW_RAM == "1":
            transcriber.release()                     # Whisper از رم خارج شود تا مدل تصویری/LLM جا داشته باشد
        if fix and config.LLM_PROVIDER != "none":
            _p("اصلاح املایی رونوشت")
            segs = transcriber.polish(segs, on_batch=lambda part_, pct: [
                _log(f"✏️ [{fmt_time(s['start'])}] {s['raw']}  ←  {s['text']}", pct) for s in part_ if s.get("raw")])
        part.update(segments=segs, language=lang, stage="transcribed")
        _save_partial(key, part)
        tfile.write_text(json.dumps({"url": url, "title": title, "language": lang, "segments": segs}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    elif segs:
        _log(f"📝 رونوشت قبلاً کامل شده بود ({len(segs)} جمله)؛ فقط ایندکس انجام می‌شود")
    if do_visual and vis_fut is None:
        vis_fut = ex.submit(visual_analyzer.analyze_video, path, config.FRAMES_DIR / key, on_frame)
    meta = _auto_meta(url, title, " ".join(s.get("text", "") for s in segs), up, part, key, _p, _log)
    title = meta["title"] or title
    chunks = indexer.chunk_transcript(segs, url, title, lang)
    n_vis = 0
    vis = part.get("visual") or []
    if vis_fut:
        _p("انتظار برای پایان تحلیل تصویر")
        try:
            vis = vis_fut.result()
            part["visual"] = vis
            _save_partial(key, part)
        except Exception as e:                       # شکست تحلیل تصویر نباید ایندکس گفتار را از بین ببرد
            print(f"[visual] ناموفق: {e}")
            _log(f"⚠️ تحلیل تصویر ناموفق: {e}")
            vis = []
    ex.shutdown(wait=False)
    chunks += [indexer.visual_to_chunk(v, url, title, lang) for v in vis]
    n_vis = len(vis)
    for c in chunks:
        c.page_url = page_url
    entry = {"title": title, "language": lang, "speech_chunks": len(chunks) - n_vis, "visual_chunks": n_vis}
    entry.update({k: meta[k] for k in ("summary", "orig_name") if meta.get(k)})
    _p("ایندکس در بانک برداری")
    try:
        if not up and config.EMBED_PROVIDER == "ollama":
            raise ConnectionError("Ollama در دسترس نیست")
        _log(f"🗂 ساخت بردار و درج {len(chunks)} قطعه ({len(chunks) - n_vis} گفتار، {n_vis} تصویر) در Qdrant")
        indexer.add_chunks(chunks)
    except Exception as e:
        if not llm.is_down_error(e):
            raise
        db = _db()
        db[url] = {**entry, "pending_index": True}    # در کتابخانه دیده شود (و خروجی Word بگیرد) ولی هنوز جستجوپذیر نیست
        _save(db)
        _log("⏸ " + llm.OLLAMA_DOWN)
        raise PendingIndex(f"رونویسی کامل و ذخیره شد ({len(segs)} جمله) ولی ایندکس نشد: " + llm.OLLAMA_DOWN) from e
    _p("پایان")
    if not config.KEEP_MEDIA and not part.get("local") and path:   # فایل محلی کاربر هرگز پاک نمی‌شود
        path.unlink(missing_ok=True)
    _partial_path(key).unlink(missing_ok=True)
    db = _db()
    db[url] = entry
    _save(db)
    import search
    search._bm25["n"] = -1
    return len(chunks)


def _index_doc_chunks(source: str, title: str, chunks: list, log, meta: dict | None = None) -> int:
    n_vis = sum(c.kind == "visual" for c in chunks)
    meta = meta or {}
    if meta.get("title"):
        title = meta["title"]
        for c in chunks:
            c.title = title
    if chunks:
        log(f"🗂 ساخت بردار و درج {len(chunks)} قطعه ({len(chunks) - n_vis} متن، {n_vis} جدول/عکس) در Qdrant")
        indexer.add_chunks(chunks)
    db = _db()
    db[source] = {"title": title or (chunks[0].title if chunks else source), "language": "", "type": "document",
                  "speech_chunks": 0, "text_chunks": len(chunks) - n_vis, "visual_chunks": n_vis}
    db[source].update({k: meta[k] for k in ("summary", "orig_name") if meta.get(k)})
    if any(c.visual_kind == "handwriting" for c in chunks):
        db[source]["handwriting"] = True
    _save(db)
    return len(chunks)


def process_document(src: str, title: str = "", page_url: str = "", with_visual: bool = True, progress=None,
                     handwriting: bool = False) -> int:
    """فایل عکس یا PDF (مسیر محلی یا نشانی): متن صفحه‌ها، جدول‌ها و تحلیل عکس‌ها با مدل تصویری محلی."""
    if src in _db():
        print(f"[skip] قبلاً پردازش شده: {src}")
        return 0
    rich = bool(progress) and _accepts_log(progress)
    stage = "خواندن دست‌نوشته" if handwriting else "پردازش عکس / PDF"

    def log(text):
        print(text)
        if rich:
            progress(stage, text, None)
    if progress:
        progress(stage)
    chunks = doc_visuals.process_file(src, title, page_url, with_images=with_visual, log=log, handwriting=handwriting)
    meta = None
    if chunks:
        text = " ".join(c.text for c in chunks)
        meta = _auto_meta(src, title or chunks[0].title, text, True, {}, media_key(src),
                          lambda st: progress and progress(st), log, hint_llm=False)   # اسم تک‌واژه‌ای PDF (report) کافی است
    if progress:
        progress("ایندکس در بانک برداری")
    return _index_doc_chunks(src, title, chunks, log, meta)


def process_page_visuals(page_url: str, html: str, with_visual: bool = True) -> int:
    """جدول‌ها و عکس‌های محتوایی یک صفحهٔ وب خزیده‌شده (منبع = نشانی صفحه)."""
    if page_url in _db():
        return 0
    chunks = doc_visuals.process_page(page_url, html, with_images=with_visual)
    if not chunks:
        return 0
    return _index_doc_chunks(page_url, chunks[0].title, chunks, print)


def is_page(url: str) -> bool:
    """لینک یک صفحهٔ وب (نه خود فایل ویدیو/صوت، نه ویدیوی آپارات/یوتیوب، نه PDF/عکس)."""
    return url.startswith("http") and not media_finder._is_media(url) and not doc_visuals.is_document(url)


def process_page(page_url: str, with_visual: bool = True, progress=None, fix: bool | None = None,
                 use_browser: bool = False) -> int:
    """لینک صفحه => لینک ویدیو/صوت‌های داخل HTML با ریجکس (و انتخاب با LLM) => پردازش هر کدام.
    اگر در HTML چیزی پیدا نشد، خود لینک به yt-dlp داده می‌شود (بسیاری از سایت‌ها را می‌شناسد)."""
    rich = bool(progress) and _accepts_log(progress)

    def log(t, stage="پیدا کردن لینک ویدیو در صفحه"):
        if rich:
            progress(stage, t, None)
        else:
            if progress:
                progress(stage)
            print(t)
    log(f"🌐 خواندن HTML صفحه: {page_url}")
    html = fetch(page_url, use_browser)
    items = media_finder.find_media(page_url, html) if html else []
    if not items:
        log("🔎 در HTML لینک ویدیو/صوتی پیدا نشد؛ خود لینک با yt-dlp امتحان می‌شود" if html else
            "⚠️ HTML صفحه خوانده نشد (فیلتر/ورود لازم؟)؛ خود لینک با yt-dlp امتحان می‌شود")
        return process_media(page_url, with_visual=with_visual, progress=progress, fix=fix)
    log(f"🔗 {len(items)} لینک پیدا شد:")
    for m in items:
        log(f"   • {m.type}: {m.url}" + (f"  ({m.title})" if m.title else ""))
    total, errs = 0, []
    for i, m in enumerate(items, 1):
        log(f"▶️ ({i}/{len(items)}) {m.title or m.url}", "پردازش ویدیوهای صفحه")
        try:
            total += process_media(m.url, m.title, page_url, with_visual and m.type == "video", progress, fix)
        except Stopped:
            raise
        except PendingIndex as e:
            errs.append(str(e)[:200])
        except Exception as e:
            errs.append(f"{m.url}: {str(e)[:200]}")
            log(f"❌ {m.url}: {str(e)[:200]}")
    if config.PAGE_VISUALS:
        try:
            total += process_page_visuals(page_url, html, with_visual)
        except Exception as e:
            log(f"⚠️ عکس/جدول صفحه: {e}")
    if errs and not total:
        raise RuntimeError("هیچ‌کدام از لینک‌های صفحه پردازش نشد: " + " | ".join(errs[:3]))
    return total


def ingest_site(seeds: list[str], max_pages: int = 20, use_browser: bool = False, with_visual: bool = True) -> int:
    total = 0
    for page in crawl(seeds, max_pages=max_pages, use_browser=use_browser):
        print(f"[1] صفحه: {page.url}")
        for m in media_finder.find_media(page.url, page.html):          # مرحله ۲
            print(f"[2] رسانه: {m.type} {m.url}")
            try:
                total += process_media(m.url, m.title, page.url, with_visual and m.type == "video")
            except Exception as e:
                print(f"[!] خطا در {m.url}: {e}")
        if config.PAGE_VISUALS:                                         # عکس و جدول خود صفحه
            try:
                total += process_page_visuals(page.url, page.html, with_visual)
            except Exception as e:
                print(f"[!] خطا در عکس/جدول {page.url}: {e}")
        if config.PAGE_DOCS:                                            # فایل‌های PDF لینک‌شده در صفحه
            for d in doc_visuals.pdf_links(page.html, page.url):
                try:
                    total += process_document(d, page_url=page.url, with_visual=with_visual)
                except Exception as e:
                    print(f"[!] خطا در {d}: {e}")
    return total


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("site"); s.add_argument("urls", nargs="+"); s.add_argument("--max-pages", type=int, default=20)
    s.add_argument("--browser", action="store_true"); s.add_argument("--no-visual", action="store_true")
    m = sub.add_parser("media"); m.add_argument("url"); m.add_argument("--no-visual", action="store_true")
    pg = sub.add_parser("page", help="لینک یک صفحه: ویدیوهای داخلش با ریجکس پیدا و پردازش می‌شوند"); pg.add_argument("url")
    pg.add_argument("--no-visual", action="store_true"); pg.add_argument("--browser", action="store_true")
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--mode", default="hybrid_rerank")
    c = sub.add_parser("chat", help="ویس‌های یک چت تلگرام (پوشهٔ خروجی JSON)"); c.add_argument("path")
    c.add_argument("--name", default="", help="نام چت، اگر خروجی کامل حساب است"); c.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.cmd == "site":
        ingest_site(args.urls, args.max_pages, args.browser, not args.no_visual)
    elif args.cmd == "page":
        process_page(args.url, not args.no_visual, use_browser=args.browser)
    elif args.cmd == "media":
        process_media(args.url, with_visual=not args.no_visual)
    elif args.cmd == "chat":
        import chat_voices
        print(chat_voices.ingest_chat(args.path, args.name, progress=lambda st, t=None, p=None: t and print(t), limit=args.limit))
    else:
        import search
        r = search.answer(args.question, args.mode)
        print("\n" + r["answer"] + "\n")
        for s_ in r["sources"]:
            v = s_.get("voice")
            where = f"{v['sender']} | {v['jalali']} ({v['gregorian']}) ساعت {v['clock']} | ثانیه {s_['time']} از ویس" if v else s_["link"]
            print(f"#{s_['rank']}  score={s_['score']}  [{s_['kind']}] {s_['title']}  {where}")
