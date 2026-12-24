"""رابط وب (FastAPI).  اجرا:  uvicorn api:app --port 8000   سپس مرورگر: http://localhost:8000"""
import json
import threading
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import chat_voices
import config
import pipeline
import search
import transcriber

app = FastAPI(title="Semantic Media RAG")
import site_bridge                    # CORS + محافظ فقط‌خواندنی + /site/... برای سایت شاهنامه روی GitHub Pages
site_bridge.install(app)
HERE = Path(__file__).parent
UPLOADS = config.DATA_DIR / "uploads"
UPLOADS.mkdir(exist_ok=True)
pool = ThreadPoolExecutor(max_workers=1)      # پردازش‌ها یکی‌یکی (منابع سیستم و قفل Qdrant)
jobs: dict[str, dict] = {}


class Ingest(BaseModel):
    source: str
    visual: bool = True
    fix: bool = False          # اصلاح املایی رونوشت با LLM (کند)
    handwriting: bool = False  # عکس/PDF دست‌نوشته: متن با Bina-0.4-Rizeh (یا مدل تصویری) خوانده شود


class Ask(BaseModel):
    question: str
    mode: str = "hybrid"             # v4.13: ترکیبی بدون گسترش (دقیق‌تر و ۴۰ ثانیه سریع‌تر در آزمون سرتاسری)
    expand: bool | str = False      # true / false / "auto" (سیستم خودش تصمیم می‌گیرد: پرسش کوتاه بی‌نام => گسترش، نام فیلترشده => بدون گسترش)
    auto: bool | None = None         # فیلتر خودکار نام‌های پرسش (GLiNER2)؛ None = ENTITY_AUTO در .env ، false = خاموش برای همین پرسش
    sources: list[str] | None = None
    date_from: str | None = None   # YYYY-MM-DD (به وقت ایران) — فقط ویس‌های چت
    date_to: str | None = None
    sender: str | None = None
    entity: str | None = None      # فقط بخش‌هایی که این نام (شخصیت/جا، GLiNER2) را دارند
    k: int | None = None           # تعداد نتایج؛ خالی/۰ = خودکار (سه دسته: کاملاً مرتبط / مرتبط / شاید مرتبط)
    clean: bool | None = None      # متن نمایشی نتایج با LLM تمیز شود (پیش‌فرض: CLEAN_TEXT در .env)

    def exp(self):
        return "auto" if isinstance(self.expand, str) and self.expand.lower() == "auto" else bool(self.expand) and self.expand != "false"

    def filters(self) -> dict | None:
        from datetime import datetime, time as dtime
        from textutils import local_tz
        tz, f = local_tz(config.TIMEZONE), {}
        if self.date_from:
            f["date_from"] = datetime.combine(datetime.fromisoformat(self.date_from).date(), dtime.min, tz).timestamp()
        if self.date_to:
            f["date_to"] = datetime.combine(datetime.fromisoformat(self.date_to).date(), dtime.max, tz).timestamp()
        if self.sender:
            f["sender"] = self.sender
        if self.entity and self.entity.strip():
            from textutils import normalize
            f["entities"] = [normalize(x) for x in re.split(r"[،,]", self.entity) if x.strip()]
        if self.auto is False:
            f["no_auto"] = True
        return f or None


class IngestChat(BaseModel):
    path: str                      # پوشهٔ خروجی Telegram Desktop (یا مسیر result.json)
    chat: str = ""                 # نام چت، فقط اگر خروجی کامل حساب باشد
    fix: bool = False              # اصلاح غلط املایی رونوشت ویس‌ها با LLM
    redo: bool = False             # ویس‌های قبلاً رونویسی‌شده هم دوباره (با تنظیمات جدید Whisper)


class Delete(BaseModel):
    source: str
    delete_export: bool = False    # فایل‌های ویس پوشهٔ Export دستی تلگرام هم پاک شود


@app.on_event("startup")
def _warm():
    print(f"[search] نسخهٔ جستجو: {search.SEARCH_VERSION}")
    def run():
        try:
            search.warmup()
        except Exception as e:
            print(f"[warmup] {e}")
    threading.Thread(target=run, daemon=True).start()


@app.get("/")
def index():
    for p in (HERE / "static" / "index.html", HERE / "index.html"):
        if p.exists():
            return FileResponse(p)
    raise HTTPException(404, "index.html پیدا نشد")


@app.post("/api/upload")
async def upload(request: Request, filename: str):
    """نام فایل ذخیره‌شده از روی محتوای آن ساخته می‌شود: آپلود دوبارهٔ همان فایل همان مسیر را می‌دهد،
    پس رونویسی نیمه‌کارهٔ آن از جای قطع‌شده ادامه پیدا می‌کند (و فایل تکراری روی دیسک نمی‌ماند)."""
    import hashlib
    h = hashlib.sha1()
    tmp = UPLOADS / f".{uuid.uuid4().hex[:8]}.part"
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():   # بدون وابستگی multipart، بدون بارگذاری کل فایل در حافظه
                f.write(chunk)
                h.update(chunk)
        dest = UPLOADS / f"{h.hexdigest()[:10]}_{Path(filename).name}"
        if dest.exists():
            tmp.unlink()
        else:
            tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": str(dest)}


def _progress(j: dict):
    """progress(stage, text, pct) برای pipeline/chat_voices؛ اگر کاربر «توقف» زده باشد یک‌بار Stopped می‌اندازد."""
    def progress(stage, text=None, pct=None):
        if j.get("cancel") is True:
            j["cancel"] = "done"
            j["stage"] = "در حال توقف..."
            raise pipeline.Stopped("متوقف شد")
        j["stage"] = stage
        if pct is not None:
            j["pct"] = pct
        if text:
            j["log"].append(text)
            del j["log"][:-300]                          # فقط ۳۰۰ خط آخر نگه داشته می‌شود
    return progress


@app.post("/api/stop/{jid}")
def stop(jid: str):
    """توقف کار در حال اجرا؛ پیشرفت ذخیره می‌ماند و با دادن دوبارهٔ همان لینک/فایل/چت ادامه پیدا می‌کند."""
    j = jobs.get(jid)
    if not j or j["status"] != "running":
        raise HTTPException(404, "این کار در حال اجرا نیست")
    j["cancel"] = True
    j["stage"] = "درخواست توقف ثبت شد (بعد از جملهٔ جاری متوقف می‌شود)..."
    return j


def _run(jid: str, source: str, visual: bool, fix: bool, handwriting: bool = False):
    j = jobs[jid]
    progress = _progress(j)
    try:
        if pipeline.is_page(source):                     # لینک صفحه: ویدیوهای داخل HTML با ریجکس پیدا می‌شوند
            n = pipeline.process_page(source, with_visual=visual, progress=progress, fix=fix)
        else:
            n = pipeline.process_media(source, with_visual=visual, progress=progress, fix=fix, handwriting=handwriting)
        j.update(status="done", chunks=n, stage="تمام شد" if n else "قبلاً پردازش شده بود", pct=100)
    except pipeline.Stopped:
        p = pipeline.load_partial(source)
        from textutils import fmt_time
        j.update(status="stopped", stage=f"متوقف شد؛ رونویسی تا {fmt_time(p.get('done_until', 0))} ذخیره ماند. "
                 "برای ادامه در کتابخانه «ادامه» را بزنید یا همان لینک/فایل را دوباره بدهید.")
    except pipeline.PendingIndex as e:
        j.update(status="warn", stage=str(e)[:600], pct=100)
    except Exception as e:
        msg = re.sub(r"\x1b\[[0-9;]*m|\[[0-9;]+m", "", str(e)).strip()
        j.update(status="error", stage=msg[:600])
    j["elapsed"] = int(time.time() - j["t"])
    if config.LOW_RAM != "0":
        transcriber.release()                            # Whisper بعد از پردازش در رم نماند (جای LLM و Reranker)


def _run_chat(jid: str, path: str, chat: str, fix: bool = False, redo: bool = False):
    j = jobs[jid]
    progress = _progress(j)
    try:
        r = chat_voices.ingest_chat(path, chat, progress=progress, fix=fix, redo=redo)
        stage = f"{r['new']} ویس جدید ایندکس شد" + (f" · {r['missing']} ویس بدون فایل" if r["missing"] else "")
        status = "done"
        if r.get("waiting"):
            import llm
            stage, status = f"{r['transcribed']} ویس رونویسی و ذخیره شد؛ {r['waiting']} ویس منتظر ایندکس. " + llm.OLLAMA_DOWN, "warn"
        if r.get("stopped"):
            stage, status = f"متوقف شد؛ {r['transcribed']} ویس در این اجرا ذخیره شد. با «ادامه» یا اجرای دوباره از ویس بعدی ادامه می‌یابد.", "stopped"
        if r.get("failed"):
            stage = f"{r['failed']} ویس رونویسی نشد" + (f" ({r['new']} ویس ایندکس شد)" if r["new"] else "") + ": " + r["errors"][0]
            status = "error" if not r["new"] and not r.get("transcribed") else status
        j.update(status=status, chunks=r["chunks"], pct=100, source=f"💬 {r['name']}", stage=stage[:600])
    except pipeline.Stopped:
        j.update(status="stopped", stage="متوقف شد")
    except Exception as e:
        j.update(status="error", stage=str(e)[:600])
    j["elapsed"] = int(time.time() - j["t"])
    if config.LOW_RAM != "0":
        transcriber.release()                            # Whisper بعد از پردازش در رم نماند (جای LLM و Reranker)


@app.post("/api/ingest_chat")
def ingest_chat(b: IngestChat):
    """ویس‌های یک پیوی: خواندن خروجی تلگرام، رونویسی محلی هر ویس و ایندکس با تاریخ/ساعت/فرستنده."""
    try:
        chat_voices.read_export(b.path, b.chat)                  # خطای مسیر/نام چت همان لحظه نمایش داده شود
    except Exception as e:
        raise HTTPException(400, str(e))
    jid = uuid.uuid4().hex[:8]
    jobs[jid] = {"id": jid, "source": b.path.strip(), "status": "running", "stage": "در صف", "chunks": 0,
                 "t": time.time(), "pct": None, "log": []}
    pool.submit(_run_chat, jid, b.path, b.chat, b.fix, b.redo)
    return jobs[jid]


@app.get("/api/chats")
def chats():
    """یک فهرست: هر داده مال کدام پیوی / گروه / کانال است (همان data/chats/_index.json)."""
    return chat_voices.write_manifest()


@app.get("/api/senders")
def senders(source: str):
    """فرستنده‌های ویس‌های یک چت (برای فیلتر)."""
    vs = chat_voices.load_record(source).get("voices", {}).values()
    return sorted({v.get("sender", "") for v in vs if v.get("sender")})


@app.get("/api/wordfreq")
def wordfreq_api(source: str, n: int = 40):
    """واژه‌های پرتکرار یک محتوا + واژه‌های انگلیسی آن با ترجمه و تعداد تکرار."""
    import wordfreq
    return wordfreq.word_freq(source, max(5, min(n, 200)))


@app.get("/api/voice")
def voice(source: str, msg: int):
    p = chat_voices.voice_file(source, msg)
    if not p:
        raise HTTPException(404, "فایل این ویس پیدا نشد (پوشهٔ خروجی تلگرام جابه‌جا یا پاک شده است)")
    return FileResponse(p, media_type="video/mp4" if p.suffix.lower() == ".mp4" else "audio/ogg")


@app.post("/api/ingest")
def ingest(b: Ingest):
    if any(j["status"] == "running" and j["source"] == b.source.strip() for j in jobs.values()):
        raise HTTPException(409, "همین مورد الان در صف یا در حال پردازش است")
    jid = uuid.uuid4().hex[:8]
    jobs[jid] = {"id": jid, "source": b.source.strip(), "status": "running", "stage": "در صف", "chunks": 0,
                 "t": time.time(), "pct": None, "log": []}
    pool.submit(_run, jid, b.source.strip(), b.visual, b.fix, b.handwriting)
    return jobs[jid]


class MoreFrames(BaseModel):
    source: str
    max: int = 40


def _run_frames(jid: str, source: str, mx: int):
    import more_frames
    j = jobs[jid]
    progress = _progress(j)
    try:
        entry = pipeline._db().get(source, {})
        progress("تحلیل فریم‌های بیشتر")
        n = more_frames.redo(source, entry, mx, log=lambda t: progress("تحلیل فریم‌های بیشتر", t))
        search._bm25["n"] = -1
        j.update(status="done" if n else "warn", chunks=n, stage=f"{n} قطعهٔ تصویری" if n else (j["log"][-1] if j["log"] else "کاری انجام نشد"),
                 pct=100)
    except pipeline.Stopped:
        j.update(status="stopped", stage="متوقف شد؛ قطعه‌های تصویری قبلی دست نخورد.")
    except Exception as e:
        j.update(status="error", stage=str(e)[:600])
    j["elapsed"] = int(time.time() - j["t"])


@app.post("/api/more_frames")
def more_frames_api(b: MoreFrames):
    """فریم‌های ذخیره‌شدهٔ یک ویدیو (تا b.max) دوباره با مدل تصویری تحلیل می‌شود؛ بدون دانلود و رونویسی دوباره."""
    src = b.source.strip()
    if any(j["status"] == "running" and j["source"] == src for j in jobs.values()):
        raise HTTPException(409, "همین مورد الان در حال پردازش است")
    jid = uuid.uuid4().hex[:8]
    jobs[jid] = {"id": jid, "source": src, "status": "running", "stage": "در صف (فریم‌های بیشتر)", "chunks": 0,
                 "t": time.time(), "pct": None, "log": []}
    pool.submit(_run_frames, jid, src, max(1, min(int(b.max), 200)))
    return jobs[jid]


class VocabBlock(BaseModel):
    fa: str
    en: str = ""


@app.post("/api/vocab_block")
def vocab_block(b: VocabBlock):
    """«این واژه انگلیسی نیست» (دکمهٔ × کنار واژه‌ها): از همهٔ نتیجه‌ها، پاسخ‌ها و جستجوی واژه‌ای کنار می‌رود."""
    import vocab
    if not b.fa.strip():
        raise HTTPException(400, "واژه خالی است")
    lst = vocab.block(b.fa, b.en)
    search._bm25["n"] = -1
    return {"blocked": len(lst)}


class Retrieve(BaseModel):
    question: str
    mode: str = "hybrid"
    k: int = 5
    expand: bool = False
    sources: list[str] | None = None


@app.post("/api/retrieve")
def retrieve_api(b: Retrieve):
    """فقط بازیابی (بدون نوشتن پاسخ با LLM) با زمان اجرا؛ برای ارزیابی (e2e_check.py)."""
    if b.mode not in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        raise HTTPException(400, "mode نامعتبر")
    t0, stats = time.time(), {}
    try:
        hits = search.retrieve(b.question, b.mode, b.k, b.expand, sources=b.sources, stats=stats)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    return {"ms": int((time.time() - t0) * 1000), "stats": json.loads(json.dumps(stats, ensure_ascii=False, default=str)),
            "hits": [{"rank": i, "score": round(h["score"], 4), "kind": h["payload"]["kind"], "url": h["payload"]["source_url"],
                      "start": h["payload"]["start"], "end": h["payload"]["end"], "text": h["payload"]["text"][:300]}
                     for i, h in enumerate(hits, 1)]}


@app.get("/api/chunks")
def chunks_api(source: str):
    """همهٔ قطعه‌های یک محتوا (گفتار و تصویر) به ترتیب زمان؛ برای ساختن پرسش‌های ارزیابی."""
    import indexer
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    c, off, out = indexer.client(), None, []
    if not c.collection_exists(config.COLLECTION):
        return []
    flt = Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source))])
    while True:
        pts, off = c.scroll(config.COLLECTION, scroll_filter=flt, limit=256, offset=off, with_payload=True)
        out += [{"kind": p.payload["kind"], "start": p.payload["start"], "end": p.payload["end"], "text": p.payload["text"],
                 "aliases": (p.payload.get("extra") or {}).get("aliases") or []} for p in pts]
        if off is None:
            break
    return sorted(out, key=lambda x: (x["start"], x["kind"]))


@app.get("/api/jobs")
def list_jobs(log: int = 80):
    """هر کار با `log` خط آخر متن زنده (رونوشت، اصلاح املایی، فریم‌ها، ایندکس)."""
    out = []
    for j in sorted(jobs.values(), key=lambda j: -j["t"]):
        out.append({**j, "log": j["log"][-log:] if log else [], "elapsed": j.get("elapsed") or int(time.time() - j["t"])})
    return out


@app.get("/api/library")
def library():
    return pipeline.list_library()


class Retitle(BaseModel):
    source: str
    title: str | None = None       # اگر داده شود همین ثبت می‌شود (retitle.py)؛ وگرنه با LLM ساخته می‌شود
    summary: str | None = None
    dry_run: bool = False


@app.post("/api/retitle")
def retitle(b: Retitle):
    """دکمهٔ «عنوان» در کتابخانه: عنوان معنی‌دار و چکیدهٔ یک‌خطی دوباره از روی متن ساخته می‌شود
    (اسم معنی‌دار فایل دست نمی‌خورد). عنوان قطعه‌های بانک برداری هم عوض می‌شود، بدون ساخت دوبارهٔ بردار."""
    import autotitle
    if b.source.startswith("telegram:"):
        raise HTTPException(400, "عنوان ویس‌های چت تلگرام از روی فرستنده و تاریخ ساخته می‌شود و عوض نمی‌شود")
    try:
        if b.title is not None or b.summary is not None:
            return autotitle.apply(b.source, (b.title or "").strip(), b.summary)
        r = autotitle.retitle(b.source, dry_run=b.dry_run)
    except KeyError:
        raise HTTPException(404, "این محتوا در کتابخانه نیست")
    if r.get("error"):
        raise HTTPException(503, "ساخت عنوان/چکیده ناموفق بود (Ollama روشن است؟): " + r["error"])
    return r


class Resume(BaseModel):
    source: str
    visual: bool = True


@app.post("/api/resume")
def resume(b: Resume):
    """«ادامه» در کتابخانه: کار نیمه‌کاره یا منتظر ایندکس، با همان منبع دوباره در صف قرار می‌گیرد."""
    src = b.source
    if src.startswith("telegram:"):
        rec = chat_voices.load_record(src)
        if not rec.get("export_dir"):
            raise HTTPException(404, "مسیر خروجی تلگرام این چت ثبت نشده؛ مسیر را دوباره در بخش چت بدهید.")
        return ingest_chat(IngestChat(path=str(Path(rec["export_dir"]) / "result.json"), chat=rec.get("name", "")))
    return ingest(Ingest(source=src, visual=b.visual))


class Export(BaseModel):
    sources: list[str] | None = None   # خالی = همهٔ کتابخانه
    times: bool = True                 # زمان هر جمله [mm:ss] کنار متن
    title: str = ""


@app.post("/api/export_docx")
def export_docx(b: Export):
    """همهٔ رونوشت‌های انتخاب‌شده در یک فایل Word (راست‌به‌چپ، عنوان هر فایل، زمان‌ها اختیاری)."""
    import docx_export
    from fastapi.responses import Response
    from urllib.parse import quote
    try:
        data, name = docx_export.export(b.sources, times=b.times, title=b.title)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f"attachment; filename=\"transcripts.docx\"; filename*=UTF-8''{quote(name)}"})


@app.post("/api/delete")
def delete(b: Delete):
    if any(j["status"] == "running" for j in jobs.values()):
        raise HTTPException(409, "تا پایان پردازش جاری صبر کنید")
    try:
        return pipeline.delete_media(b.source, delete_export=b.delete_export)
    except KeyError:
        raise HTTPException(404, "این محتوا در کتابخانه نیست")


@app.get("/api/storage")
def storage():
    return pipeline.storage()


@app.post("/api/cleanup")
def cleanup():
    if any(j["status"] == "running" for j in jobs.values()):
        raise HTTPException(409, "تا پایان پردازش جاری صبر کنید")
    return pipeline.cleanup()


@app.post("/api/ask")
def ask(b: Ask):
    if b.mode not in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        raise HTTPException(400, "mode نامعتبر")
    try:
        return search.answer(b.question, b.mode, k=b.k or None, expand=b.exp(), sources=b.sources, filters=b.filters(), clean=b.clean)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/api/ask_stream")
def ask_stream(b: Ask):
    """پاسخ زنده (NDJSON): مراحل جستجو، منابع با امتیاز، سپس متن پاسخ کلمه‌به‌کلمه."""
    if b.mode not in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        raise HTTPException(400, "mode نامعتبر")

    def gen():
        if any(j["status"] == "running" for j in jobs.values()):
            yield json.dumps({"type": "stage", "text": "⚠️ یک ویدیو در حال پردازش است و Ollama هم‌زمان مشغول آن است؛ پاسخ کندتر می‌آید."},
                             ensure_ascii=False) + "\n"
        try:
            for ev in search.answer_stream(b.question, b.mode, k=b.k or None, expand=b.exp(), sources=b.sources, filters=b.filters(),
                                           clean=b.clean):
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "text": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"
        yield json.dumps({"type": "done"}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/models")
def models():
    """مدل هر مرحله، و این‌که روی Ollama نصب است یا جایگزین آن استفاده می‌شود."""
    import llm
    have = llm.installed_models(refresh=True)
    stages = [("link", "تشخیص لینک صوت/ویدیو", config.LINK_MODEL, False), ("query", "گسترش پرسش", config.QUERY_MODEL, False),
              ("answer", "نوشتن پاسخ", config.ANSWER_MODEL, False), ("fix", "اصلاح املا و نگارش", config.FIX_MODEL, False),
              ("vision", "عکس و جدول", config.VISION_MODEL, True)]
    out = []
    for key, label, m, vis in stages:
        used = llm.resolve(m, vision=vis) if have else m
        out.append({"stage": key, "label": label, "model": m, "used": used, "installed": bool(have and llm._find(m, have))})
    emb = config.embed_id()
    if config.EMBED_PROVIDER == "ollama" and have:      # مدل embedding روی Ollama نصب است؟
        _emb_ok = bool(llm._find(config.OLLAMA_EMBED_MODEL, have))
    else:
        _emb_ok = None
    out += [{"stage": "embed", "label": "ساخت بردار", "model": emb, "used": emb, "installed": _emb_ok},
            {"stage": "rerank", "label": "رتبه‌بندی دقیق", "model": config.RERANK_MODEL if config.RERANK_ENABLED else "خاموش",
             "used": config.RERANK_MODEL if config.RERANK_ENABLED else "شباهت کسینوسی", "installed": None},
            {"stage": "whisper", "label": "گفتار به متن", "model": config.WHISPER_MODEL, "used": config.WHISPER_MODEL, "installed": None}]
    for x in out:
        if x["stage"] == "whisper":
            x["installed"] = config.hf_cached(config.whisper_repo(config.WHISPER_MODEL))
        elif x["stage"] == "embed" and config.EMBED_PROVIDER == "hf":
            x["installed"] = config.hf_cached(config.EMBED_MODEL)
        elif x["stage"] == "rerank" and config.RERANK_ENABLED:
            x["installed"] = config.hf_cached(config.RERANK_MODEL)
    if config.ENTITIES:
        out.append({"stage": "entities", "label": "استخراج نام‌ها", "model": config.ENTITY_MODEL, "used": config.ENTITY_MODEL,
                    "installed": __import__("entities").cached()})
    import handwriting
    hw = handwriting.status()
    bname = "Bina-0.4-" + ("Microscopy" if "Microscopy" in hw["detail"] else "Rizeh")
    out.append({"stage": "handwriting", "label": "دست‌نوشته", "model": bname,
                "used": {"bina": bname,"vision": config.VISION_MODEL + " (Bina نصب نیست)", "none": "خاموش"}[hw["engine"]],
                "installed": None})
    out.append({"stage": "voice_whisper", "label": "ویس به متن", "model": config.VOICE_WHISPER_MODEL, "used": config.VOICE_WHISPER_MODEL,
                "installed": config.hf_cached(config.whisper_repo(config.VOICE_WHISPER_MODEL))})
    import indexer
    return {"ollama": have is not None, "low_ram": config.LOW_RAM, "stages": out, "version": search.SEARCH_VERSION,
            "collection": config.COLLECTION, "reindex_needed": indexer.need_reindex(),
            "hf_cache": str(config.HF_HUB_CACHE), "hf_offline": config.HF_IS_OFFLINE}


@app.get("/api/entities")
def entities_api(n: int = 80):
    """پرتکرارترین نام‌های کتابخانه (GLiNER2) برای فهرست فیلتر؛ اگر خاموش یا خالی باشد فهرست خالی."""
    import entities
    import indexer
    if not indexer.collection_exists():
        return {"enabled": config.ENTITIES, "items": []}
    return {"enabled": config.ENTITIES, "items": entities.counts(search._all_docs()["docs"], top=n)}


@app.get("/api/frame")
def frame(path: str):
    p = Path(path).resolve()
    if config.FRAMES_DIR.resolve() not in p.parents or not p.is_file():   # فقط فریم‌های خود پروژه
        raise HTTPException(404)
    return FileResponse(p)
