"""جستجو در ویس‌های یک چت خصوصی (پیوی) — ورودی: خروجی JSON تلگرام دسکتاپ.

در Telegram Desktop: چت را باز کنید → ⋮ → Export chat history → فقط «Voice messages» (و در صورت نیاز «Video messages»)
را تیک بزنید → Format: «Machine-readable JSON». پوشه‌ای مثل ChatExport_2026-11-19 ساخته می‌شود که result.json و
پوشهٔ voice_messages در آن است. مسیر همین پوشه را به برنامه بدهید.

هر ویس به‌صورت محلی با Whisper رونویسی می‌شود (با زمان شروع/پایان هر جمله) و با این اطلاعات ایندکس می‌شود:
فرستنده، تاریخ شمسی و میلادی، ساعت ارسال (به وقت ایران)، شمارهٔ پیام و ثانیهٔ داخل ویس.
بار دوم که خروجی تازه‌تری از همان چت بدهید، فقط ویس‌های جدید پردازش می‌شوند.
"""
import json
import re
import time
from datetime import datetime
from pathlib import Path

import config
import indexer
import transcriber
from textutils import describe_time, fmt_time

_MISSING = re.compile(r"^\(File (not included|exceeds)", re.I)


_TYPE_LABEL = {"private": "پیوی", "group": "گروه", "channel": "کانال"}


def chat_kind(t: str) -> str:
    """نوع چت در خروجی تلگرام (personal_chat, private_group, public_supergroup, private_channel, ...) ← private|group|channel"""
    t = (t or "").lower()
    return "channel" if "channel" in t else "group" if "group" in t else "private"


def type_label(kind: str) -> str:
    return _TYPE_LABEL.get(kind, "پیوی")


def chat_key(source: str) -> str:
    return re.sub(r"[^\w-]", "_", source)


def record_path(source: str) -> Path:
    return config.CHATS_DIR / f"{chat_key(source)}.json"


def load_record(source: str) -> dict:
    p = record_path(source)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_record(source: str, rec: dict):
    record_path(source).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


def _flatten_text(t) -> str:
    if isinstance(t, list):
        return "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
    return t or ""


def read_export(path: str | Path, chat_name: str = "") -> tuple[dict, Path]:
    """خواندن result.json؛ هم خروجی یک چت و هم خروجی کامل حساب (با انتخاب چت بر اساس نام) پشتیبانی می‌شود."""
    p = Path(str(path).strip().strip('"'))
    if p.is_dir():
        p = p / "result.json"
    if not p.is_file():
        raise FileNotFoundError(f"result.json پیدا نشد: {p}\nدر Telegram Desktop خروجی را با Format «Machine-readable JSON» بگیرید.")
    data = json.loads(p.read_text(encoding="utf-8"))
    root = p.parent
    if "messages" in data:
        return data, root
    chats = (data.get("chats") or {}).get("list") or []
    if not chats:
        raise ValueError("این فایل خروجی چت تلگرام نیست (کلید messages یا chats ندارد).")
    names = [c.get("name") or "" for c in chats]
    if chat_name:
        hits = [c for c in chats if (c.get("name") or "").strip().lower() == chat_name.strip().lower()]
        if hits:
            return hits[0], root
        raise ValueError(f"چتی با نام «{chat_name}» پیدا نشد. نام‌های موجود: " + "، ".join(n for n in names if n)[:800])
    raise ValueError("این خروجی چند چت دارد؛ نام چت را هم وارد کنید. نام‌های موجود: " + "، ".join(n for n in names if n)[:800])


def list_voices(chat: dict, root: Path) -> tuple[list[dict], int]:
    """ویس‌های چت به ترتیب زمان. خروجی: (ویس‌های دارای فایل، تعداد ویس‌هایی که فایلشان در خروجی نیست)."""
    out, missing = [], 0
    for m in chat.get("messages", []):
        if m.get("type") != "message" or m.get("media_type") not in config.CHAT_MEDIA_TYPES:
            continue
        f = m.get("file") or ""
        if not f or _MISSING.match(f) or not (root / f).is_file():
            missing += 1
            continue
        if m.get("date_unixtime"):
            unix = float(m["date_unixtime"])
        else:                                               # نسخه‌های قدیمی: ساعت محلی کامپیوتری که خروجی گرفته
            unix = datetime.fromisoformat(m["date"]).timestamp()
        out.append({"msg_id": int(m["id"]), "sender": m.get("from") or m.get("actor") or "ناشناس",
                    "sender_id": m.get("from_id", ""), "sent_unix": unix, "media_type": m["media_type"],
                    "duration": m.get("duration_seconds") or 0, "file": str((root / f).resolve()),
                    "forwarded_from": m.get("forwarded_from", ""), "caption": _flatten_text(m.get("text"))})
    out.sort(key=lambda v: (v["sent_unix"], v["msg_id"]))
    return out, missing


def voice_meta(v: dict, chat_name: str, kind: str = "private") -> dict:
    t = describe_time(v["sent_unix"], config.TIMEZONE)
    return {"chat": chat_name, "chat_type": kind, "chat_type_fa": type_label(kind), "msg_id": v["msg_id"], "sender": v["sender"], "sent_unix": v["sent_unix"],
            "jalali": t["jalali"], "gregorian": t["gregorian"], "clock": t["clock"], "weekday": t["weekday"],
            "voice_duration": v["duration"], "media_type": v["media_type"], "forwarded_from": v.get("forwarded_from", "")}


def voice_chunks(segs: list[dict], source: str, v: dict, chat_name: str, lang: str, kind: str = "private") -> list:
    meta = voice_meta(v, chat_name, kind)
    title = f"{meta['chat_type_fa']} «{chat_name}» · ویس {meta['sender']} — {meta['jalali']} ساعت {meta['clock'][:5]}"
    chunks = indexer.chunk_transcript(segs, source, title, lang, max_chars=config.VOICE_CHUNK_CHARS)
    for c in chunks:
        c.kind = "voice"
        c.extra = {**meta, "segs": [{"start": x["start"], "end": x["end"], "text": x["text"]}       # برای یافتن ثانیهٔ دقیق
                                    for x in segs if c.start <= x["start"] and x["end"] <= c.end]}
    return chunks


def write_manifest():
    """یک فایل که می‌گوید هر داده مال کدام پیوی / گروه / کانال است: data/chats/_index.json"""
    out = []
    for p in sorted(config.CHATS_DIR.glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({"source": r.get("source"), "name": r.get("name"), "type": r.get("type", "private"),
                    "type_fa": type_label(r.get("type", "private")), "voices": len(r.get("voices", {})),
                    "export_dir": r.get("export_dir", ""), "record": p.name})
    (config.CHATS_DIR / "_index.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def ingest_chat(path: str, chat_name: str = "", progress=None, limit: int | None = None, fix: bool | None = None,
                redo: bool = False) -> dict:
    """progress(stage, text=None, pct=None) مثل pipeline.process_media.
    fix: اصلاح غلط املایی رونوشت با LLM (متن خام در raw می‌ماند).  redo: ویس‌های قبلاً پردازش‌شده هم دوباره رونویسی شوند."""
    import pipeline
    say = progress or (lambda *a, **k: None)
    fix = config.VOICE_FIX if fix is None else fix
    chat, root = read_export(path, chat_name)
    name = chat.get("name") or chat_name or root.name
    kind = chat_kind(chat.get("type", ""))
    source = f"telegram:{chat.get('id') or chat_key(name)}"
    voices, missing = list_voices(chat, root)
    rec = load_record(source) or {"source": source, "name": name, "voices": {}}
    if redo and rec.get("voices"):
        _delete_points(source)
        rec["voices"] = {}
        say("حذف رونوشت‌های قبلی", "♻️ رونوشت‌های قبلی این چت حذف شد تا با تنظیمات جدید دوباره رونویسی شوند")
    rec.update(name=name, type=kind, export_dir=str(root.resolve()))
    done = rec["voices"]
    todo = [v for v in voices if str(v["msg_id"]) not in done]
    for v in voices:                                     # خروجی تازه ممکن است جای دیگری باشد: مسیر فایل به‌روز شود
        if str(v["msg_id"]) in done:
            done[str(v["msg_id"])]["file"] = v["file"]
    if limit:
        todo = todo[:limit]
    pend = [k for k, v in done.items() if v.get("indexed") is False]   # رونویسی شده ولی ایندکس نشده (Ollama خاموش بود)
    say("خواندن خروجی تلگرام", f"💬 چت «{name}»: {len(voices)} ویس، {len(voices) - len(todo)} قبلاً پردازش شده، {len(todo)} ویس جدید"
        + (f"، {len(pend)} ویس رونویسی‌شده منتظر ایندکس" if pend else "")
        + (f"؛ {missing} ویس فایلش در خروجی نیست (هنگام Export گزینهٔ Voice messages را تیک بزنید)" if missing else ""), 0)
    import llm
    up = config.EMBED_PROVIDER != "ollama" or llm.ollama_up()
    if not up:
        say("Ollama خاموش است", "⚠️ Ollama خاموش است: ویس‌ها فقط رونویسی و ذخیره می‌شوند و ایندکس بعداً (با Ollama روشن و اجرای دوباره) "
            "انجام می‌شود، بدون رونویسی دوباره.")
        fix = False
    n_chunks, t0, failed, errors, n_ok, n_wait, stopped = 0, time.time(), 0, [], 0, 0, False

    def index(v, segs, lang) -> bool:
        """درج در بانک برداری؛ اگر Ollama در دسترس نباشد False (ویس با indexed=False ثبت می‌شود)."""
        nonlocal n_chunks, up
        if not up:
            return False
        ch = voice_chunks(segs, source, v, name, lang, kind)
        try:
            indexer.add_chunks(ch)
        except Exception as e:
            if not llm.is_down_error(e):
                raise
            up = False
            say("Ollama خاموش است", "⚠️ اتصال به Ollama قطع شد؛ از این به بعد ویس‌ها فقط رونویسی و ذخیره می‌شوند.")
            return False
        n_chunks += len(ch)
        return True
    try:
        if pend and up:                                  # اول ویس‌هایی که قبلاً رونویسی شده‌اند، بدون رونویسی دوباره
            say("ایندکس ویس‌های رونویسی‌شده", f"🗂 ایندکس {len(pend)} ویس که قبلاً (با Ollama خاموش) رونویسی شده بودند")
            for k in pend:
                d = done[k]
                v = {"msg_id": d["msg_id"], "sender": d.get("sender", ""), "sent_unix": d["sent_unix"],
                     "duration": d.get("voice_duration", 0), "media_type": d.get("media_type", ""),
                     "forwarded_from": d.get("forwarded_from", "")}
                if index(v, d.get("segments", []), d.get("language", "fa")):
                    d.pop("indexed", None)
                    _save_record(source, rec)
                else:
                    break
        transcriber.warnings.clear()
        for i, v in enumerate(todo, 1):
            meta = voice_meta(v, name, kind)
            head = f"{meta['sender']} · {meta['jalali']} {meta['clock'][:5]}"
            say(f"رونویسی ویس {i}/{len(todo)}", f"🎙 ویس {i}/{len(todo)} — {head} ({fmt_time(v['duration'])})",
                int(100 * (i - 1) / max(len(todo), 1)))
            try:
                segs, lang = transcriber.transcribe(Path(v["file"]), voice=True)
            except Exception as e:                        # ثبت نمی‌شود تا دفعهٔ بعد دوباره امتحان شود
                if type(e).__name__ == "Stopped":
                    raise
                failed += 1
                err = str(e)
                if err not in errors:
                    errors.append(err)
                    say(f"رونویسی ویس {i}/{len(todo)}", f"⚠️ ویس {v['msg_id']} رونویسی نشد: {err[:400]}")
                else:
                    say(f"رونویسی ویس {i}/{len(todo)}", f"⚠️ ویس {v['msg_id']} رونویسی نشد (همان خطای بالا)")
                continue
            for w in transcriber.warnings:
                if w not in errors:
                    errors.append(w)
                    say(f"رونویسی ویس {i}/{len(todo)}", f"⚠️ {w}")
            if fix and segs and config.LLM_PROVIDER != "none":
                try:
                    segs = transcriber.polish(segs)
                except Exception as e:
                    if not llm.is_down_error(e):
                        raise
                    fix = False
            ok = index(v, segs, lang)
            n_ok += ok
            n_wait += not ok
            done[str(v["msg_id"])] = {**meta, "file": v["file"], "language": lang, "segments": segs,
                                      **({} if ok else {"indexed": False})}
            _save_record(source, rec)                     # پس از هر ویس ذخیره می‌شود تا قطع‌شدن کار، پیشرفت را از بین نبرد
            for s in segs:                                # (بعد از ذخیره: توقف وسط نمایش متن، این ویس را از دست نمی‌دهد)
                say(f"رونویسی ویس {i}/{len(todo)}", f"   [{fmt_time(s['start'])}] {s['text']}"
                    + (f"   (خام: {s['raw']})" if s.get("raw") else ""))
    except Exception as e:
        if type(e).__name__ != "Stopped":
            raise
        stopped = True
    finally:                                              # حتی با توقف/خطا: کتابخانه هم‌گام با ویس‌های ذخیره‌شده
        _save_record(source, rec)
        db = pipeline._db()
        old = db.get(source, {})
        waiting = sum(1 for d in done.values() if d.get("indexed") is False)
        db[source] = {"title": f"💬 {type_label(kind)} «{name}»", "kind": "chat", "chat_type": kind, "voices": len(done),
                      "pending_voices": waiting,
                      "speech_chunks": (0 if redo else old.get("speech_chunks", 0)) + n_chunks, "visual_chunks": 0}
        pipeline._save(db)
        write_manifest()
        import search
        search._bm25["n"] = -1
    took = int(time.time() - t0)
    waiting = db[source]["pending_voices"]
    if stopped:
        say("متوقف شد", f"⏹ متوقف شد. {n_ok + n_wait} ویس در این اجرا ذخیره شد؛ با اجرای دوباره از ویس بعدی ادامه پیدا می‌کند.", 100)
    elif failed:
        say("پایان با خطا", f"❌ {failed} از {len(todo)} ویس رونویسی نشد" + (f"؛ {n_ok} ویس در {took} ثانیه ایندکس شد ({n_chunks} قطعه)" if n_ok else "")
            + ". ویس‌های ناموفق ثبت نشدند و با اجرای دوباره، فقط همان‌ها پردازش می‌شوند.", 100)
    elif waiting:
        say("پایان (بدون ایندکس)", f"⏸ {n_ok + n_wait} ویس رونویسی شد؛ {waiting} ویس هنوز ایندکس نشده. " + llm.OLLAMA_DOWN, 100)
    else:
        say("پایان", f"✅ {n_ok} ویس جدید در {took} ثانیه رونویسی و ایندکس شد ({n_chunks} قطعه)", 100)
    return {"source": source, "name": name, "type": kind, "voices": len(voices), "new": n_ok, "failed": failed,
            "errors": errors[:3], "missing": missing, "chunks": n_chunks, "waiting": waiting, "transcribed": n_ok + n_wait,
            "stopped": stopped}


def _delete_points(source: str):
    indexer.delete_source(source)                # از بانک همهٔ مدل‌های embedding


def voice_file(source: str, msg_id: int) -> Path | None:
    """فقط فایل‌هایی که خودِ برنامه از خروجی تلگرام ثبت کرده است (نه هر مسیر دلخواه)."""
    v = load_record(source).get("voices", {}).get(str(msg_id))
    p = Path(v["file"]) if v and v.get("file") else None
    return p if p and p.is_file() else None
