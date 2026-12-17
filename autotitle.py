"""عنوان و چکیدهٔ خودکار برای ویس/ویدیو/سند بعد از رونویسی.

- اگر اسم فایل (بدون پیشوند هش آپلود و پسوند) معنی‌دار باشد، همان (تمیزشده) عنوان می‌شود.
- اگر بی‌معنی باشد (AUD-20261209-WA0003، file_12، VID_2026...، هش/شناسه)، LLM محلی یک عنوان کوتاه فارسی
  فقط از روی متن رونوشت می‌سازد.
- برای همه، یک خط چکیده («بحث دربارهٔ چیست») فقط از روی متن.
خطای LLM هرگز پردازش را خراب نمی‌کند: عنوان قبلی می‌ماند و چکیده خالی."""
import json
import re
import time
from pathlib import Path

import config
import llm

_HASH_PREFIX = re.compile(r"^(?:[0-9a-f]{8,12}_)+", re.I)       # پیشوند محتوای آپلود: a1b2c3d4e5_ (گاهی دوبار)
_JUNK_WORDS = {
    "aud", "audio", "vid", "video", "img", "image", "pic", "photo", "ptt", "voice", "voices", "vn", "rec", "record",
    "recording", "recorder", "screen", "screenrecord", "screenrecording", "file", "files", "clip", "track", "new",
    "untitled", "download", "downloaded", "output", "out", "sample", "test", "tmp", "temp", "copy", "dsc", "dcim",
    "mvi", "mov", "mp", "mpeg", "whatsapp", "telegram", "signal", "doc", "document", "scan", "scanned", "media",
    "movie", "sound", "message", "msg", "part", "final", "edit", "edited", "export", "unknown", "noname", "camera",
    "cam", "wa", "tg", "ig", "insta", "instagram", "youtube", "yt", "aparat", "hd", "sd", "fhd", "uhd", "low", "high",
    "mp3", "mp4", "ogg", "opus", "wav", "m4a", "mkv", "webm", "pdf", "jpg", "jpeg", "png", "am", "pm",
    "at", "on", "in", "of", "the", "an", "and", "to", "for", "from", "by", "with", "no", "nr", "ep", "vol",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "از", "به", "در", "با", "تا", "که", "را",
    "فایل", "ویس", "صدا", "ویدیو", "ویدئو", "فیلم", "عکس", "جدید", "ضبط", "صوت", "پیام",
}
_ZW = "‌‍‎‏"


def clean_name(name: str) -> str:
    """«a1b2c3d4e5_شاهنامه_رستم_و_سهراب_قسمت_۳.mp3» => «شاهنامه رستم و سهراب قسمت ۳»"""
    name = re.split(r"[\\/]", str(name))[-1]
    name = _HASH_PREFIX.sub("", name)
    if re.search(r"\.[A-Za-z0-9]{1,5}$", name):
        name = name[: name.rfind(".")]
    name = re.sub(r"[_\-.+=~\[\](){}]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def _is_word(tok: str) -> bool:
    t = tok.strip(_ZW + "'\"«»،,;:!?؟")
    if len(t) < 2 or not t.replace("‌", "").isalpha():
        return False
    if t.lower() in _JUNK_WORDS:
        return False
    if re.fullmatch(r"[0-9a-fA-F]{6,}", t):                       # شناسهٔ هگز که فقط حرف است (deadbeefcafe)
        return False
    if re.fullmatch(r"[A-Z]{1,4}", t) and len(t) <= 3:             # AUD / VID / IMG / DSC ...
        return False
    return True


def name_quality(name: str) -> str:
    """keep = معنی‌دار (دست‌کم دو واژهٔ واقعی) | hint = فقط یک واژه (مثل «خطر E5P1») | junk = بی‌معنی."""
    words = [t for t in clean_name(name).split() if _is_word(t)]
    return "keep" if len(words) >= 2 else "hint" if words else "junk"


def title_quality(title: str, source: str = "") -> str:
    """کیفیت عنوانی که از وب/آپارات آمده؛ نشانی یا اسم فایل خام => junk."""
    t = (title or "").strip()
    if not t or t == source or t.startswith(("http://", "https://", "www.")):
        return "junk"
    return name_quality(t)


def is_local(source: str) -> bool:
    return not source.startswith(("http://", "https://", "telegram:"))


def excerpt(text: str, n: int | None = None) -> str:
    """ابتدای متن + نمونه‌ای از وسط و آخر (برای سرعت روی CPU)."""
    n = n or config.TITLE_CHARS
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= n + 1200:
        return text
    k = 600
    mid = len(text) // 2
    return f"{text[:n]} … {text[mid - k // 2: mid + k // 2]} … {text[-k:]}"


PROMPT = """Below is an excerpt of an automatic speech-to-text transcript (it may contain recognition errors).
Using ONLY this text (no outside knowledge, do not invent names, numbers or facts that are not in it), reply with JSON:
{{"title": "a short Persian title of the main topic, 3 to 7 words", "summary": "ONE short Persian sentence of at most 18 words saying what the discussion is about"}}
Write both in Persian (Farsi). No quotes, no markdown. Output only the JSON.

TRANSCRIPT:
{text}"""


def _strip(s: str) -> str:
    s = re.sub(r"\s*\[\d+\]", "", str(s or ""))                     # شمارهٔ منبع [1]
    s = re.sub(r"[*#`_>\[\]]+", " ", s)
    s = re.sub(r"^\s*(?:title|summary|عنوان|چکیده|خلاصه)\s*[:：]\s*", "", s, flags=re.I)
    s = s.strip().strip("\"'«»“”‘’").strip()
    return re.sub(r"\s+", " ", s)


_DANGLING = {"و", "در", "از", "به", "با", "برای", "که", "را", "تا", "یا", "های", "of", "and", "the", "in", "to", "for", "or"}


def _trim(words: list[str], n: int) -> list[str]:
    """حداکثر n واژه، بدون «و/در/از» آویزان در آخر."""
    words = words[:n]
    while words and words[-1].strip("،,") in _DANGLING:
        words.pop()
    return words


def clean_title(t: str, max_words: int = 8) -> str:
    t = _strip(t).strip(" .،:-–—")
    return " ".join(_trim(t.split(), max_words)).strip(" ،,")


def clean_summary(s: str, max_words: int = 28) -> str:
    s = _strip(s)
    if not s:
        return ""
    s = re.sub(r"\s*\[\d+\]", "", s.split("\n")[0]).strip()
    m = re.match(r"(.+?[.!?؟])(\s|$)", s)                          # فقط جملهٔ اول
    if m and len(m.group(1).split()) >= 4:
        s = m.group(1)
    w = s.split()
    if len(w) > max_words:                                          # بلند: تا آخرین ویرگول قبل از سقف، وگرنه همان سقف
        cut = " ".join(w[:max_words])
        k = max(cut.rfind("،"), cut.rfind(","))
        s = (cut[:k] if k > len(cut) // 2 else " ".join(_trim(w, max_words))).strip(" ،,") + "…"
    return s


def ask(text: str, model: str | None = None) -> dict:
    """یک فراخوانی LLM: {"title", "summary", "sec"}؛ خطا را بالا می‌اندازد."""
    t0 = time.time()
    prompt = PROMPT.format(text=excerpt(text))
    try:
        out = llm.chat(prompt, max_tokens=160, model=model or config.TITLE_MODEL)
    except ConnectionError:                                         # قطع لحظه‌ای Ollama (عوض‌شدن مدل در رم): یک‌بار دیگر
        time.sleep(3)
        out = llm.chat(prompt, max_tokens=160, model=model or config.TITLE_MODEL)
    try:
        d = llm.parse_json(out)
        if not isinstance(d, dict):
            raise ValueError
        title, summary = d.get("title", ""), d.get("summary", "")
    except Exception:                                               # JSON نداد: خط اول عنوان، خط دوم چکیده
        lines = [x for x in (_strip(l) for l in out.splitlines()) if x and x not in "{}"]
        title, summary = (lines + ["", ""])[:2]
    return {"title": clean_title(title), "summary": clean_summary(summary), "sec": round(time.time() - t0, 1)}


def make(source: str, title: str, text: str, hint_llm: bool = True) -> dict:
    """عنوان و چکیدهٔ نهایی یک محتوا (title = عنوان فعلی؛ برای فایل محلی اسم خود فایل ملاک است).
    خروجی: {"title", "summary", "orig_name", "changed": عنوان عوض شد, "how": keep|llm|llm+hint|old, "sec", "error"}"""
    local = is_local(source)
    if local:
        orig, q = clean_name(source), name_quality(source)
        orig_name = _HASH_PREFIX.sub("", re.split(r"[\\/]", source)[-1])
        fallback = orig or title or source                          # بدون LLM: دست‌کم بدون هش و پسوند
    else:
        orig, q, orig_name = title or "", title_quality(title, source), title or ""
        fallback = title or source
    res = {"title": fallback, "summary": "", "orig_name": orig_name, "changed": False,
           "how": "keep" if q == "keep" else "old", "sec": 0.0, "error": ""}
    need_title = config.AUTO_TITLE and (q == "junk" or (q == "hint" and hint_llm))
    if source.startswith("telegram:") or config.LLM_PROVIDER == "none" or not (text or "").strip() \
            or not (need_title or config.AUTO_SUMMARY):
        res["changed"] = res["title"] != title
        return res
    try:
        d = ask(text)
        res["sec"] = d["sec"]
        if config.AUTO_SUMMARY:
            res["summary"] = d["summary"]
        if need_title and d["title"]:
            res["title"] = f"{d['title']} ({orig})" if q == "hint" and local else d["title"]
            res["how"] = "llm+hint" if q == "hint" and local else "llm"
    except Exception as e:                                          # هرگز پردازش را خراب نکند
        res["error"] = str(e)[:200]
        print(f"[autotitle] ناموفق ({source[:60]}): {e}")
    res["changed"] = res["title"] != title
    return res


# ---------- محتواهای قبلی (retitle.py و دکمهٔ «عنوان» در کتابخانه) ----------
def source_text(source: str, max_chunks: int = 60) -> str:
    """متن یک محتوا: از رونوشت ذخیره‌شده، وگرنه از قطعه‌های بانک برداری (برای PDF/عکس)."""
    import pipeline
    f = config.TRANSCRIPT_DIR / f"{pipeline.media_key(source)}.json"
    if f.exists():
        try:
            t = json.loads(f.read_text(encoding="utf-8"))
            return " ".join(s.get("text", "") for s in t.get("segments", []))
        except Exception:
            pass
    try:
        import indexer
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        pts, _ = indexer.client().scroll(config.COLLECTION, limit=max_chunks, with_payload=True,
                                         scroll_filter=Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source))]))
        pts = sorted(pts, key=lambda p: p.payload.get("start", 0))
        return " ".join(p.payload.get("text", "") for p in pts)
    except Exception:
        return ""


def set_chunk_titles(source: str, title: str) -> None:
    """عنوان همهٔ قطعه‌های این منبع در همهٔ بانک‌ها (بدون ساخت دوبارهٔ بردار)."""
    import indexer
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
    for name in indexer.all_collections():
        indexer.client().set_payload(name, payload={"title": title}, points=FilterSelector(
            filter=Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source))])))


def apply(source: str, title: str, summary: str, orig_name: str = "") -> dict:
    """ذخیرهٔ عنوان/چکیده در کتابخانه و عنوان قطعه‌ها در بانک برداری."""
    import pipeline
    db = pipeline._db()
    if source not in db:
        raise KeyError(source)
    e = db[source]
    old = e.get("title", "")
    if title and title != old:
        e.setdefault("orig_name", orig_name or old)
        e["title"] = title
        set_chunk_titles(source, title)
    if summary is not None:
        e["summary"] = summary
    pipeline._save(db)
    try:
        import search
        search._bm25["n"] = -1
    except Exception:
        pass
    return {"source": source, **e}


def retitle(source: str, dry_run: bool = False) -> dict:
    """تولید دوبارهٔ عنوان و چکیدهٔ یک محتوای کتابخانه (برای وب، عنوان اصلی ذخیره‌شده ملاک است)."""
    import pipeline
    db = pipeline._db()
    if source not in db:
        raise KeyError(source)
    e = db[source]
    cur = e.get("title", "") if is_local(source) else (e.get("orig_name") or e.get("title", ""))
    r = make(source, cur, source_text(source))
    if not dry_run and not r["error"]:
        apply(source, r["title"], r["summary"] or e.get("summary", ""), r["orig_name"])
    return {**r, "old_title": e.get("title", "")}
