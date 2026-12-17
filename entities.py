"""استخراج نام‌ها با GLiNER2 (اختیاری، محلی، روی CPU): نام شخصیت‌ها، جاها و آثار هر قطعه (مثلاً رستم، سهراب، توران).

نام‌ها در payload هر قطعه ذخیره می‌شوند (extra.entities و extra.entity_names)؛ متن بردار عوض نمی‌شود، پس برای
ویدیوهای قبلی بازسازی بردار لازم نیست. کاربرد: نمایش نام‌ها زیر هر نتیجه، فیلتر «فقط بخش‌هایی که از رستم گفته‌اند»
و امتیاز اضافهٔ کوچک (ENTITY_BONUS) برای بخشی که نامِ آمده در پرسش را دارد.

    python entities.py --test "سهراب پسر رستم در سمنگان به دنیا آمد"   # آزمایش فارسی روی یک جمله
    python entities.py --sample 5                                       # آزمایش روی ۵ قطعهٔ بانک (بدون ذخیره)
    python entities.py                                                  # افزودن نام‌ها به قطعه‌های قبلی بانک
    python entities.py --redo                                           # از نو برای همهٔ قطعه‌ها (بعد از عوض‌کردن برچسب‌ها)

روشن‌کردن: در .env بگذارید ENTITIES=1 و یک بار با VPN اجرا کنید: python download_models.py
فارسی رسماً در فهرست زبان‌های آزموده‌شدهٔ GLiNER2 نیست؛ اول با --test و --sample نتیجه را ببینید."""
import re
import sys
import time

import config
from textutils import normalize

_model = None
_err = ""
# برچسب انگلیسی (مدل با برچسب انگلیسی بهتر کار می‌کند) => توضیح برای مدل، نام فارسی برای نمایش
LABELS = {
    "person": ("name of a person, hero, king, queen, demon or character (for example in the Shahnameh: Rostam, Sohrab, Zal)",
               "شخصیت‌ها"),
    "location": ("name of a land, country, city, mountain, river or place (for example Turan, Iran, Samangan, Zabol)", "جاها"),
    "work": ("title of a book, poem, story or epic (for example Shahnameh)", "آثار"),
    "organization": ("name of an organization, army, tribe, dynasty or group", "گروه‌ها"),
    "event": ("name of a battle, war or historical event", "رویدادها"),
}
_BAD = {"او", "اون", "ایشان", "من", "ما", "شما", "آنها", "اینها", "این", "آن", "خب", "پسر", "پدر", "مادر", "شاه", "پهلوان"}


def labels() -> dict:
    """برچسب‌های فعال: ENTITY_LABELS در .env (پیش‌فرض person,location,work). برچسب ناشناخته هم پذیرفته می‌شود."""
    out = {}
    for x in config.ENTITY_LABELS:
        out[x] = LABELS.get(x, (x, x))
    return out


def label_names() -> dict:
    return {k: v[1] for k, v in labels().items()}


def available() -> bool:
    try:
        import gliner2  # noqa: F401
        return True
    except Exception:
        return False


def cached() -> bool:
    """مدل روی دیسک هست؟ (فقط نگاه به پوشه، بدون اینترنت)"""
    return config.hf_cached(config.ENTITY_MODEL)


def model():
    """بارگذاری یک‌بارهٔ مدل؛ اگر نصب/دانلود نشده باشد None (و ایندکس بدون نام‌ها ادامه پیدا می‌کند)."""
    global _model, _err
    if _model is not None or _err:
        return _model
    try:
        from gliner2 import AutoExtractor
    except Exception as e:
        _err = f"بستهٔ gliner2 نصب نیست (pip install \"gliner2[local]\"): {e}"
        print(f"[entities] {_err}")
        return None
    try:
        t = time.time()
        with config.hf_proxy():
            _model = AutoExtractor.from_pretrained(config.ENTITY_MODEL)
        print(f"[entities] {config.ENTITY_MODEL} بارگذاری شد ({time.time() - t:.0f} ثانیه)")
    except Exception as e:
        _err = f"مدل {config.ENTITY_MODEL} بارگذاری نشد (python download_models.py با VPN): {type(e).__name__}: {str(e)[:200]}"
        print(f"[entities] {_err}")
    return _model


def release():
    global _model
    _model = None


def clean(names, text: str = "") -> list[str]:
    """نام‌های تمیز و بی‌تکرار؛ نامی که در خود متن نیست (یا ضمیر و واژهٔ عام است) کنار می‌رود."""
    out, seen, nt = [], set(), normalize(text) if text else ""
    for n in names or []:
        n = n.get("text", "") if isinstance(n, dict) else str(n)
        n = re.sub(r"^[\s«»\"'()\[\]،,.:؛!?؟-]+|[\s«»\"'()\[\]،,.:؛!?؟-]+$", "", n).strip()
        k = normalize(n)
        if len(k) < 2 or len(k) > 40 or k in _BAD or k.isdigit() or k in seen:
            continue
        if nt and k not in nt:
            continue
        seen.add(k)
        out.append(n)
    return out


def _parse(r: dict, text: str) -> dict:
    ents = (r or {}).get("entities", r or {}) or {}
    res = {}
    for lab in labels():
        names = clean(ents.get(lab) or [], text)
        if names:
            res[lab] = names[:20]
    return res


def extract(texts: list[str]) -> list[dict]:
    """[{label: [نام، ...]}] برای هر متن. بدون مدل: فهرست خالی."""
    m = model()
    if m is None or not texts:
        return []
    schema = {k: v[0] for k, v in labels().items()}
    th = config.ENTITY_THRESHOLD
    try:
        rs = m.batch_extract_entities(texts, schema, batch_size=config.ENTITY_BATCH, threshold=th)
    except TypeError:                                       # نسخه‌های قدیمی‌تر بسته
        rs = [m.extract_entities(t, schema, threshold=th) for t in texts]
    return [_parse(r, t) for r, t in zip(rs, texts)]


def names_of(ents: dict) -> list[str]:
    """همهٔ نام‌ها، نرمال‌شده (برای فیلتر Qdrant و تطبیق با پرسش)."""
    out = []
    for v in (ents or {}).values():
        for n in v:
            k = normalize(n)
            if k and k not in out:
                out.append(k)
    return out


def _target(ch) -> bool:
    """کدام قطعه‌ها: گفتار، ویس، متن سند/دست‌نوشته (توصیف صحنهٔ فریم ارزش ندارد)."""
    return ch.kind in ("speech", "voice", "text") or ch.visual_kind in ("handwriting", "slide", "table")


def enrich(chunks, log=print, force: bool = False) -> int:
    """هنگام ایندکس: نام‌های هر قطعه در ch.extra. خاموش (ENTITIES=0) یا بدون مدل: کاری نمی‌کند."""
    if not config.ENTITIES:
        return 0
    todo = [c for c in chunks if _target(c) and (force or "entities" not in c.extra)]
    if not todo or model() is None:
        return 0
    t, n = time.time(), 0
    step = max(1, config.ENTITY_BATCH * 4)
    for i in range(0, len(todo), step):
        part = todo[i:i + step]
        for ch, e in zip(part, extract([c.text for c in part])):
            ch.extra["entities"] = e
            ch.extra["entity_names"] = names_of(e)
            n += bool(e)
    log(f"🏷 نام‌ها (GLiNER2): {n} از {len(todo)} قطعه نام داشتند ({time.time() - t:.0f} ثانیه)")
    return n


def query_hit(query_norm: str, payload: dict) -> bool:
    """نامی از این قطعه (رستم) به‌صورت واژهٔ کامل در پرسش آمده است؟"""
    names = (payload.get("extra") or {}).get("entity_names") or []
    for k in names:
        if len(k) >= 2 and re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", query_norm):
            return True
    return False


def payload_view(extra: dict) -> list[dict]:
    """برای نمایش زیر نتیجه: [{label, name, names}]"""
    ln = label_names()
    ents = (extra or {}).get("entities") or {}
    return [{"label": k, "name": ln.get(k, k), "names": v} for k, v in ents.items() if v]


def counts(docs: list[dict], sources=None, top: int = 80) -> list[dict]:
    """پرتکرارترین نام‌ها در کتابخانه (هر قطعه یک بار) برای فهرست فیلتر."""
    from collections import Counter
    c, lab, disp = Counter(), {}, {}
    for d in docs:
        p = d["payload"] if "payload" in d else d
        if sources and p.get("source_url") not in sources:
            continue
        for l, names in ((p.get("extra") or {}).get("entities") or {}).items():
            for n in names:
                k = normalize(n)
                c[k] += 1
                lab.setdefault(k, l)
                disp.setdefault(k, n)
    ln = label_names()
    return [{"key": k, "name": disp[k], "label": lab[k], "label_name": ln.get(lab[k], lab[k]), "count": n}
            for k, n in c.most_common(top)]


# ---------- برای قطعه‌های قبلی بانک ----------
def backfill(redo: bool = False, sample: int = 0, log=print) -> int:
    import indexer
    if model() is None:
        log(_err)
        return 0
    c = indexer.client()
    if not c.collection_exists(config.COLLECTION):
        log("بانک برداری خالی است.")
        return 0
    pts, off = [], None
    while True:
        batch, off = c.scroll(config.COLLECTION, limit=256, offset=off, with_payload=True)
        pts += batch
        if off is None:
            break
    todo = [p for p in pts if p.payload.get("kind") in ("speech", "voice", "text")
            or p.payload.get("visual_kind") in ("handwriting", "slide", "table")]
    if not redo:
        todo = [p for p in todo if "entities" not in (p.payload.get("extra") or {})]
    if sample:
        todo = todo[:sample]
    log(f"{len(todo)} قطعه برای استخراج نام (از {len(pts)})")
    t, done = time.time(), 0
    step = max(1, config.ENTITY_BATCH * 4)
    for i in range(0, len(todo), step):
        part = todo[i:i + step]
        res = extract([p.payload["text"] for p in part])
        for p, e in zip(part, res):
            if sample:
                log("—" * 40 + "\n" + p.payload["text"][:300] + "\n=> " +
                    ("؛ ".join(f"{label_names().get(k, k)}: {'، '.join(v)}" for k, v in e.items()) or "(هیچ نامی)"))
                continue
            extra = dict(p.payload.get("extra") or {}, entities=e, entity_names=names_of(e))
            c.set_payload(config.COLLECTION, payload={"extra": extra}, points=[p.id])
            done += 1
        if not sample:
            log(f"  {min(i + step, len(todo))}/{len(todo)}  ({time.time() - t:.0f} ثانیه)")
    return done


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    a = sys.argv[1:]
    config.ENTITIES = True
    if a[:1] == ["--test"]:
        txt = " ".join(a[1:]) or "در داستان رستم و سهراب، سهراب پسر رستم و تهمینه در سمنگان به دنیا آمد و به سپاه افراسیاب در توران پیوست."
        print(txt)
        r = extract([txt])
        print(r[0] if r else _err)
    elif a[:1] == ["--sample"]:
        backfill(sample=int(a[1]) if len(a) > 1 else 5)
    else:
        n = backfill(redo="--redo" in a)
        print(f"تمام شد: نام‌های {n} قطعه ذخیره شد.")
