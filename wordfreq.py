"""واژه‌های پرتکرار یک محتوا (ویدیو، صوت، چت یا سند) — فراوانی واژه (term frequency، لکچر ۱ و ۶).

  - واژه‌های گفتار (رونوشت) بدون واژه‌های ایست (stop words؛ لکچر ۲) و با نرمال‌سازی فارسی
  - واژه‌های انگلیسیِ ویدیو: «آیس کریم = ice cream = بستنی» با تعداد تکرار در گفتار و تصویرها
  - آمار: تعداد کل واژه‌ها و واژه‌های یکتا (اندازهٔ واژه‌نامه؛ قانون Heaps در لکچر ۵)
"""
import json
import re
from collections import Counter

import config
import vocab
from textutils import tokenize

# واژه‌های ایست فارسی محاوره‌ای و رسمی + انگلیسی (لکچر ۲: حذف واژه‌های پرتکرار کم‌معنا)
STOP = set("""
و در به از که این آن را رو با برای تا یا هم اما ولی اگر پس چون چه چی چیه کی کجا چرا چطور چطوری چگونه چند
است هست نیست بود بودن شد شده شود میشه می‌شه میشود می‌شود باشد باشه باشن هستند هستن بودند کرد کرده کردن کنه کنید کنیم کنم کن
میکنه میکنیم میکنید میکنن می‌کنه میکنم داره دارد دارن داریم دارید دارم داشت داشته گفت گفته میگه میگن میگیم بگیم بگید بگو
یه یک دو سه های ها ای اون اونو اینو اینا اونا همین همون همه هر خیلی دیگه دیگر حالا الان خب خوب بله نه آره اره باید بیاد
بریم میریم برو بره میره رفت اومد میاد بیا من تو او ما شما اونها ایشون مون تون شون ش م ت رو روی زیر توی تو پیش بعد قبل
مثل مثلا مثلاً یعنی واقعا واقعاً فقط هنوز دیگ وقتی کنار عنوان یکی چیزی چیز کار جا
the a an of to in on at for and or but is are was were be been it this that these those with as by from
i you he she we they my your our me him her them do does did not no yes so if then than there here what which who
""".split())
STOP = {t for w in STOP for t in tokenize(w)} | {"می", "شه", "نمی"}     # همان نرمال‌سازی متن (آ=ا، نیم‌فاصله)


def _texts(source: str) -> tuple[list[str], list[dict]]:
    """(متن‌های گفتار، payload قطعه‌های بانک برداری) برای یک محتوا."""
    import indexer
    import pipeline
    speech = []
    if source.startswith("telegram:"):
        import chat_voices
        for v in chat_voices.load_record(source).get("voices", {}).values():
            speech += [s.get("text", "") for s in v.get("segments") or []]
    else:
        tf = config.TRANSCRIPT_DIR / f"{pipeline.media_key(source)}.json"
        if tf.exists():
            speech = [s.get("text", "") for s in json.loads(tf.read_text(encoding="utf-8")).get("segments", [])]
        else:
            speech = [s.get("text", "") for s in pipeline.load_partial(source).get("segments", [])]
    payloads = []
    if indexer.collection_exists():
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        flt, off = Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source))]), None
        while True:
            got, off = indexer.client().scroll(config.COLLECTION, scroll_filter=flt, limit=256, offset=off, with_payload=True)
            payloads += [p.payload for p in got]
            if off is None:
                break
    if not speech:                                   # سند (PDF/عکس): متن قطعه‌ها
        speech = [p.get("text", "") for p in payloads if p.get("kind") == "text"]
    return speech, payloads


def _count(pattern: str, text: str) -> int:
    try:
        return len(re.findall(pattern, text, flags=re.I))
    except re.error:
        return 0


def word_freq(source: str, n: int = 40) -> dict:
    import search
    speech, payloads = _texts(source)
    toks = [t for x in speech for t in tokenize(x)]
    words = [t for t in toks if len(t) >= 2 and t not in STOP and not t.isdigit()]
    top = Counter(words).most_common(n)
    # واژه‌های انگلیسی: جفت‌های ذخیره‌شده در قطعه‌های همین محتوا (گفتار: فارسی‌نوشته، تصویر: انگلیسی + ترجمه)
    pairs = {}
    for p in payloads:
        for a in vocab.clean((p.get("extra") or {}).get("aliases")):
            key = a[1].lower()
            cur = pairs.setdefault(key, {"en": a[1], "fa": a[0], "meaning": a[2] if len(a) > 2 else "", "speech": 0, "visual": 0})
            if not cur["meaning"] and len(a) > 2:
                cur["meaning"] = a[2]
    full = "\n".join(speech)
    vis = "\n".join(p.get("text", "") for p in payloads if p.get("kind") == "visual")
    for e in pairs.values():
        e["speech"] = _count(rf"(?<![\w‌]){search._fa_pattern(e['fa'])}(?![\w])", full) if e["fa"] else 0
        e["speech"] += _count(rf"(?<![A-Za-z]){re.escape(e['en'])}(?![A-Za-z])", full)
        e["visual"] = _count(rf"(?<![A-Za-z]){re.escape(e['en'])}(?![A-Za-z])", vis)
        e["count"] = e["speech"] + e["visual"]
    english = sorted((e for e in pairs.values() if e["count"]), key=lambda e: (-e["count"], e["en"]))[:n]
    return {"source": source, "total": len(toks), "unique": len(set(toks)), "content_words": len(words),
            "words": [[w, c] for w, c in top], "english": english}
