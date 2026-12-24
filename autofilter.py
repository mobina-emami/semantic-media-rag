"""فیلتر خودکار از روی پرسش: «سیاوش چرا از آتش گذشت؟» => فقط قطعه‌هایی که نام سیاوش را دارند (همان فیلتر دستی نام‌ها).

۱. نام‌های پرسش: GLiNER2 (همان مدل ایندکس) + فهرست نام‌های خود کتابخانه (اگر مدل نباشد یا نامی را نبیند).
   فقط نامی پذیرفته می‌شود که در کتابخانه دست‌کم ENTITY_AUTO_MIN بار آمده باشد (شخصیت یا جا؛
   نامی که فقط از فهرست پیدا شده و GLiNER2 تأییدش نکرده باید دست‌کم LEXICON_MIN بار آمده باشد تا واژهٔ عامی مثل «تیر» فیلتر نشود).
   فیلتر در سطح منبع (ENTITY_AUTO_SCOPE=source، پیش‌فرض): جستجو در همهٔ بخش‌های گفتارها، داستان‌های شاهنامه و کتابی که
   دست‌کم ENTITY_AUTO_SRC_MIN بار از آن نام گفته‌اند؛ بخشی که فقط «او» می‌گوید (دلیل گذر از آتش) هم پیدا می‌شود.
   ENTITY_AUTO_SCOPE=chunk: فقط بخش‌هایی که خود نام را دارند.
۲. چند نام (رستم و سهراب): اول قطعه‌هایی که «همه» را دارند؛ اگر کمتر از ENTITY_AUTO_MIN_HITS بود، بزرگ‌ترین زیرمجموعهٔ نام‌ها
   که بس است (کم‌تکرارترین = دقیق‌ترین)؛ بعد «هر کدام»؛ باز کم بود: بدون فیلتر.
۳. گسترش پرسش با LLM در حالت «خودکار»: نام فیلتر شد و پرسش کامل است => لازم نیست؛ پرسش کوتاه و بی‌نام => گسترش.

    python autofilter.py "سیاوش چرا از آتش گذشت؟"     # فقط تشخیص (بانک را می‌خواند؛ سرور باید خاموش باشد)"""
import re
import time
from collections import Counter

import config
from textutils import normalize, tokenize

_LABELS = ("person", "location")
_PREFIX = ("داستان ", "کین ", "سوگ ")             # «داستان سیاوش» هم همان سیاوش است
_SKIP = {"شاهنامه", "شاه نامه", "فردوسی", "ایران", "خدا", "یزدان", "کین", "دیو", "شاه", "پادشاه", "شهنشاه", "پهلوان", "سپهبد", "سپه",
         "موبد", "اختر", "کیوان", "ماه", "شیر", "اوی", "ایدون", "باژخواه", "پهلوی", "گوپال"}   # نام همه‌جاحاضر یا واژهٔ عامی که GLiNER2 گاهی نام حساب کرده (کین، دیو)
_lex = {"n": -1}
LEXICON_MIN = 10


def squeeze(k: str) -> str:
    """سیاووش => سیاوش ، کیکاووس => کیکاوس (حرف تکراری پشت‌سرهم)"""
    return re.sub(r"(.)\1+", r"\1", k.replace(" ", ""))


def _payload(d: dict) -> dict:
    return d["payload"] if "payload" in d else d


def lexicon(docs: list[dict]) -> dict:
    """نام => {count, label, display}؛ یک بار برای هر اندازهٔ بانک."""
    if _lex["n"] == len(docs) and _lex.get("docs") is docs:
        return _lex["names"]
    c, lab, disp = Counter(), {}, {}
    for d in docs:
        ex = _payload(d).get("extra") or {}
        for l, names in (ex.get("entities") or {}).items():
            for n in names:
                k = normalize(n)
                lab.setdefault(k, Counter())[l] += 1
                disp.setdefault(k, n)
        for k in set(ex.get("entity_names") or []):
            c[k] += 1
    names = {k: {"count": n, "label": (lab.get(k) or Counter({"": 1})).most_common(1)[0][0], "display": disp.get(k, k)}
             for k, n in c.items()}
    _lex.update(n=len(docs), docs=docs, names=names)
    return names


def _word_in(k: str, qn: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", qn))


def _gliner(question: str) -> list[str]:
    if not (config.ENTITIES and config.ENTITY_AUTO_GLINER):
        return []
    try:
        import entities
        if not entities.cached() or entities.model() is None:
            return []
        out = entities.extract([question])
        return entities.names_of(out[0]) if out else []
    except Exception as e:
        print(f"[autofilter] GLiNER2: {e}")
        return []


def detect(question: str, docs: list[dict], gliner_names: list[str] | None = None) -> list[dict]:
    """نام‌های پرسش که در کتابخانه هستند: [{name, variants, count, label, via}]"""
    lex = lexicon(docs)
    qn = normalize(question)
    found = {}
    for k in gliner_names or []:
        k = normalize(k)
        if k in lex and _word_in(k, qn):
            found[k] = "GLiNER2"
    for k, v in lex.items():                              # فهرست نام‌های کتابخانه: نام کامل در پرسش
        if k not in found and len(k) >= 3 and _word_in(k, qn):
            found[k] = "فهرست نام‌ها"
    out = []
    for k, via in found.items():
        v = lex[k]
        least = config.ENTITY_AUTO_MIN if via == "GLiNER2" else max(config.ENTITY_AUTO_MIN, LEXICON_MIN)
        if k in _SKIP or v["count"] < least or v["label"] not in _LABELS:
            continue
        sq = squeeze(k)
        variants = sorted(x for x in lex if squeeze(x) == sq or any(x == p + k for p in _PREFIX))
        out.append({"name": v["display"], "key": k, "variants": variants, "label": v["label"], "via": via})
    keys = [o["key"] for o in out]                         # «سیاوش گرد» پیدا شد => «سیاوش» تنها کنار می‌رود
    out = [o for o in out if not any(o["key"] != k2 and _word_in(o["key"], k2) for k2 in keys)]
    for o in out:
        o["count"] = count(docs, [o["variants"]])
    return sorted(out, key=lambda o: qn.find(o["key"]))


def _ok(p: dict, groups: list[list[str]], sources=None) -> bool:
    if sources and p.get("source_url") not in sources:
        return False
    have = set((p.get("extra") or {}).get("entity_names") or [])
    return all(have & set(g) for g in groups)


def count(docs: list[dict], groups: list[list[str]], sources=None) -> int:
    return sum(_ok(_payload(d), groups, sources) for d in docs)


_TYPE = {"poem": "شاهنامه (گنجور)", "speech": "پادکست", "handwriting": "کتاب", "voice": "ویس"}


def source_type(p: dict) -> str:
    return _TYPE.get(p.get("visual_kind") or "", _TYPE.get(p.get("kind") or "", "سند"))


def matching_sources(docs: list[dict], groups: list[list[str]], sources=None, top: int = 30) -> list[dict]:
    """منابعی که قطعهٔ دارای این نام(ها) دارند، با تعداد؛ برای تیک‌خوردن در سایت."""
    c, meta = Counter(), {}
    for d in docs:
        p = _payload(d)
        if _ok(p, groups, sources):
            u = p.get("source_url")
            c[u] += 1
            meta.setdefault(u, (p.get("title") or u, source_type(p)))
    return [{"source": u, "title": meta[u][0], "type": meta[u][1], "count": n} for u, n in c.most_common(top)]


def plan(question: str, docs: list[dict], sources=None, gliner_names: list[str] | None = None) -> dict | None:
    """تصمیم فیلتر: {entities, groups, match: all|any, count, sources, note} یا None (نامی نبود یا فیلتر چیزی باقی نمی‌گذاشت)."""
    ents = detect(question, docs, gliner_names)
    if not ents:
        return None
    need = config.ENTITY_AUTO_MIN_HITS
    groups = [e["variants"] for e in ents]
    from itertools import combinations
    tries = [("all", list(range(len(ents))))]
    for size in range(len(ents) - 1, 0, -1):                 # زیرمجموعه‌ها: بزرگ‌تر اول، در هر اندازه دقیق‌ترین (کم‌تکرارترین)
        subs = sorted(combinations(range(len(ents)), size), key=lambda c: count(docs, [groups[i] for i in c], sources))
        tries += [("some", list(c)) for c in subs]
    for match, idx in tries:
        gs = [groups[i] for i in idx]
        n = count(docs, gs, sources)
        if n >= need:
            used = [ents[i] for i in idx]
            names = "، ".join(e["name"] for e in used)
            note = f"فقط بخش‌هایی که «{names}» را دارند"
            if match == "some":
                rest = "، ".join(e["name"] for e in ents if e not in used)
                note += f" («{rest}» هم آمده بود، ولی همه با هم کمتر از {need} بخش داشتند)"
            for i, e in enumerate(ents):
                e["used"] = i in idx
            return _scoped({"entities": ents, "groups": gs, "match": match, "count": n, "note": note}, docs, sources)
    if len(groups) > 1:
        gs = [sorted({x for g in groups for x in g})]
        n = count(docs, gs, sources)
        if n >= need:
            for e in ents:
                e["used"] = True
            return _scoped({"entities": ents, "groups": gs, "match": "any", "count": n,
                            "note": f"بخش‌هایی که دست‌کم یکی از «{'، '.join(e['name'] for e in ents)}» را دارند"}, docs, sources)
    return {"entities": ents, "groups": [], "match": "none", "count": 0, "sources": [],
            "note": f"نام «{'، '.join(e['name'] for e in ents)}» در کمتر از {need} بخش آمده؛ جستجو بدون فیلتر انجام شد"}


def _scoped(p: dict, docs: list[dict], sources=None) -> dict:
    """منابع تیک‌خورده؛ در حالت source جستجو در همهٔ بخش‌های همین منابع انجام می‌شود (scope_sources)."""
    srcs = matching_sources(docs, p["groups"], sources, top=500)
    p["scope"] = "chunk" if config.ENTITY_AUTO_SCOPE == "chunk" else "source"
    if p["scope"] == "source":
        keep = [s for s in srcs if s["count"] >= config.ENTITY_AUTO_SRC_MIN] or srcs
        urls = {s["source"] for s in keep}
        p["sources"] = keep
        p["scope_sources"] = [s["source"] for s in keep]
        p["count"] = sum(1 for d in docs if _payload(d).get("source_url") in urls)
        names = "، ".join(e["name"] for e in p["entities"] if e.get("used", True))
        kinds = Counter(s["type"] for s in keep)
        p["note"] = (f"جستجو فقط در منابعی که از «{names}» گفته‌اند: " + "، ".join(f"{n} {t}" for t, n in kinds.items())
                     + (p["note"][p["note"].find(" («"):] if p["match"] == "some" and " («" in p["note"] else ""))
    else:
        p["sources"] = srcs[:30]
    return p


def words(question: str) -> int:
    return len(tokenize(question))


def decide_expand(question: str, auto: dict | None) -> tuple[bool, str]:
    """گسترش پرسش با LLM لازم است؟ (فقط وقتی کاربر «خودکار» را انتخاب کرده)"""
    n = words(question)
    if auto and auto.get("groups") and config.ENTITY_SKIP_EXPAND and n >= config.ENTITY_SKIP_EXPAND_WORDS:
        return False, f"پرسش نام مشخص دارد و کامل است ({n} واژه): گسترش با LLM لازم نیست"
    if not (auto and auto.get("groups")) and n <= config.EXPAND_SHORT_WORDS:
        return True, f"پرسش کوتاه است و نام مشخصی ندارد ({n} واژه): با LLM گسترش داده می‌شود"
    return False, f"پرسش به‌اندازهٔ کافی روشن است ({n} واژه): بدون گسترش"


def run(question: str, docs: list[dict], sources=None) -> dict | None:
    t = time.time()
    g = _gliner(question)
    p = plan(question, docs, sources, g)
    if p is not None:
        p["seconds"] = round(time.time() - t, 2)
    return p


if __name__ == "__main__":
    import json
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    import search
    for q in sys.argv[1:]:
        r = run(q, search._all_docs()["docs"])
        print(q, "=>", json.dumps(r and {k: v for k, v in r.items() if k != "sources"}, ensure_ascii=False))
        print("   expand:", decide_expand(q, r))
