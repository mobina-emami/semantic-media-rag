"""واژه‌های انگلیسیِ فارسی‌نوشته در رونوشت (مدل ترانه «ice cream» را «آیس کریم» می‌نویسد).

موقع ایندکس، LLM محلی این واژه‌ها را در هر قطعه پیدا می‌کند و سه شکل هر واژه کنار قطعه ذخیره می‌شود:
    آیس کریم = ice cream = بستنی
این خط فقط در بردار، BM25 و متنی که به LLM پاسخ‌دهنده می‌رود اضافه می‌شود؛ رونوشت اصلی و متن نمایشی دست نمی‌خورد.
پس جستجو با «بستنی»، «ice cream» یا «آیس کریم» همان قطعه را پیدا می‌کند و پاسخ «ice cream» هم از متن ویدیو حساب می‌شود.
ضد توهم: واژهٔ فارسی‌نوشته باید واقعاً در متن همان قطعه باشد، و شکل انگلیسی فقط حروف لاتین."""
import re

import config
import llm
from textutils import normalize

PROMPT = """Below are numbered excerpts of Persian speech-to-text. Persian speakers often say ENGLISH words (e.g. in an English lesson),
and the transcript writes those English words in Persian letters, e.g. "آیس کریم" = "ice cream", "لیدی باگ" = "ladybug", "اپل" = "apple".
For each excerpt, find ONLY such English words/phrases written in Persian letters (not normal Persian words).
For each one give: the exact Persian-letter form as it appears in the excerpt, the English word, and its Persian meaning.
Return ONLY JSON like: {{"1": [["آیس کریم", "ice cream", "بستنی"]], "2": []}}

{items}"""

PROMPT_EN = """Below are numbered English texts that describe images or video frames (including on-screen text such as labels).
For each text, list the meaningful English words/phrases (nouns, labels shown on screen, key terms; NOT single letters,
NOT generic words like image, chart, text, letter, colorful), each with:
its Persian translation, and how a Persian speaker writes the English word in Persian letters.
Return ONLY JSON like: {{"1": [["آیس کریم", "ice cream", "بستنی"], ["لمپ", "lamp", "چراغ"]], "2": []}}
(order: Persian-letter spelling, English word exactly as in the text, Persian translation)

{items}"""

_LATIN = re.compile(r"^[A-Za-z][A-Za-z '\-]{0,40}$")
_GENERIC = set("image picture photo chart text letter letters colorful word words alphabet scene frame background screen "
               "video person man woman child children title description".split())


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", normalize(t).replace("آ", "ا")).strip()


# ---------- فیلتر تلفظی: «آیس کریم» واقعاً شبیه «ice cream» خوانده می‌شود، ولی «از» شبیه «from» نیست ----------
_FA = {"ب": "b", "پ": "p", "ت": "t", "ط": "t", "ث": "s", "س": "s", "ص": "s", "ج": "j", "چ": "C", "ح": "h", "ه": "h",
       "خ": "h", "د": "d", "ذ": "z", "ز": "z", "ض": "z", "ظ": "z", "ژ": "j", "ر": "r", "ش": "S", "غ": "g", "ق": "g",
       "ف": "f", "ک": "k", "ك": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n"}          # واکه‌ها (ا آ و ی ع ء) حساب نمی‌شوند


def _skel_fa(t: str) -> str:
    out = "".join(_FA.get(ch, "") for ch in t)
    return re.sub(r"(.)\1+", r"\1", out)


def _skel_en(t: str) -> str:
    t = re.sub(r"[^a-z]", "", t.lower())
    for a, b in (("tch", "C"), ("ch", "C"), ("sh", "S"), ("ph", "f"), ("th", "t"), ("ck", "k"), ("gh", "g"), ("wh", "v"),
                 ("qu", "kv"), ("x", "ks")):
        t = t.replace(a, b)
    t = re.sub(r"c(?=[eiy])", "s", t)
    t = re.sub(r"g(?=[eiy])", "j", t)
    t = t.replace("c", "k").replace("q", "k")
    t = re.sub(r"[aeiouyw]", "", t)                        # واکه‌ها؛ w و y در فارسی «و/ی» می‌شوند (واکه حساب شده)
    t = t.replace("v", "")                                 # «و» فارسی هم حذف شد؛ پس v را هم حذف کن
    return re.sub(r"(.)\1+", r"\1", t)


def sounds_like(fa: str, en: str) -> bool:
    """آیا شکل فارسی‌نوشته تلفظ همان واژهٔ انگلیسی است؟ (مقایسهٔ اسکلت هم‌خوان‌ها با فاصلهٔ ویرایشی)"""
    from tolerant import edit_distance
    a, b = _skel_fa(fa), _skel_en(en)
    if not a or not b:
        return False
    if min(len(a), len(b)) <= 3:                           # واژهٔ کوتاه: فقط اسکلت برابر («محتوا» ≠ most، «سلام» ≠ spam)
        return a == b
    return edit_distance(a, b) / max(len(a), len(b)) <= 0.2   # (۰٫۳۴ قبلی «بهتون = button» و «صبر = sidebar» را می‌پذیرفت)


# ---------- فهرست سیاه: واژه‌های فارسی که شبیه انگلیسی‌اند («ریلی» = حمل ریلی، نه really) ----------
# با دکمهٔ «×» کنار هر واژه در نتیجه‌های سایت اضافه می‌شود (data/vocab_block.json). بدون ساخت دوبارهٔ بانک اثر می‌کند.
DEFAULT_BLOCK = [["ریلی", "really"], ["پرتغال", "portugal"]]
_blk = {"mtime": None, "set": set()}


def _block_path():
    return config.DATA_DIR / "vocab_block.json"


def block_list() -> list:
    import json
    p = _block_path()
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    except Exception:
        return []


def _blocked() -> set:
    p = _block_path()
    m = p.stat().st_mtime if p.exists() else 0
    if _blk["mtime"] != m:
        _blk["set"] = {(_norm(str(x[0])), str(x[1]).lower() if len(x) > 1 and x[1] else "*") for x in DEFAULT_BLOCK + block_list()
                       if isinstance(x, (list, tuple)) and x}
        _blk["mtime"] = m
    return _blk["set"]


def block(fa: str, en: str = "") -> list:
    """یک واژه را برای همیشه از واژه‌های انگلیسی کنار بگذار (en خالی = آن شکل فارسی با هر معادل انگلیسی)."""
    import json
    lst = block_list()
    item = [fa.strip(), en.strip().lower()]
    if item[0] and item not in lst:
        lst.append(item)
        _block_path().write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
    _blk["mtime"] = None
    return lst


def is_blocked(fa: str, en: str) -> bool:
    b, f = _blocked(), _norm(fa)
    return (f, str(en).lower()) in b or (f, "*") in b


# ---------- واژه‌های رایج فارسی: هرگز «انگلیسیِ فارسی‌نوشته» نیستند (باگ e2e: «کنید = wikipedia»، «هستیم = system») ----------
COMMON_FA = set("""
و در به از که این آن را رو با برای تا یا هم اما ولی اگر پس چون چه چی چیه کی کجا چرا چطور چطوری چگونه چند
است هست نیست بود بودن شد شده شود میشه بشه باشد باشه باشن هستند هستن هستم هستی هستیم هستید بودند بودیم بودنش
کرد کرده کردن کردم کردی کردیم کردید کردین کردند کنه کنید کنین کنیم کنم کن کنند کنن میکنه میکنیم میکنید میکنین میکنن میکنم
داره دارد دارن داریم دارید دارم داشت داشته گفت گفته میگه میگن میگیم بگیم بگید بگین بگو بدید بدین بده میده میدیم
یه یک دو سه های ها ای اون اونو اینو اینا اونا همین همون همه هر خیلی دیگه دیگر حالا الان خب خوب بله نه اره باید بیاد
بریم میریم برو بره میره رفت اومد میاد بیا میاین بیاین من تو او ما شما اونها ایشون مون تون شون رو روی زیر توی پیش بعد قبل
مثل مثلا یعنی واقعا فقط هنوز وقتی کنار عنوان یکی چیزی چیز کار جا اینجا انجا اونجا اینطوری اینجوری
میتونین میتونید میتونیم میتونم میتونه بتونین بتونید میخوایم میخواین میخوام میخواد بخوایم بخواین بذارید بذارین میذارم
ببینیم ببینید ببینین میبینیم میبینید میبینین نشون نشان بدیم داریم بیایم بزنیم بزنید بزنین میزنیم میزنین میزنید
متن صورت ممنونم ممنون مرسی بررسی نمودار موبایل گوشی سایت صفحه بخش قسمت مورد موارد سری درست غلط دقیق تفاوت
دانلود انلاین ویدیو ویدئو فیلم عکس تصویر جدول عدد شماره کلمه کلمات واژه نوشته نوشتیم نوشتن ابزار نرم افزار
سراغ سوال جواب نظر نظرات نظراتتون اول اخر وسط بالا پایین بیشتر کمتر بیشترین کمترین زیاد کم خیلی تمام کل
""".split())
COMMON_FA = {_norm(w) for w in COMMON_FA}


def _fa_tokens(t: str) -> list:
    return [w for w in _norm(t).split() if w]


def is_common_fa(fa: str) -> bool:
    """آیا شکل فارسی (یا یکی از واژه‌هایش) واژهٔ رایج فارسی است؟"""
    return any(w in COMMON_FA for w in _fa_tokens(fa))


def clean(aliases) -> list:
    """واژه‌های ذخیره‌شده (حتی قدیمی‌ها) دوباره با فیلتر تلفظی، واژه‌های رایج فارسی و فهرست سیاه سنجیده می‌شوند."""
    return [a for a in (aliases or []) if isinstance(a, (list, tuple)) and len(a) >= 2 and sounds_like(str(a[0]), str(a[1]))
            and not is_common_fa(str(a[0])) and not is_blocked(str(a[0]), str(a[1]))]


def _valid(item, text_n: str, mode: str = "fa"):
    """mode=fa: واژهٔ فارسی‌نوشته باید در متن (رونوشت) باشد.  mode=en: واژهٔ انگلیسی باید در متن (توضیح تصویر) باشد
    و ترجمهٔ فارسی داشته باشد."""
    if not (isinstance(item, (list, tuple)) and len(item) >= 2):
        return None
    fa, en = str(item[0]).strip(), str(item[1]).strip()
    mean = str(item[2]).strip() if len(item) > 2 else ""
    if not fa or not _LATIN.match(en):
        return None
    if mode == "en":
        if en.lower() in _GENERIC or len(en) < 2 or not re.search(rf"(?<![a-z]){re.escape(en.lower())}(?![a-z])", text_n):
            return None
        if not mean or re.search(r"[A-Za-z]", mean):
            return None
    elif _norm(fa) not in text_n:                                      # باید واقعاً در همین قطعه آمده باشد
        return None
    if re.search(r"[A-Za-z]", fa) or len(fa) > 40:
        return None
    if mean and (re.search(r"[A-Za-z]", mean) or len(mean) > 40):
        mean = ""
    if not sounds_like(fa, en):                           # واژهٔ فارسی که LLM فقط ترجمه کرده (از = from) پذیرفته نمی‌شود
        return None
    return [fa, en.lower(), mean]


def wanted(kind: str) -> bool:
    if config.LLM_PROVIDER != "ollama":
        return False
    return {"speech": config.VOCAB_ALIASES, "voice": config.VOCAB_ALIASES_VOICE, "visual": config.VOCAB_VISUAL}.get(kind, False)


def mode_of(kind: str) -> str:
    return "en" if kind == "visual" else "fa"


def find_aliases(texts: list[str], mode: str = "fa") -> list[list]:
    """برای هر متن، فهرست [فارسی‌نوشته، انگلیسی، معنی]. خطای LLM => None برای آن متن‌ها (ایندکس متوقف نمی‌شود
    و دفعهٔ بعد دوباره امتحان می‌شود)."""
    out = [None for _ in texts]
    step = max(1, config.VOCAB_BATCH)
    for b in range(0, len(texts), step):
        part = list(range(b, min(b + step, len(texts))))
        items = "\n\n".join(f"[{j + 1}] {texts[i][:1200]}" for j, i in enumerate(part))
        try:
            d = llm.parse_json(llm.chat((PROMPT_EN if mode == "en" else PROMPT).format(items=items), max_tokens=700,
                                        model=config.QUERY_MODEL))
        except Exception as e:
            print(f"[vocab] {type(e).__name__}: {str(e)[:150]}")
            continue
        if not isinstance(d, dict):
            continue
        for j, i in enumerate(part):
            got, seen = d.get(str(j + 1)) or [], set()
            tn = _norm(texts[i]).lower() if mode == "en" else _norm(texts[i])
            out[i] = []
            for it in (got if isinstance(got, list) else [])[:20]:
                v = _valid(it, tn, mode)
                if v and v[1] not in seen:
                    seen.add(v[1])
                    out[i].append(v)
    return out


def enrich(chunks) -> int:
    """aliases را در chunk.extra می‌گذارد (فقط قطعه‌هایی که هنوز ندارند). خروجی: تعداد واژه‌های پیدا شده."""
    todo = [c for c in chunks if wanted(c.kind) and "aliases" not in c.extra and c.text.strip()]
    if not todo:
        return 0
    found = [None] * len(todo)
    for mode in ("fa", "en"):
        idx = [i for i, c in enumerate(todo) if mode_of(c.kind) == mode]
        if idx:
            for i, a in zip(idx, find_aliases([todo[i].text for i in idx], mode)):
                found[i] = a
    for c, a in zip(todo, found):
        if a is not None:                                  # None = LLM جواب نداد: دفعهٔ بعد دوباره
            c.extra["aliases"] = a
    got = [a for a in found if a]
    n = sum(len(a) for a in got)
    if n:
        print(f"[vocab] {n} واژهٔ انگلیسیِ فارسی‌نوشته پیدا شد (مثلاً {' = '.join(got[0][0][:2])})")
    return n


# ---------- بررسی دوم با جملهٔ اطراف واژه: «ریلی» در «جاده‌ای و ریلی» فارسی است (rail)، نه really ----------
VERIFY_PROMPT = """Persian speech transcript snippets (often lessons that use English technical terms). In each, a word in Persian
letters was detected as an English word. Your job is ONLY to catch false alarms: answer "fa" ONLY when you are SURE the word is an
ordinary Persian word whose PERSIAN meaning fits the sentence (e.g. "ریلی" in "حمل جاده‌ای و ریلی" = Persian railway, NOT "really").
English terms and loanwords used by the speaker stay "en": "لیکوئید" = liquid, "سالید" = solid, "پورتبل" = portable,
"ارتیکل" = article, "تنک" = tank, "فلمبل" = flammable, "آیس کریم" = ice cream. If unsure, answer "en".
Return ONLY JSON like: {{"1": "en", "2": "fa"}}

{items}"""


def _context(text: str, fa: str, width: int = 90) -> str:
    t, w = _norm(text), _norm(fa)
    i = t.find(w)
    if i < 0:
        return t[:2 * width]
    return t[max(0, i - width): i + len(w) + width]


def verify(chunks, dry_run: bool = False) -> int:
    """واژه‌های فارسی‌نوشتهٔ گفتار که هنوز بررسی نشده‌اند، با جملهٔ اطرافشان یک بار دیگر از LLM پرسیده می‌شوند.
    فقط قطعه‌هایی که واژه دارند (چند درخواست کوتاه؛ رونویسی کند نمی‌شود). خروجی: تعداد واژه‌های حذف‌شده."""
    if not getattr(config, "VOCAB_VERIFY", True) or config.LLM_PROVIDER != "ollama":
        return 0
    todo = [(c, a) for c in chunks if c.kind in ("speech", "voice") and c.extra.get("aliases") and not c.extra.get("aliases_checked")
            for a in c.extra["aliases"] if isinstance(a, (list, tuple)) and len(a) >= 2]
    if not todo:
        return 0
    verdict, step = {}, 12
    for b in range(0, len(todo), step):
        part = todo[b:b + step]
        items = "\n".join(f'[{j + 1}] word: «{a[0]}» (candidate English: {a[1]}) | sentence: «{_context(c.text, a[0])}»'
                          for j, (c, a) in enumerate(part))
        try:
            d = llm.parse_json(llm.chat(VERIFY_PROMPT.format(items=items), max_tokens=300, model=config.LLM_MODEL))
        except Exception as e:
            print(f"[vocab] بررسی واژه‌ها ناموفق: {type(e).__name__}: {str(e)[:120]}")
            continue
        if not isinstance(d, dict):
            continue
        for j, (c, a) in enumerate(part):
            v = str(d.get(str(j + 1), "")).strip().lower()
            if v in ("en", "fa"):
                verdict[(id(c), str(a[0]), str(a[1]))] = v
    dropped = 0
    for c in {id(c): c for c, _ in todo}.values():
        al = [a for a in c.extra["aliases"] if isinstance(a, (list, tuple)) and len(a) >= 2]
        keys = [(id(c), str(a[0]), str(a[1])) for a in al]
        if not all(k in verdict for k in keys):
            continue                                    # LLM جواب کامل نداد: دفعهٔ بعد دوباره
        keep = [a for a, k in zip(al, keys) if verdict[k] == "en"]
        dropped += len(al) - len(keep)
        for a, k in zip(al, keys):
            if verdict[k] == "fa":
                print(f"[vocab] «{a[0]}» اینجا فارسی است، نه {a[1]} => " + ("حذف می‌شود (آزمایشی؛ چیزی ذخیره نشد)" if dry_run else "حذف شد")
                      + f"  | {_context(c.text, a[0], 50)}")
        if dry_run:
            continue
        c.extra["aliases"] = keep
        c.extra["aliases_checked"] = True
    return dropped


def alias_line(payload_or_extra: dict) -> str:
    ex = payload_or_extra.get("extra", payload_or_extra) or {}
    al = clean(ex.get("aliases"))
    if not al:
        return ""
    return "واژه‌ها / English words: " + "؛ ".join(" = ".join(x for x in a if x) for a in al)


def index_text(text: str, extra: dict) -> str:
    """متنی که بردار و BM25 از آن ساخته می‌شود: (خط زمینه +) متن قطعه + خط واژه‌ها.
    خط زمینه (extra["ctx"]، build_ctx.py): عنوان گفتار/داستان و نام‌های این بخش و بخش قبلی؛ فقط در بانک‌های __ctx هست."""
    line = alias_line(extra)
    text = f"{text}\n{line}" if line else text
    ctx = (extra or {}).get("ctx")
    return f"{ctx}\n{text}" if ctx and config.CONTEXT_LINE else text



# ---------- پیوند تصویر و گفتار (بدون LLM) ----------
# اگر در تصویرِ ویدیو «insect» دیده شده و در گفتار همان ویدیو «اینسکت» آمده، همان واژه به قطعهٔ گفتار هم اضافه می‌شود؛
# حتی وقتی LLM موقع ایندکس آن را از قلم انداخته باشد.
_EN_STOP = set("the and with for are was this that from have has its into onto over under some there their they them "
               "what which while who whom about above below near next very also just only than then these those "
               "on-screen objects object table key facts fact kind scene slide diagram formula code".split())


def _visual_words(chunks) -> dict:
    """واژه‌های انگلیسی قطعه‌های تصویری: {en: معنی فارسی}"""
    out = {}
    for c in chunks:
        if c.kind != "visual":
            continue
        for a in clean(c.extra.get("aliases")):
            out.setdefault(str(a[1]).lower(), a[2] if len(a) > 2 else "")
            if len(a) > 2 and a[2]:
                out[str(a[1]).lower()] = a[2]
        for line in c.text.splitlines():                 # «ladybug = کفشدوزک» در خط اشیا
            for en, fa in re.findall(r"([A-Za-z][A-Za-z \-]{1,30}?)\s*=\s*([^;=\n]+)", line):
                en = en.strip().lower()
                if en and not out.get(en) and not re.search(r"[A-Za-z]", fa):
                    out[en] = fa.strip()[:40]
        # (هر واژهٔ انگلیسیِ دیده‌شده روی صفحه، مثل wikipedia یا machine در اسکرین‌شات سایت، دیگر پیوند نمی‌خورد: فقط اشیا و واژه‌های تأییدشده)
    return {en: fa for en, fa in out.items() if en not in _GENERIC and en not in _EN_STOP and len(_skel_en(en)) >= 3}


def cross_link(chunks) -> set:
    """به قطعه‌های گفتارِ هر منبع، واژه‌های انگلیسیِ دیده‌شده در تصویرهای همان منبع را که فارسی‌نوشته در گفتار آمده‌اند
    اضافه می‌کند. خروجی: اندیس قطعه‌هایی که تغییر کردند."""
    if not getattr(config, "VOCAB_CROSS", True):
        return set()
    by_src = {}
    for i, c in enumerate(chunks):
        by_src.setdefault(c.source_url, []).append(i)
    changed = set()
    for idx in by_src.values():
        words = _visual_words([chunks[i] for i in idx])
        if not words:
            continue
        skel = {en: _skel_en(en) for en in words}
        for i in idx:
            c = chunks[i]
            if c.kind not in ("speech", "voice"):
                continue
            toks = [t for t in _norm(c.text).split()]
            cands = {t for t in toks if len(t) >= 4 and t not in COMMON_FA} | \
                    {f"{a} {b}" for a, b in zip(toks, toks[1:]) if a not in COMMON_FA and b not in COMMON_FA and len(a + b) >= 4}
            have = {str(a[1]).lower() for a in (c.extra.get("aliases") or []) if isinstance(a, (list, tuple)) and len(a) > 1}
            add, used = [], {_norm(str(a[0])) for a in (c.extra.get("aliases") or []) if isinstance(a, (list, tuple)) and a}
            used = {w for u in used for w in u.split()}
            for en, mean in words.items():
                if en in have:
                    continue
                for t in sorted(cands, key=len):
                    if any(w in used for w in t.split()):
                        continue
                    s = _skel_fa(t)
                    if len(s) >= 3 and s == skel[en]:          # اسکلت هم‌خوان‌ها دقیقاً برابر (نه فقط شبیه)
                        add.append([t, en, mean])
                        have.add(en)
                        used.update(t.split())
                        break
            if add:
                c.extra["aliases"] = list(c.extra.get("aliases") or []) + add
                changed.add(i)
    return changed
