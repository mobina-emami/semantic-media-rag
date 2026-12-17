"""تطبیق بیت‌های شاهنامه که در پادکست‌ها خوانده شده‌اند با متن اصلی (گنجور، چاپ مسکو).

رونوشت گفتار (Whisper) بیت را با غلط می‌نویسد؛ پس تطبیق تقریبی است:
  ۱) هر مصراع شاهنامه به n-gram حرفی (بدون فاصله) شکسته و در یک نمایهٔ وارونه گذاشته می‌شود
  ۲) برای هر قطعهٔ گفتار، مصراع‌هایی که بیشترین n-gram مشترک را دارند نامزد می‌شوند
  ۳) نامزدها با rapidfuzz.partial_ratio (هم‌ترازی زیررشته) سنجیده می‌شوند؛ اگر هر دو مصراع بیت پیدا شوند امتیاز بالاتر است.
خروجی: بیت درست، داستان، شمارهٔ بیت، لینک همان بیت در گنجور و معنی بیت (coupletSummary گنجور، اگر باشد).

متن بیت‌ها از پوشهٔ data/shahnameh می‌آید (همان دانلود shahnameh.py). برای این‌که تطبیق همهٔ شاهنامه را
بشناسد ولی همهٔ شاهنامه در نتیجه‌های جستجو نیاید، می‌شود فقط متن را دانلود کرد (بدون درج در بانک برداری):

    python verses.py --fetch-all        # دانلود متن همهٔ ۶۱ داستان برای تطبیق (یک بار، چند دقیقه)
    python verses.py --scan             # همهٔ پادکست‌ها را بگرد و بیت‌های خوانده‌شده را فهرست کن (سرور خاموش باشد)
    python verses.py "متن یک تکه"       # آزمایش روی یک متن
"""
import glob
import json
import os
import re
import sys
import threading
from collections import Counter, defaultdict

from rapidfuzz import fuzz

import config
from textutils import normalize

CACHE = config.DATA_DIR / "shahnameh"
SITE = "https://ganjoor.net"
N = 3                                                    # طول n-gram حرفی
MIN_MISRA = 12                                           # مصراع کوتاه‌تر (بی‌فاصله) تطبیق داده نمی‌شود
ONE = float(os.getenv("VERSE_ONE", "84"))                # یک مصراع تنها دست‌کم این امتیاز
BOTH = float(os.getenv("VERSE_BOTH", "72"))              # هر دو مصراع بیت دست‌کم این امتیاز
_lock = threading.Lock()
_idx: dict | None = None


def _key(t: str) -> str:
    """فقط حروف فارسی، بدون فاصله و اعراب: «به نامِ خداوند» => «بهنامخداوند»."""
    t = normalize(t).replace("آ", "ا").replace("ة", "ه").replace("ء", "")
    return re.sub(r"[^ء-ی]", "", t)


def _grams(k: str) -> set:
    return {k[i:i + N] for i in range(len(k) - N + 1)}


def _load() -> dict:
    """همهٔ مصراع‌های دانلودشده + نمایهٔ وارونهٔ n-gram. یک بار ساخته می‌شود."""
    global _idx
    with _lock:
        if _idx is not None:
            return _idx
        story_of, url_of = {}, {}
        try:
            root = json.loads((CACHE / "cat_33.json").read_text(encoding="utf-8"))["cat"]["children"]
        except Exception:
            root = []
        for s in root:
            f = CACHE / f"cat_{s['id']}.json"
            if f.is_file():
                for p in json.loads(f.read_text(encoding="utf-8"))["cat"].get("poems") or []:
                    story_of[p["id"]], url_of[p["id"]] = s["title"], s["fullUrl"]
        misras, couplets = [], []                          # misra: (couplet_id, pos, key) ؛ couplet: dict
        for f in glob.glob(str(CACHE / "poem_*.json")):
            d = json.loads(open(f, encoding="utf-8").read())
            by = defaultdict(list)
            for v in d.get("verses") or []:
                by[v.get("coupletIndex", v.get("vOrder"))].append(v)
            for n, ci in enumerate(sorted(by, key=lambda x: (x is None, x)), 1):
                vs = sorted(by[ci], key=lambda v: v.get("vOrder", 0))
                texts = [v["text"].strip() for v in vs if (v.get("text") or "").strip()]
                if not texts:
                    continue
                cid = len(couplets)
                summ = next((v.get("coupletSummary") for v in vs if v.get("coupletSummary")), "") or ""
                couplets.append({"text": " / ".join(texts), "story": story_of.get(d["id"], ""),
                                 "section": re.sub(r"^بخش\s*[\d۰-۹]+\s*-\s*", "", d.get("title", "")).strip(),
                                 "n": n, "link": f"{SITE}{d.get('fullUrl', '')}#bn{n}", "meaning": summ,
                                 "misras": len(texts)})
                for pos, t in enumerate(texts):
                    k = _key(t)
                    if len(k) >= MIN_MISRA:
                        misras.append((cid, pos, k))
        inv = defaultdict(list)
        for mi, (_, _, k) in enumerate(misras):
            for g in _grams(k):
                inv[g].append(mi)
        cut = max(200, len(misras) // 20)                  # n-gram خیلی رایج (مثل «است») نامزدساز خوبی نیست
        inv = {g: v for g, v in inv.items() if len(v) <= cut}
        _idx = {"misras": misras, "couplets": couplets, "inv": inv}
        return _idx


def available() -> bool:
    return (CACHE / "cat_33.json").is_file() and bool(glob.glob(str(CACHE / "poem_*.json")))


def find(text: str, top: int = 3, query: str = "") -> list[dict]:
    """بیت‌های شاهنامه که در این متن (رونوشت گفتار) خوانده شده‌اند، به ترتیب امتیاز.
    [{text, story, section, n, link, meaning, score, heard}] ؛ heard = همان تکه از رونوشت."""
    if not text or not available():
        return []
    idx = _load()
    if not idx["misras"]:
        return []
    k = _key(text)
    if len(k) < MIN_MISRA:
        return []
    cnt = Counter()
    for g in _grams(k):
        for mi in idx["inv"].get(g, ()):
            cnt[mi] += 1
    best = defaultdict(dict)                               # couplet_id -> {pos: (score, start, end)}
    for mi, c in cnt.most_common(60):
        cid, pos, mk = idx["misras"][mi]
        if c < 0.45 * max(1, len(mk) - N + 1):
            break
        al = fuzz.partial_ratio_alignment(mk, k)
        if al.score >= BOTH:
            s, e = al.dest_start, al.dest_end
            # هم‌ترازی گاهی یکی دو حرف از واژهٔ کناری را هم می‌گیرد: تا آخرین/اولین حرف خود مصراع کوتاه شود
            # (یا یکی دو حرف کم دارد، وقتی رونوشت حرف اضافه دارد): نزدیک‌ترین جای اولین/آخرین حرف خود مصراع
            e = min((x for x in range(max(s + 1, e - 3), min(len(k), e + 3) + 1) if k[x - 1] == mk[-1]),
                    key=lambda x: abs(x - e), default=e)
            s = min((x for x in range(max(0, s - 3), min(e - 1, s + 3) + 1) if k[x] == mk[0]),
                    key=lambda x: abs(x - s), default=s)
            best[cid][pos] = (al.score, s, e)
    out = []
    for cid, ps in best.items():
        cp = idx["couplets"][cid]
        scores = [v[0] for v in ps.values()]
        if len(ps) >= 2 or (cp["misras"] == 1 and scores[0] >= BOTH):
            score = sum(scores) / len(scores) + 5          # هر دو مصراع پیدا شد
        elif max(scores) >= ONE:
            score = max(scores)
        else:
            continue
        a, b = min(v[1] for v in ps.values()), max(v[2] for v in ps.values())
        out.append((score, b - a, a, b, cp))
    # یک مصراع در چند جای شاهنامه تکرار شده («که زاینده را بر تو باید گریست»): هر تکه از رونوشت فقط به یک بیت می‌رسد؛
    # بیتی که هر دو مصراعش شنیده شده بر بیتی که فقط یک مصراعش جور است برتری دارد
    out.sort(key=lambda x: (-x[0], -x[1]))
    res, used = [], []
    for score, _, a, b, cp in out:
        if any(min(b, y) - max(a, x) > 0.5 * min(b - a, y - x) for x, y in used):
            continue
        used.append((a, b))
        res.append({**{x: cp[x] for x in ("text", "story", "section", "n", "link", "meaning")},
                    "score": round(min(score, 100.0), 1), "heard": _heard(text, k, a, b), "_at": a})
    if query and len(res) > top:                           # بیش از top بیت: اول بیت‌هایی که واژه‌های پرسش را دارند
        qw = {w for w in normalize(query).split() if len(w) >= 3}
        res.sort(key=lambda x: -len(qw & set(normalize(x["text"]).split())))   # sort پایدار: بعد از آن همان ترتیب امتیاز
    res = sorted(res[:top], key=lambda x: x.pop("_at"))   # به ترتیبی که در پادکست خوانده شده
    for x in res:
        x.pop("_at", None)
    return res


def _heard(text: str, k: str, a: int, b: int) -> str:
    """تکهٔ رونوشت که با بیت جور شد (برگرداندن جای n-gram بی‌فاصله به متن اصلی)."""
    pos, j = [], 0
    for i, ch in enumerate(text):
        if j < len(k) and _key(ch) == k[j]:
            pos.append(i)
            j += 1
    if not pos or a >= len(pos):
        return ""
    s, e = pos[a], pos[min(b, len(pos)) - 1] + 1
    return text[s:e].strip()


MEANING_MAX = 160                                        # هر معنی حداکثر این‌قدر نویسه (متن ورودی LLM کوتاه بماند)
_by_url: dict | None = None


def _short(m: str, n: int = MEANING_MAX) -> str:
    """معنی نثر گنجور («هوش مصنوعی: ...») بدون برچسب و کوتاه‌شده."""
    m = re.sub(r"^\s*هوش مصنوعی\s*:\s*", "", m or "").strip()
    return m if len(m) <= n else m[:n].rsplit(" ", 1)[0] + "…"


def meanings(verse_url: str, a: int, b: int) -> list[tuple[int, str]]:
    """معنی نثر بیت‌های a تا b همان بخش گنجور (از data/shahnameh، بدون نیاز به ساختن دوبارهٔ بانک).
    verse_url = نشانی بخش، با #bn یا بی آن."""
    global _by_url
    if not verse_url or not available():
        return []
    if _by_url is None:
        m = defaultdict(dict)
        for c in _load()["couplets"]:
            if c["meaning"]:
                m[c["link"].split("#")[0]][c["n"]] = c["meaning"]
        _by_url = dict(m)
    sec = _by_url.get(verse_url.split("#")[0]) or {}
    return [(n, _short(sec[n])) for n in range(a, b + 1) if sec.get(n)]


def meaning_line(verse_url: str, a: int, b: int) -> str:
    """یک خط برای متن ورودی LLM: معنی نثر بیت‌های این تکهٔ شاهنامه (فهم نثر برای مدل کوچک آسان‌تر از شعر است)."""
    ms = meanings(verse_url, a, b)
    return "Prose meaning of these couplets: " + " ".join(f"[{n}] {t}" for n, t in ms) if ms else ""


def context_line(matches: list[dict]) -> str:
    """یک خط برای متن ورودی LLM: «در این بخش این بیت خوانده شده: ...»."""
    if not matches:
        return ""
    parts = [f"«{m['text']}» (Shahnameh, {m['story']} » {m['section']}, couplet {m['n']}"
             + (f"; meaning: {_short(m['meaning'])}" if m["meaning"] and config.SHAHNAMEH_MEANINGS else "") + ")"
             for m in matches]
    return "Shahnameh verse recited in this excerpt: " + " | ".join(parts)


def fetch_all(log=print) -> int:
    """متن همهٔ داستان‌ها را در data/shahnameh دانلود می‌کند (بدون درج در بانک برداری)."""
    import shahnameh
    n = 0
    for s in shahnameh.stories():
        cps = shahnameh.couplets(s)
        n += len(cps)
        log(f"{s['title']}: {len(cps)} بیت")
    global _idx, _by_url
    _idx, _by_url = None, None
    return n


def scan(log=print) -> list[dict]:
    """همهٔ قطعه‌های گفتار/ویس کتابخانه را می‌گردد. خروجی در data/verse_matches.json هم ذخیره می‌شود."""
    import search
    res = []
    for d in search._all_docs()["docs"]:
        p = d["payload"]
        if p.get("kind") not in ("speech", "voice"):
            continue
        for m in find(p.get("text") or ""):
            res.append({"title": p.get("title", ""), "source": p.get("source_url", ""), "start": p.get("start", 0), **m})
            log(f"{m['score']:>5}  {p.get('title', '')[:40]} @{int(p.get('start', 0))}s  =>  {m['story']} بیت {m['n']}: {m['text']}")
    (config.DATA_DIR / "verse_matches.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = sys.argv[1:]
    if "--fetch-all" in args:
        print(f"تمام شد: {fetch_all()} بیت در data/shahnameh")
    elif "--scan" in args:
        r = scan()
        print(f"\n{len(r)} بیت خوانده‌شده در پادکست‌ها پیدا شد => data/verse_matches.json")
    elif args:
        for m in find(" ".join(args), top=5):
            print(json.dumps(m, ensure_ascii=False, indent=1))
    else:
        print(__doc__)
