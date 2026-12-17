"""متن شاهنامه (چاپ مسکو، از گنجور) به‌عنوان سند مرجع در بانک برداری؛ بدون OCR و بدون غلط.

هر داستان (سهراب، سیاوش، رستم و اسفندیار...) یک مورد جدا در کتابخانه می‌شود. هر تکه چند بیت پشت‌سرهم است
(SHAHNAMEH_COUPLETS، پیش‌فرض ۸) با نام بخش و شمارهٔ بیت‌ها و لینک همان بیت در گنجور.
شاهنامهٔ کامل حدود ۵۰ هزار بیت است و نتیجه‌های پادکست و کتاب را کنار می‌زند؛ پس پیش‌فرض فقط داستان‌هایی است
که در کتابخانه (رونوشت پادکست‌ها و کتاب) از آن‌ها صحبت شده.

    python shahnameh.py --list                 # فهرست ۶۱ داستان و این‌که در کتابخانه چند بار آمده‌اند
    python shahnameh.py --auto                 # داستان‌هایی که در کتابخانه دست‌کم SHAHNAMEH_MIN_HITS بار آمده‌اند
    python shahnameh.py --auto --dry-run       # فقط نشان بده کدام‌ها انتخاب می‌شوند
    python shahnameh.py sohrab siavosh         # داستان‌های مشخص (نام لاتین یا بخشی از عنوان فارسی: "سیاوش")
    python shahnameh.py --all                  # همهٔ شاهنامه (کند، و نتیجه‌ها را اشباع می‌کند)
    python shahnameh.py sohrab --redo          # حذف و ساخت دوبارهٔ یک داستان

دانلود یک بار انجام می‌شود و در data/shahnameh ذخیره می‌ماند (گنجور سایت ایرانی است و VPN لازم ندارد).
بعد از اجرا سرور را یک بار ببندید و باز کنید."""
import json
import os
import re
import sys
import time

import requests

import config
from textutils import normalize

API = "https://api.ganjoor.net/api/ganjoor"
SITE = "https://ganjoor.net"
ROOT_CAT = 33                                            # فردوسی » شاهنامه
CACHE = config.DATA_DIR / "shahnameh"
UA = {"User-Agent": "Mozilla/5.0 (compatible; UniResearchBot/1.0; academic project)"}
COUPLETS = int(os.getenv("SHAHNAMEH_COUPLETS", "8"))
MIN_HITS = int(os.getenv("SHAHNAMEH_MIN_HITS", "3"))
_STOP = set("پادشاهی داستان سال بود و با به در از او گفتار اندر رفتن رزم جنگ بزرگ شاه صد بیست سی دو سه چهار "
            "پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده نوزده هجده چهل شصت پسر آغاز کتاب".split())


def _get(path: str, params: dict, cache_name: str, tries: int = 4):
    f = CACHE / cache_name
    if f.is_file():
        return json.loads(f.read_text(encoding="utf-8"))
    for i in range(1, tries + 1):
        try:
            r = requests.get(f"{API}/{path}", params=params, headers=UA, timeout=60)
            r.raise_for_status()
            data = r.json()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except Exception as e:
            if i == tries:
                raise RuntimeError(f"گنجور در دسترس نیست ({path}): {e}")
            time.sleep(3 * i)


def stories() -> list[dict]:
    """[{id, title, slug, url}] همهٔ داستان‌های شاهنامه به ترتیب کتاب."""
    d = _get(f"cat/{ROOT_CAT}", {"poems": "false", "mainSections": "false"}, "cat_33.json")
    return [{"id": c["id"], "title": c["title"], "slug": c["urlSlug"], "url": c["fullUrl"]}
            for c in (d.get("cat") or {}).get("children") or []]


def keywords(title: str) -> list[str]:
    """نام‌های داستان (سهراب، بیژن، منیژه، اسفندیار) برای شمردن در کتابخانه."""
    words = [w for w in normalize(title).split() if w not in _STOP and len(w) >= 3]
    return list(dict.fromkeys(words))


def _library_texts() -> list[str]:
    import indexer
    if not indexer.collection_exists():
        return []
    import search
    return [normalize(d["payload"].get("text") or "") for d in search._all_docs()["docs"]
            if not str(d["payload"].get("source_url", "")).startswith(SITE)]


def hits(story: dict, texts: list[str]) -> int:
    """چند تکهٔ کتابخانه دست‌کم یکی از نام‌های این داستان را (به‌صورت واژهٔ کامل) دارند."""
    kws = keywords(story["title"])
    if not kws:
        return 0
    pat = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, kws)) + r")(?!\w)")
    return sum(bool(pat.search(t)) for t in texts)


def pick(args: list[str], all_: list[dict]) -> list[dict]:
    out = []
    for a in args:
        an = normalize(a)
        m = [s for s in all_ if s["slug"].lower() == a.lower()] or [s for s in all_ if an and an in normalize(s["title"])]
        if not m:
            raise SystemExit(f"داستان «{a}» پیدا نشد. python shahnameh.py --list")
        out += [s for s in m if s not in out]
    return out


def couplets(story: dict) -> list[dict]:
    """[{section, url, n, text}] همهٔ بیت‌های یک داستان. n = شمارهٔ بیت در همان بخش (برای لینک #bn)."""
    cat = _get(f"cat/{story['id']}", {"poems": "true", "mainSections": "false"}, f"cat_{story['id']}.json")["cat"]
    out = []
    for p in cat.get("poems") or []:
        d = _get("poem", {"url": f"{story['url']}/{p['urlSlug']}", "catInfo": "false", "rhymes": "false",
                          "recitations": "false", "images": "false", "songs": "false", "comments": "false",
                          "verseDetails": "true", "navigation": "false"}, f"poem_{p['id']}.json")
        by = {}
        for v in d.get("verses") or []:
            by.setdefault(v.get("coupletIndex", v.get("vOrder")), []).append(v)
        for i, ci in enumerate(sorted(by, key=lambda x: (x is None, x)), 1):
            vs = sorted(by[ci], key=lambda v: v.get("vOrder", 0))
            text = " / ".join(v["text"].strip() for v in vs if (v.get("text") or "").strip())
            if text:
                out.append({"section": re.sub(r"^بخش\s*[\d۰-۹]+\s*-\s*", "", p["title"]).strip() or p["title"],
                            "part": p["title"], "url": SITE + d.get("fullUrl", f"{story['url']}/{p['urlSlug']}"),
                            "n": i, "text": text})
    return out


def to_chunks(story: dict, cps: list[dict], size: int = COUPLETS) -> list:
    """هر تکه = حداکثر size بیت پشت‌سرهم از یک بخش، با یک بیت هم‌پوشانی (جملهٔ دوبیتی نصفه نماند)."""
    from indexer import Chunk
    title = f"شاهنامه » {story['title']}"
    src = SITE + story["url"]
    chunks, i = [], 0
    while i < len(cps):
        part = [cps[i]]
        j = i + 1
        while j < len(cps) and len(part) < size and cps[j]["url"] == cps[i]["url"]:
            part.append(cps[j])
            j += 1
        a, b = part[0]["n"], part[-1]["n"]
        head = f"{title} » {part[0]['section']} (بیت {a}" + (f" تا {b})" if b != a else ")")
        text = head + "\n" + "\n".join(c["text"] for c in part)
        extra = {"doc": True, "poem": True, "section": part[0]["part"], "verses": [a, b], "seq": len(chunks),
                 "verse_url": f"{part[0]['url']}#bn{a}"}
        chunks.append(Chunk(text, "text", src, title, 0.0, 0.0, "fa", "", "poem", part[0]["url"], extra))
        i = j if j >= len(cps) or cps[j]["url"] != cps[i]["url"] or j - i < 2 else j - 1
    return chunks


def index_story(story: dict, redo: bool = False, log=print) -> int:
    import pipeline
    src = SITE + story["url"]
    if src in pipeline._db():
        if not redo:
            log(f"✓ {story['title']}: قبلاً اضافه شده (برای ساخت دوباره --redo)")
            return 0
        pipeline.delete_media(src)
    t = time.time()
    cps = couplets(story)
    chunks = to_chunks(story, cps)
    log(f"📜 {story['title']}: {len(cps)} بیت => {len(chunks)} تکه")
    n = pipeline._index_doc_chunks(src, f"شاهنامه » {story['title']}", chunks, log,
                                   {"summary": f"متن شاهنامهٔ فردوسی (چاپ مسکو، گنجور): {story['title']}، {len(cps)} بیت"})
    log(f"   ({time.time() - t:.0f} ثانیه)")
    return n


def main(argv: list[str]):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    flags = {a for a in argv if a.startswith("--")}
    names = [a for a in argv if not a.startswith("--")]
    all_ = stories()
    if "--list" in flags or not (names or flags & {"--auto", "--all"}):
        texts = _library_texts()
        for s in all_:
            print(f"{s['slug']:<12} {hits(s, texts):>5}  {s['title']}")
        print("\nستون عدد = چند تکهٔ کتابخانه نام‌های این داستان را دارند. مثال: python shahnameh.py sohrab siavosh  یا  --auto")
        return
    if "--all" in flags:
        chosen = all_
    elif "--auto" in flags:
        texts = _library_texts()
        scored = [(hits(s, texts), s) for s in all_]
        chosen = [s for h, s in scored if h >= MIN_HITS]
        print("انتخاب خودکار (دست‌کم %d تکه در کتابخانه):" % MIN_HITS)
        for h, s in scored:
            if h >= MIN_HITS:
                print(f"  {h:>5}  {s['title']}")
        if not chosen:
            print("  هیچ داستانی؛ نام داستان‌ها را خودتان بدهید (python shahnameh.py --list).")
    else:
        chosen = pick(names, all_)
    chosen += [s for s in pick(names, all_) if s not in chosen] if names and flags & {"--auto"} else []
    if "--dry-run" in flags:
        return
    total = sum(index_story(s, "--redo" in flags) for s in chosen)
    import search
    search._bm25["n"] = -1
    print(f"\nتمام شد: {len(chosen)} داستان، {total} تکهٔ تازه. سرور را یک بار ببندید و باز کنید.")


if __name__ == "__main__":
    main(sys.argv[1:])
