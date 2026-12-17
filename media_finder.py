"""مرحله ۲: شناسایی لینک فایل صوتی/ویدیویی با کمک LLM.
ابتدا کاندیدها را با قواعد ساده از HTML بیرون می‌کشیم (کوچک‌کردن ورودی LLM)،
سپس LLM تعیین می‌کند کدام‌ها محتوای اصلی‌اند (نه تبلیغ/آیکون/تریلر) و عنوان/زبان را برمی‌گرداند.
خروجی LLM فقط از میان کاندیدهای واقعی پذیرفته می‌شود (ضد توهم)."""
import re
from dataclasses import dataclass
from urllib.parse import urljoin

from bs4 import BeautifulSoup

import config
import llm

MEDIA_EXT = (".mp4", ".webm", ".mkv", ".mov", ".m3u8", ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac", ".oga", ".opus")
PLATFORMS = ("youtube.com/watch", "youtube.com/embed", "youtu.be/", "vimeo.com/", "aparat.com/",
             "dailymotion.com/", "soundcloud.com/")
_URL_RE = re.compile(r"""https?://[^\s"'<>\\]+""")


# ---------- ریجکس روی خود HTML (حتی لینک‌های داخل JSON/اسکریپت، data-*، و لینک‌های نسبی) ----------
_EXT = r"(?:mp4|webm|mkv|mov|m3u8|mp3|wav|m4a|ogg|oga|opus|aac|flac)"
RX_FILE = re.compile(r"(?:https?:)?//[^\s\"'<>()\\]+?\." + _EXT + r"(?:\?[^\s\"'<>\\]*)?(?=[\s\"'<>\\)]|$)", re.I)
RX_ATTR = re.compile(r"(?:src|href|file|url|source|content|data-[\w-]+)\s*[=:]\s*[\"']([^\"'<>\s]+?\." + _EXT +
                     r"(?:\?[^\"'<>\s]*)?)[\"']", re.I)
RX_APARAT = re.compile(r"aparat\.com/(?:v/|video/video/embed/videohash/|embed/)([A-Za-z0-9]{3,16})", re.I)
RX_YT = re.compile(r"(?:youtube(?:-nocookie)?\.com/(?:watch\?v=|embed/|shorts/|live/)|youtu\.be/)([\w-]{11})", re.I)
RX_VIMEO = re.compile(r"(?:player\.)?vimeo\.com/(?:video/)?(\d{6,12})", re.I)
_AD = re.compile(r"(?:^|[/_.-])(?:ads?|advert\w*|banner|preroll|vast|promo-?ad)(?:[/_.-]|$)", re.I)


def _unescape(html: str) -> str:
    """لینک‌های داخل JSON و اسکریپت معمولاً escape شده‌اند: https:\\/\\/... یا \\u002F یا &amp;"""
    for a, b in (("\\/", "/"), ("\\u002F", "/"), ("\\u002f", "/"), ("&#x2F;", "/"), ("&#47;", "/"), ("&amp;", "&"),
                 ("\\u0026", "&")):
        html = html.replace(a, b)
    return html


def regex_links(html: str, base: str) -> list[tuple[str, str]]:
    """همهٔ لینک‌های ویدیو/صوت صفحه فقط با عبارت منظم (regex). خروجی: [(url, نوع الگو)] بدون تکرار."""
    h, out = _unescape(html), {}

    def add(u, how):
        u = u.strip().rstrip(".,;")
        if u.startswith("//"):
            u = "https:" + u
        u = urljoin(base, u)
        u = canonical(u)
        if u.startswith("http") and not _AD.search(u.split("?")[0]) and u not in out:
            out[u] = how
    for m in RX_FILE.finditer(h):
        add(m.group(0), "regex:file")
    for m in RX_ATTR.finditer(h):
        add(m.group(1), "regex:attr")
    for m in RX_APARAT.finditer(h):
        add(f"https://www.aparat.com/v/{m.group(1)}", "regex:aparat")
    for m in RX_YT.finditer(h):
        add(f"https://www.youtube.com/watch?v={m.group(1)}", "regex:youtube")
    for m in RX_VIMEO.finditer(h):
        add(f"https://vimeo.com/{m.group(1)}", "regex:vimeo")
    return list(out.items())


def canonical(u: str) -> str:
    """شکل یکسان لینک‌های پلتفرم (embed آپارات/یوتیوب => لینک صفحهٔ ویدیو) تا تکراری حساب نشوند."""
    for rx, fmt in ((RX_APARAT, "https://www.aparat.com/v/{}"), (RX_YT, "https://www.youtube.com/watch?v={}"),
                    (RX_VIMEO, "https://vimeo.com/{}")):
        m = rx.search(u)
        if m:
            return fmt.format(m.group(1))
    return u


_Q = re.compile(r"[-_.](?:(\d{3,4})p?|hd|sd|low|high)(?=\.\w+$)", re.I)


def best_quality(urls: list[str], prefer: int = 720) -> list[str]:
    """یک فایل در چند کیفیت (video-360p.mp4، video-720p.mp4): فقط یکی، نزدیک‌ترین به prefer از پایین (CPU)."""
    groups: dict[str, list[tuple[int, str]]] = {}
    for u in urls:
        path = u.split("?")[0]
        m = _Q.search(path)
        key = _Q.sub("", path) if m else path
        q = int(m.group(1)) if m and m.group(1) else 0
        groups.setdefault(key, []).append((q, u))
    out = []
    for g in groups.values():
        low = [x for x in g if x[0] <= prefer]
        out.append(max(low)[1] if low else min(g)[1])
    return [u for u in urls if u in out]


@dataclass
class MediaItem:
    url: str
    type: str          # video | audio
    title: str = ""
    language: str = ""
    page_url: str = ""


# صفحهٔ «یک ویدیو» در پلتفرم‌ها (نه هر نشانی آن دامنه: css/فونت/صفحهٔ اصلی آپارات ویدیو نیستند)
RX_PLATFORM = re.compile(r"(?:aparat\.com/(?:v/|video/video/embed/videohash/|embed/)[A-Za-z0-9]{3,16}"
                         r"|youtube(?:-nocookie)?\.com/(?:watch\?(?:.*&)?v=|embed/|shorts/|live/)[\w-]{3,}|youtu\.be/[\w-]{3,}"
                         r"|vimeo\.com/(?:video/)?\d{5,}|dailymotion\.com/(?:video|embed/video)/\w+|dai\.ly/\w+"
                         r"|soundcloud\.com/[\w-]+/(?!sets/)[\w-]+)", re.I)
STATIC_EXT = (".css", ".js", ".mjs", ".map", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".svg", ".png", ".jpg", ".jpeg",
              ".gif", ".webp", ".ico", ".json", ".xml", ".txt", ".html", ".htm", ".php")


def _is_media(u: str) -> bool:
    low = u.lower().split("?")[0].split("#")[0]
    if low.endswith(STATIC_EXT) or "/_next/static/" in low or "/static/css/" in low:
        return False
    return low.endswith(MEDIA_EXT) or bool(RX_PLATFORM.search(u))


def collect_candidates(html: str, base: str) -> tuple[str, list[dict]]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    cands: dict[str, dict] = {}

    def add(url, tag, ctx=""):
        if not url:
            return
        url = canonical(urljoin(base, _unescape(url.strip())))
        if url.startswith("http") and _is_media(url) and not _AD.search(url.split("?")[0]) and url not in cands:
            cands[url] = {"url": url, "tag": tag, "context": ctx[:150]}

    for t in soup.find_all(["video", "audio", "source", "iframe", "embed"]):
        add(t.get("src") or t.get("data-src"), t.name, t.get("title", "") or t.get("aria-label", ""))
    for a in soup.find_all("a", href=True):
        add(a["href"], "a", a.get_text(" ", strip=True))
    for m in soup.find_all("meta", attrs={"property": re.compile(r"og:(video|audio)")}):
        add(m.get("content"), "meta:" + m["property"])
    for s in soup.find_all("script"):
        for u in _URL_RE.findall(s.string or ""):
            add(u.rstrip("\\,;)"), "script")
    for u, how in regex_links(html, base):                 # ریجکس روی کل HTML: لینک‌هایی که در تگ‌ها نبودند
        add(u, how)
    keep = set(best_quality(list(cands)))
    return title, [c for c in cands.values() if c["url"] in keep][:100]


PROMPT = """You are given candidate media links extracted from a web page (title: "{title}").
Select ONLY the links that are real, standalone audio/video CONTENT of the page
(lectures, talks, podcasts, interviews, tutorials). Exclude ads, UI sounds, icons, tiny previews, duplicates.
For each selected link return: url (copied EXACTLY from the candidates), type ("video" or "audio"),
a short title (in the page's language), and language ("fa", "en", ...).
Return ONLY JSON: {{"media": [{{"url": "...", "type": "video", "title": "...", "language": "fa"}}]}}

Candidates:
{cands}"""


def find_media(page_url: str, html: str) -> list[MediaItem]:
    title, cands = collect_candidates(html, page_url)
    if not cands:
        return []
    valid = {c["url"] for c in cands}
    try:
        if config.LINK_FINDER == "regex" or config.LLM_PROVIDER == "none":
            raise RuntimeError("LINK_FINDER=regex")
        out = llm.parse_json(llm.chat(PROMPT.format(title=title, cands=cands), max_tokens=1500, model=config.LINK_MODEL))
        items = [MediaItem(m["url"], m.get("type", "video"), m.get("title", ""), m.get("language", ""), page_url)
                 for m in out.get("media", []) if m.get("url") in valid]
    except Exception as e:
        if str(e) != "LINK_FINDER=regex":
            print(f"[media_finder] LLM ناموفق ({e}); همهٔ کاندیدها پذیرفته شد.")
        many = len(cands) > 1
        items = [MediaItem(c["url"], "audio" if c["url"].lower().split("?")[0].endswith(MEDIA_EXT[5:]) else "video",
                           (c.get("context") or title or "") + (f" ({i})" if many and not c.get("context") else ""), "", page_url)
                 for i, c in enumerate(cands, 1)]
    return items
