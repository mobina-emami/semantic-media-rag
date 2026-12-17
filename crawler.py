"""مرحله ۱: خزش سایت‌ها (BFS مؤدبانه با رعایت robots.txt). برای سایت‌های پویا: use_browser=True"""
import time
from collections import deque
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "Mozilla/5.0 (compatible; UniResearchBot/1.0; academic project)"}
_robots: dict[str, RobotFileParser] = {}


@dataclass
class Page:
    url: str
    html: str


def _allowed(url: str) -> bool:
    root = "{0.scheme}://{0.netloc}".format(urlparse(url))
    if root not in _robots:
        rp = RobotFileParser(root + "/robots.txt")
        try:
            rp.read()
        except Exception:
            pass
        _robots[root] = rp
    try:
        return _robots[root].can_fetch(UA["User-Agent"], url)
    except Exception:
        return True


def fetch(url: str, use_browser: bool = False) -> str | None:
    try:
        if use_browser:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                b = p.chromium.launch()
                pg = b.new_page()
                pg.goto(url, wait_until="networkidle", timeout=45000)
                html = pg.content()
                b.close()
                return html
        r = requests.get(url, headers=UA, timeout=20)
        r.raise_for_status()
        if "html" not in r.headers.get("Content-Type", ""):
            return None
        r.encoding = r.apparent_encoding or r.encoding
        return r.text
    except Exception as e:
        print(f"[crawler] خطا در {url}: {e}")
        return None


def crawl(seeds: list[str], max_pages: int = 30, same_domain: bool = True,
          delay: float = 1.0, use_browser: bool = False):
    """ژنراتور صفحات خزیده‌شده."""
    queue, seen = deque(seeds), set(seeds)
    domains = {urlparse(s).netloc for s in seeds}
    n = 0
    while queue and n < max_pages:
        url = queue.popleft()
        if not _allowed(url):
            continue
        html = fetch(url, use_browser)
        if not html:
            continue
        n += 1
        yield Page(url, html)
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            link = urldefrag(urljoin(url, a["href"]))[0]
            if not link.startswith("http") or link in seen:
                continue
            if same_domain and urlparse(link).netloc not in domains:
                continue
            seen.add(link)
            queue.append(link)
        time.sleep(delay)
