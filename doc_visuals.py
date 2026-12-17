"""ویژگی اختیاری: پاسخ به پرسش از روی عکس و جدولِ صفحه‌های وب، فایل‌های عکس و PDF (فقط هوش مصنوعی محلی).

  - جدول HTML صفحه‌های خزیده‌شده ← مستقیم به جدول Markdown (بدون LLM، اعداد دقیق می‌مانند)
  - عکس‌های محتوایی صفحه (نه لوگو/آیکون) ← مدل تصویری Ollama: توضیح + OCR + جدول + نکات کلیدی
  - فایل عکس (jpg/png/webp/bmp) ← مدل تصویری
  - فایل PDF ← متن هر صفحه، جدول‌های هر صفحه (PyMuPDF) و عکس‌های داخل صفحه (مدل تصویری)؛
    صفحهٔ اسکن‌شده (بدون متن) کامل به مدل تصویری داده می‌شود.
هر خروجی یک Chunk با لینک منبع (صفحهٔ وب، نشانی عکس یا شمارهٔ صفحهٔ PDF) است و مثل گفتار ویدیو در Qdrant می‌نشیند.
وقتی LLM_PROVIDER=none است، به‌جای مدل تصویری OCR محلی (EasyOCR) به کار می‌رود."""
import hashlib
import re
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config
import llm
import visual_analyzer
from indexer import Chunk

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DOC_EXT = (".pdf",)
UA = {"User-Agent": "Mozilla/5.0 (compatible; UniResearchBot/1.0; academic project)"}
_SKIP_IMG = re.compile(r"(logo|icon|favicon|avatar|sprite|badge|emoji|spinner|loader|pixel|tracking|placeholder|"
                       r"social|share|button|arrow|banner|advert|/ads?/)", re.I)


def key_of(source: str) -> str:
    return hashlib.sha1(source.encode()).hexdigest()[:12]


def _suffix(src: str) -> str:
    return Path(unquote(urlparse(src).path if src.startswith("http") else src)).suffix.lower()


def is_document(src: str) -> bool:
    """فایل یا نشانی عکس/PDF است (نه صدا/ویدیو)؟"""
    return _suffix(src) in IMAGE_EXT + DOC_EXT


# ---------- جدول ----------
def _cell(t) -> str:
    return re.sub(r"\s+", " ", t.get_text(" ", strip=True)).replace("|", "\\|")


def rows_to_markdown(rows: list[list[str]]) -> str:
    w = max(len(r) for r in rows)
    rows = [list(r) + [""] * (w - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def html_tables(html: str) -> list[dict]:
    """جدول‌های واقعی صفحه (جدول‌های چیدمان و تک‌سطری/تک‌ستونی کنار گذاشته می‌شوند)."""
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for t in soup.find_all("table"):
        if t.find("table"):                          # جدول بیرونیِ چیدمان صفحه
            continue
        rows = []
        for tr in t.find_all("tr"):
            cells = [_cell(c) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(cells)
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        cap = t.find("caption")
        title = cap.get_text(" ", strip=True) if cap else ""
        if not title:
            h = t.find_previous(["h1", "h2", "h3", "h4"])
            title = h.get_text(" ", strip=True) if h else ""
        out.append({"kind": "table", "title": title[:120] or "جدول", "description": "", "ocr_text": "",
                    "table_markdown": rows_to_markdown(rows), "key_facts": []})
        if len(out) >= config.MAX_PAGE_TABLES:
            break
    return out


# ---------- عکس ----------
def _int(v) -> int:
    m = re.match(r"\s*(\d+)", str(v or ""))
    return int(m.group(1)) if m else 0


def page_images(html: str, base: str) -> list[dict]:
    """عکس‌های محتوایی صفحه: {url, alt}. لوگو، آیکون، svg/gif و عکس‌های خیلی کوچک کنار گذاشته می‌شوند."""
    soup = BeautifulSoup(html, "html.parser")
    out, seen = [], set()
    for img in soup.find_all("img"):
        src = img.get("data-src") or img.get("data-lazy-src") or img.get("src") or ""
        if img.get("srcset") and not src:
            src = img["srcset"].split(",")[-1].split()[0]
        if not src or src.startswith("data:"):
            continue
        url = urljoin(base, src.strip())
        if not url.startswith("http") or url in seen or _suffix(url) in (".svg", ".gif", ".ico"):
            continue
        attrs = " ".join([url, " ".join(img.get("class") or []), img.get("id") or "", img.get("alt") or ""])
        if _SKIP_IMG.search(attrs):
            continue
        w, h = _int(img.get("width")), _int(img.get("height"))
        if (w and w < config.MIN_IMAGE_PX) or (h and h < config.MIN_IMAGE_PX):
            continue
        alt = img.get("alt") or img.get("title") or ""
        fig = img.find_parent("figure")
        if fig and fig.find("figcaption"):
            alt = (alt + " — " + fig.find("figcaption").get_text(" ", strip=True)).strip(" —")
        seen.add(url)
        out.append({"url": url, "alt": alt[:200]})
        if len(out) >= config.MAX_PAGE_IMAGES:
            break
    return out


def fetch_bytes(url: str, max_mb: int = 30) -> bytes | None:
    try:
        r = requests.get(url, headers=UA, timeout=30, stream=True)
        r.raise_for_status()
        data = b""
        for part in r.iter_content(1 << 16):
            data += part
            if len(data) > max_mb * 1e6:
                return None
        return data
    except Exception as e:
        print(f"[doc_visuals] دانلود ناموفق {url}: {e}")
        return None


def save_image(data: bytes, out: Path, max_px: int = 1280) -> Path | None:
    """عکس را باز می‌کند؛ اگر خیلی کوچک بود None، وگرنه حداکثر max_px پیکسل و JPEG ذخیره می‌شود."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if min(h, w) < config.MIN_IMAGE_PX:
        return None
    if max(h, w) > max_px:
        s = max_px / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


IMAGE_PROMPT = visual_analyzer.PROMPT.replace(
    "Analyze this video frame.", "Analyze this image (taken from a web page or a document).").replace(
    "Plain talking-head shots, backgrounds, logos", "Decorative photos, backgrounds, logos")


def analyze_image(path: Path, context: str = "") -> dict | None:
    """مدل تصویری محلی (یا OCR در حالت بدون LLM). context = متن alt/زیرنویس عکس، فقط به‌عنوان راهنما."""
    if config.LLM_PROVIDER == "none":
        r = visual_analyzer.ocr_frame(path)
        if r:
            r["kind"] = "image"
        return r
    prompt = IMAGE_PROMPT + (f"\n\nCaption / alt text of this image on its page (hint only): {context}" if context else "")
    try:
        out = llm.parse_json(llm.chat(prompt, images=[path.read_bytes()], max_tokens=2000))
    except Exception as e:
        print(f"[doc_visuals] {path.name}: {e}")
        return None
    if not out.get("has_content"):
        if not out.get("scene_description"):
            return None
        out["kind"] = "image"
    return out


def to_chunk(v: dict, source: str, title: str, page_url: str = "", page: int = 0, image_url: str = "",
             alt: str = "") -> Chunk:
    """خروجی تحلیل (یا جدول/متن) ← Chunk. شمارهٔ صفحهٔ PDF و نشانی عکس در extra می‌ماند تا لینک دقیق ساخته شود."""
    if v.get("kind") == "text":
        text, kind, vk = v["text"], "text", "text"
    else:
        from indexer import visual_to_chunk
        c = visual_to_chunk({**v, "time": 0}, source, title, "")
        text, kind, vk = c.text, "visual", v.get("kind", "image")
        if alt:
            text += "\nزیرنویس عکس / Caption: " + alt
    extra = {k: x for k, x in (("page", page), ("image_url", image_url), ("doc", True)) if x}
    return Chunk(text, kind, source, title, 0.0, 0.0, "", v.get("frame_path", ""), vk, page_url, extra)


def _text_pieces(text: str, size: int = 700) -> list[str]:
    paras, out, buf = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()], [], ""
    for p in paras:
        if buf and len(buf) + len(p) > size:
            out.append(buf)
            buf = ""
        buf = (buf + "\n" + p).strip()
        while len(buf) > size * 1.5:
            out.append(buf[:size])
            buf = buf[size:]
    if buf:
        out.append(buf)
    return out


# ---------- ورودی‌ها ----------
def process_page(page_url: str, html: str, with_images: bool = True, log=print) -> list[Chunk]:
    """جدول‌ها و عکس‌های محتوایی یک صفحهٔ خزیده‌شده. source_url = نشانی صفحه."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else page_url
    chunks = [to_chunk(t, page_url, title, page_url) for t in html_tables(html)]
    if chunks:
        log(f"📊 {len(chunks)} جدول در {page_url}")
    if not with_images:
        return chunks
    out_dir = config.FRAMES_DIR / key_of(page_url)
    imgs = page_images(html, page_url)
    for i, im in enumerate(imgs, 1):
        data = fetch_bytes(im["url"], 15)
        p = save_image(data, out_dir / f"img_{i:03d}.jpg") if data else None
        if not p:
            continue
        r = analyze_image(p, im["alt"])
        log(f"🖼 عکس {i}/{len(imgs)} — " + (f"{r.get('kind', '')}: {(r.get('title') or r.get('scene_description') or '')[:80]}"
                                         if r else "بدون محتوای مفید"))
        if r:
            chunks.append(to_chunk({**r, "frame_path": str(p)}, page_url, title, page_url, image_url=im["url"], alt=im["alt"]))
    return chunks


def pdf_links(html: str, base: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.find_all("a", href=True):
        u = urljoin(base, a["href"]).split("#")[0]
        if u.startswith("http") and _suffix(u) in DOC_EXT and u not in out:
            out.append(u)
    return out[:config.MAX_PAGE_DOCS]


def local_copy(source: str) -> tuple[Path, bool]:
    """(مسیر فایل، آیا موقت است). نشانی اینترنتی دانلود می‌شود."""
    if not source.startswith("http"):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(source)
        return p, False
    data = fetch_bytes(source)
    if not data:
        raise RuntimeError(f"دانلود نشد: {source}")
    p = config.MEDIA_DIR / f"{key_of(source)}{_suffix(source)}"
    p.write_bytes(data)
    return p, True


def process_file(source: str, title: str = "", page_url: str = "", with_images: bool = True, log=print,
                 handwriting: bool = False) -> list[Chunk]:
    """فایل عکس یا PDF (مسیر محلی یا نشانی اینترنتی). handwriting=True: دست‌نوشته/اسکن => متن با Bina (یا مدل تصویری)."""
    path, temp = local_copy(source)
    title = title or re.sub(r"^[0-9a-f]{8}_", "", Path(unquote(path.name if not source.startswith("http") else
                                                                 urlparse(source).path)).stem)
    out_dir = config.FRAMES_DIR / key_of(source)
    try:
        return _numbered(_process(path, source, title, page_url, out_dir, with_images, log, handwriting))
    finally:
        if temp:
            path.unlink(missing_ok=True)


def _numbered(chunks: list[Chunk]) -> list[Chunk]:
    """شمارهٔ ترتیب هر تکه (extra.seq): بانک برداری قطعه‌ها را بی‌ترتیب برمی‌گرداند، و چند تکهٔ یک صفحه
    (شمارهٔ صفحهٔ یکسان) در خروجی Word و «بیشتر» باید به همان ترتیب متن بیایند."""
    for i, c in enumerate(chunks):
        c.extra["seq"] = i
    return chunks


def _process(path, source, title, page_url, out_dir, with_images, log, handwriting) -> list[Chunk]:
    if handwriting:
        return _handwriting(path, source, title, page_url, out_dir, log)
    if path.suffix.lower() in IMAGE_EXT:
        p = save_image(path.read_bytes(), out_dir / "img_001.jpg")
        if not p:
            raise RuntimeError("عکس باز نشد یا خیلی کوچک است")
        r = analyze_image(p)
        log("🖼 " + (f"{r.get('kind', '')}: {(r.get('title') or r.get('scene_description') or '')[:80]}" if r
                    else "مدل تصویری محتوای مفیدی پیدا نکرد"))
        return [to_chunk({**r, "frame_path": str(p)}, source, title, page_url)] if r else []
    return _pdf(path, source, title, page_url, out_dir, with_images, log)


def _line_pieces(text: str, size: int = 700) -> list[str]:
    """متن OCR (یک سطر در هر خط، معمولاً بدون خط خالی بین بندها) => تکه‌های ~۷۰۰ نویسه‌ای به همان ترتیب خواندن،
    که وسط واژه بریده نمی‌شوند. سطرهای یک بند با فاصله به هم می‌چسبند؛ خط خالی = بند جدید."""
    out, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        lines = [re.sub(r"\s+", " ", x).strip() for x in para.splitlines()]
        para = " ".join(x for x in lines if x)
        if not para:
            continue
        if buf and len(buf) + len(para) > size:
            out.append(buf)
            buf = ""
        buf = (buf + "\n" + para).strip()
        while len(buf) > size * 1.5:                       # بند خیلی بلند: سر نزدیک‌ترین فاصله بریده شود، نه وسط واژه
            cut = buf.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            out.append(buf[:cut].strip())
            buf = buf[cut:].strip()
    if buf:
        out.append(buf)
    return out


def _handwriting(path: Path, source: str, title: str, page_url: str, out_dir: Path, log) -> list[Chunk]:
    """هر صفحه (عکس، یا صفحه‌های PDF با HANDWRITING_DPI) => متن دست‌نوشته => قطعه‌های متنی با شمارهٔ صفحه و عکس همان صفحه."""
    import handwriting
    pages = []                                               # (شمارهٔ صفحه یا ۰ برای تک‌عکس، مسیر عکس)
    if path.suffix.lower() in IMAGE_EXT:
        p = save_image(path.read_bytes(), out_dir / "hw_001.jpg", max_px=2400)
        if not p:
            raise RuntimeError("عکس باز نشد یا خیلی کوچک است")
        pages.append((0, p))
    else:
        import pymupdf
        doc = pymupdf.open(path)
        total = min(len(doc), config.HANDWRITING_MAX_PAGES)
        if len(doc) > total:
            log(f"⚠️ فقط {total} صفحه از {len(doc)} (HANDWRITING_MAX_PAGES)")
        for pno in range(total):
            p = save_image(doc[pno].get_pixmap(dpi=config.HANDWRITING_DPI).tobytes("png"), out_dir / f"hw_{pno + 1:03d}.jpg",
                           max_px=2400)
            if p:
                pages.append((pno + 1, p))
        doc.close()
    if not pages:
        return []
    texts, eng = handwriting.read_pages([p for _, p in pages], log)
    chunks = []
    for (no, p), text in zip(pages, texts):
        pieces = _line_pieces(text) if text.strip() else []
        log(f"✍️ {'صفحهٔ ' + str(no) if no else 'عکس'}: {len(text)} نویسه ({eng})")
        for piece in pieces:
            extra = {"doc": True, "handwriting": eng, **({"page": no} if no else {})}
            chunks.append(Chunk(piece, "text", source, title, 0.0, 0.0, "fa", str(p), "handwriting", page_url, extra))
    if not chunks:
        log("✍️ متنی از دست‌نوشته خوانده نشد")
    return chunks


def _pdf(path: Path, source: str, title: str, page_url: str, out_dir: Path, with_images: bool, log) -> list[Chunk]:
    import pymupdf
    doc = pymupdf.open(path)
    title = (doc.metadata or {}).get("title") or title
    chunks, n_img = [], 0
    n = min(len(doc), config.MAX_PDF_PAGES)
    for pno in range(n):
        page, no = doc[pno], pno + 1
        text = page.get_text().strip()
        for piece in _text_pieces(text):
            chunks.append(to_chunk({"kind": "text", "text": piece}, source, title, page_url, page=no))
        try:
            tabs = page.find_tables().tables
        except Exception:
            tabs = []
        for t in tabs:
            rows = [[re.sub(r"\s+", " ", str(c or "")).replace("|", "\\|") for c in r] for r in t.extract()]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                chunks.append(to_chunk({"kind": "table", "title": f"جدول صفحهٔ {no}",
                                        "table_markdown": rows_to_markdown(rows)}, source, title, page_url, page=no))
        if not with_images or n_img >= config.MAX_PDF_IMAGES:
            log(f"📄 صفحهٔ {no}/{n}: {len(tabs)} جدول")
            continue
        imgs = []
        if len(text) < 50:                                # صفحهٔ اسکن‌شده: کل صفحه به‌عنوان تصویر
            imgs.append(page.get_pixmap(dpi=120).tobytes("png"))
        else:
            for info in page.get_images(full=True):
                try:
                    imgs.append(doc.extract_image(info[0])["image"])
                except Exception:
                    pass
        for j, data in enumerate(imgs, 1):
            if n_img >= config.MAX_PDF_IMAGES:
                break
            p = save_image(data, out_dir / f"p{no:03d}_{j:02d}.jpg")
            if not p:
                continue
            n_img += 1
            r = analyze_image(p)
            if r:
                chunks.append(to_chunk({**r, "frame_path": str(p)}, source, title, page_url, page=no))
        log(f"📄 صفحهٔ {no}/{n}: {len(tabs)} جدول، {len(imgs)} عکس")
    doc.close()
    return chunks
