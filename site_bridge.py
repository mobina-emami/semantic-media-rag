"""پل سایت شاهنامه (GitHub Pages) به همین سرور.

سایت ایستا روی github.io در مرورگر شما اجرا می‌شود و مستقیم به http://localhost:8000 درخواست می‌فرستد.
این ماژول سه کار می‌کند:
  ۱. CORS: فقط مبداهای مجاز (SITE_ORIGINS در .env) پاسخ را می‌خوانند.
  ۲. محافظ: درخواستی که از سایت دیگری (Origin خارجی) یا از تونل عمومی می‌آید فقط به مسیرهای فقط‌خواندنی
     می‌رسد (پرسش، کتابخانه، ...). آپلود، حذف، ایندکس و پاک‌سازی همیشه فقط از خود لپ‌تاپ.
  ۳. مسیرهای /site/... برای چیزهایی که سایت ایستا ندارد: خلاصهٔ منبع با Ollama، صدای درس‌ها،
     تصویر صفحه‌های کتاب و زیرنویس‌ها، همه از فایل‌های روی همین لپ‌تاپ (هیچ‌کدام در گیت‌هاب منتشر نمی‌شود).

تنظیمات .env:
  SITE_ORIGINS=https://USER.github.io          (چند تا با کاما؛ localhost:3000 همیشه مجاز است)
  SITE_PUBLIC=..\\shahnameh_site\\public          پوشهٔ public سایت (book/ و subs/)
  AUDIO_DIR=D:\\dr mahjub                       فایل‌های MP3
  SHARE_MEDIA_PUBLIC=0                          صدا/کتاب/زیرنویس از راه تونل عمومی هم داده شود؟ (پیش‌فرض نه)
  PUBLIC_RATE_PER_MIN=12                        سقف پرسش هر IP در دقیقه از راه تونل
  DIGEST_MODEL=gemma3:4b
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path

import requests
from fastapi import APIRouter, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

import config

HERE = Path(__file__).parent
SITE_PUBLIC = Path(os.getenv("SITE_PUBLIC", str(HERE.parent / "shahnameh_site" / "public")))
SITE_DATA = SITE_PUBLIC.parent / "src" / "data"
AUDIO_DIR = Path(os.getenv("AUDIO_DIR", r"D:\dr mahjub"))
SHARE_MEDIA_PUBLIC = os.getenv("SHARE_MEDIA_PUBLIC", "0") == "1"
RATE = int(os.getenv("PUBLIC_RATE_PER_MIN", "12"))
DIGEST_MODEL = os.getenv("DIGEST_MODEL", "gemma3:4b")

LOCAL_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8000", "http://127.0.0.1:8000"]
ORIGINS = LOCAL_ORIGINS + [o.strip().rstrip("/") for o in os.getenv("SITE_ORIGINS", "").split(",") if o.strip()]

# مسیرهایی که از سایت یا تونل در دسترس‌اند (فقط خواندنی)
READ_ONLY = {"/api/ask_stream", "/api/retrieve", "/api/models", "/api/library", "/api/entities", "/site/digest",
             "/site/ping"}
MEDIA = ("/site/audio/", "/site/book/", "/site/subs/")
LIMITED = {"/api/ask_stream", "/api/retrieve", "/site/digest"}   # سنگین: سقف نرخ از راه تونل

_hits: dict[str, deque] = defaultdict(deque)


def _via_tunnel(req: Request) -> bool:
    h = req.headers
    return bool(h.get("cf-connecting-ip") or h.get("x-forwarded-for") or h.get("ngrok-trace-id"))


def _client_ip(req: Request) -> str:
    h = req.headers
    return (h.get("cf-connecting-ip") or (h.get("x-forwarded-for") or "").split(",")[0].strip()
            or (req.client.host if req.client else "?"))


def install(app) -> None:
    """در api.py بعد از ساختن app صدا زده می‌شود."""

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        origin = (request.headers.get("origin") or "").rstrip("/")
        foreign = bool(origin) and origin not in LOCAL_ORIGINS
        tunnel = _via_tunnel(request)
        if request.method == "OPTIONS":
            return await call_next(request)          # پیش‌پرواز CORS
        if foreign or tunnel:
            media = path.startswith(MEDIA)
            if not (path in READ_ONLY or (media and (not tunnel or SHARE_MEDIA_PUBLIC))):
                return JSONResponse({"detail": "only read-only endpoints are available from outside"}, status_code=403)
            if tunnel and path in LIMITED:
                q, now = _hits[_client_ip(request)], time.time()
                while q and now - q[0] > 60:
                    q.popleft()
                if len(q) >= RATE:
                    return JSONResponse({"detail": "too many requests, try again in a minute"}, status_code=429)
                q.append(now)
        return await call_next(request)

    # CORS بیرونی‌ترین لایه باشد تا پاسخ 403/429 هم سرآیند CORS داشته باشد
    app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST", "OPTIONS"],
                       allow_headers=["*"], allow_private_network=True, max_age=600)
    app.include_router(router)


router = APIRouter(prefix="/site")


@router.get("/ping")
def ping():
    return {"ok": True}


def _tracks() -> dict[str, str]:
    try:
        data = json.loads((SITE_DATA / "tracks.json").read_text(encoding="utf-8"))
    except OSError:
        return {}
    items = data if isinstance(data, list) else data.get("tracks", [])
    return {t["id"]: t["file"] for t in items if isinstance(t, dict) and "id" in t and "file" in t}


@router.get("/audio/{tid}")
def audio(tid: str):
    name = _tracks().get(tid)
    if not name:
        raise HTTPException(404, "unknown track")
    f = (AUDIO_DIR / name).resolve()
    if AUDIO_DIR.resolve() not in f.parents or not f.is_file():
        raise HTTPException(404, "audio file missing")
    return FileResponse(f, media_type="audio/mpeg")     # FileResponse از Range پشتیبانی می‌کند


def _public_file(sub: str, name: str, pattern: str) -> FileResponse:
    if not re.fullmatch(pattern, name):
        raise HTTPException(404)
    f = SITE_PUBLIC / sub / name
    if not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "public, max-age=86400"})


@router.get("/book/{name}")
def book(name: str):
    return _public_file("book", name, r"[\w\-]+\.(jpg|jpeg|png|webp)")


@router.get("/subs/{name}")
def subs(name: str):
    return _public_file("subs", name, r"[\w\-]+\.json")


def _norm(s: str) -> str:
    s = re.sub(r"[ي]", "ی", s)
    s = re.sub(r"[ك]", "ک", s)
    s = re.sub(r"[\u064B-\u065F\u0670]", "", s)
    s = re.sub(r"[«»\"'.,،؛:!?؟()\-–—/\\]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _locate(text: str, key: str) -> str:
    """بخش انتخابی مدل را در خود متن پیدا کن؛ اگر عین متن نبود، خالی (همان منطق /api/digest سایت)."""
    words = text.split()
    nw = [_norm(w) for w in words]
    kw = [w for w in _norm(key).split(" ") if w]
    if len(kw) < 3:
        return ""
    want: dict[str, int] = {}
    for w in kw:
        want[w] = want.get(w, 0) + 1
    L, best = len(kw), (-1, -1, 0)
    for i in range(0, max(1, len(nw) - min(L, len(nw)) + 1)):
        seen, hit = dict(want), 0
        for j in range(i, min(len(nw), i + L)):
            if seen.get(nw[j]):
                hit += 1
                seen[nw[j]] -= 1
        if hit > best[2]:
            best = (i, min(len(nw), i + L), hit)
    return " ".join(words[best[0]:best[1]]) if best[2] / L >= 0.7 else ""


@router.post("/digest")
async def digest(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "bad json")
    question = str(body.get("question") or "")[:500]
    text = str(body.get("text") or "")[:4000]
    if not question or len(text) < 40:
        return {"summary": "", "key": ""}
    prompt = (f"پرسش کاربر: «{question}»\n\nمتن منبع (رونوشت گفتار یا متن کتاب/شاهنامه):\n\"\"\"\n{text}\n\"\"\"\n\n"
              "کار تو:\n۱. مهم‌ترین بخشِ این متن را که به پرسش مربوط است پیدا کن و عیناً، کلمه به کلمه، از خود متن بردار "
              "(۱۵ تا ۴۰ کلمه). چیزی تغییر نده.\n۲. همان بخش را در یک یا دو جملهٔ کوتاه به فارسی روان خلاصه کن. "
              "فقط چیزی بگو که در متن هست؛ از خودت اطلاعات اضافه نکن.\n\n"
              'فقط JSON برگردان: {"key": "...", "summary": "..."}')
    try:
        import anyio
        r = await anyio.to_thread.run_sync(lambda: requests.post(
            f"{config.OLLAMA_URL}/api/generate",
            json={"model": DIGEST_MODEL, "prompt": prompt, "format": "json", "stream": False,
                  "options": {"temperature": 0.1, "num_predict": 300}}, timeout=180))
        if not r.ok:
            return JSONResponse({"error": f"ollama {r.status_code}"}, status_code=502)
        j = json.loads(r.json().get("response") or "{}")
    except Exception:
        return JSONResponse({"error": "ollama unreachable"}, status_code=502)
    return {"summary": str(j.get("summary") or "").strip(), "key": _locate(text, str(j.get("key") or ""))}
