"""مرحله ۳: دانلود (yt-dlp) و تبدیل گفتار به متن (faster-whisper) با زمان‌بندی هر قطعه.
پیش‌فرض: مدل فارسی «ترانه» (Taraneh-WMedium، تبدیل‌شده به CTranslate2)؛ مدل‌های Whisper معمولی هم کار می‌کنند."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from urllib.parse import unquote, urlparse

import numpy as np

import yt_dlp

import config
import llm

_model = None


def _ffmpeg_dir() -> str | None:
    """yt-dlp برای جداکردن صدا/ادغام به ffmpeg نیاز دارد؛ اگر در PATH نیست، نسخهٔ همراه imageio-ffmpeg."""
    if shutil.which("ffmpeg"):
        return None
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def is_direct_host(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return any(host == h.lstrip(".") or host.endswith("." + h.lstrip(".")) or (h.startswith(".") and host.endswith(h))
               for h in config.DIRECT_HOSTS)


def proxy_for(url: str) -> str | None:
    """"" = حتماً مستقیم (حتی اگر VPN پروکسی سیستم را تنظیم کرده باشد)؛ None = رفتار پیش‌فرض."""
    if is_direct_host(url):
        return ""
    return config.YTDLP_PROXY or None


def ytdlp_opts(out_dir: Path, need_video: bool, url: str = "") -> dict:
    opts = {
        # بدون تحلیل تصویر فقط صدا دانلود می‌شود (چند برابر سریع‌تر)؛ برای تحلیل فریم ۴۸۰p کافی است
        "format": ("best[height<=480][acodec!=none]/bestvideo[height<=480]+bestaudio/best" if need_video
                   else "bestaudio/best[height<=360]/best"),
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "no_color": True,
        "retries": 5,
        "socket_timeout": 30,
        "http_headers": {"User-Agent": _UA},
    }
    if _ffmpeg_dir():
        opts["ffmpeg_location"] = _ffmpeg_dir()
    px = proxy_for(url)
    if px is not None:
        opts["proxy"] = px
    if config.YTDLP_COOKIES_FILE:
        opts["cookiefile"] = config.YTDLP_COOKIES_FILE
    elif config.YTDLP_COOKIES_BROWSER:
        opts["cookiesfrombrowser"] = (config.YTDLP_COOKIES_BROWSER,)
    return opts


def explain_download_error(url: str, e: Exception) -> str:
    """تبدیل خطای خام yt-dlp به راهنمای فارسی."""
    m, low, host = str(e), str(e).lower(), urlparse(url).netloc.lower()
    m = re.sub(r"\x1b\[[0-9;]*m", "", m)
    if any(k in low for k in ("timed out", "unable to connect", "connection", "getaddrinfo", "network is unreachable",
                              "remote end closed", "ssl")):
        hint = ("اتصال به سایت برقرار نشد. یوتیوب و اینستاگرام از ایران فیلترند و VPN مرورگر معمولاً روی پایتون اثر ندارد؛ "
                "در .env مقدار YTDLP_PROXY را برابر پروکسی VPN خود بگذارید (مثلاً http://127.0.0.1:10808).")
    elif "instagram" in host or "login" in low or "rate-limit" in low:
        hint = ("اینستاگرام بدون ورود به حساب اجازهٔ دانلود نمی‌دهد. در فایرفاکس وارد اینستاگرام شوید و در .env بنویسید "
                "YTDLP_COOKIES_BROWSER=firefox (یا فایل cookies.txt را در YTDLP_COOKIES_FILE بدهید).")
    elif "sign in to confirm" in low or "bot" in low:
        hint = "یوتیوب تأیید «ربات نیستید» خواست. در .env بنویسید YTDLP_COOKIES_BROWSER=firefox (بعد از ورود به یوتیوب در فایرفاکس)."
    elif "unsupported url" in low or "[generic]" in low or "403" in low:
        hint = ("لینک مستقیم فایل منقضی شده یا محافظت‌شده است. به‌جای لینک فایل، لینک صفحهٔ ویدیو را بدهید "
                "(مثلاً https://www.aparat.com/v/...) یا فایل را دانلود و آپلود کنید.")
    elif "ffmpeg" in low:
        hint = "ffmpeg پیدا نشد؛ اجرا کنید: pip install imageio-ffmpeg"
    else:
        hint = "yt-dlp را به‌روز کنید: pip install -U yt-dlp"
    return f"{hint}\n(جزئیات: {m[:200]})"


_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def download(url: str, out_dir: Path = config.MEDIA_DIR, need_video: bool = True) -> tuple[Path, dict]:
    url = url.strip().strip('"')
    local = Path(url)
    if local.is_file():                                   # فایل روی کامپیوتر (بدون نیاز به اینترنت/yt-dlp)
        return local.resolve(), {"title": local.stem, "local": True}
    if re.match(r"^[A-Za-z]:[\\/]", url) or url.startswith("\\\\"):
        raise FileNotFoundError(f"فایل پیدا نشد: {url}  (مسیر و نام فایل را با دستور dir بررسی کنید)")
    if aparat_hash(url):                                  # آپارات: اول API خود آپارات (yt-dlp با هر تغییر سایت از کار می‌افتد)
        try:
            return _download_aparat(url, out_dir, need_video)
        except Exception as e:
            print(f"[transcriber] API آپارات ناموفق ({str(e)[:150]}); تلاش با yt-dlp.")
    opts = ytdlp_opts(out_dir, need_video, url)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
    except Exception as e:
        if not _is_direct_file(url):
            raise RuntimeError(explain_download_error(url, e)) from e
        print(f"[transcriber] yt-dlp ناموفق ({str(e)[:120]}); دانلود مستقیم فایل.")
        return _download_direct(url, out_dir)
    if not path.exists():
        path = path.with_suffix(".mp4")
    return path, info


_RX_APARAT = re.compile(r"aparat\.com/(?:v/|video/video/embed/videohash/|embed/)([A-Za-z0-9]{3,16})", re.I)
APARAT_API = "https://www.aparat.com/api/fa/v1/video/video/show/videohash/{}"
APARAT_PROFILES_VIDEO = ("480p", "360p", "720p", "240p", "1080p", "144p")   # برای فریم‌ها ۴۸۰ کافی است و سریع‌تر دانلود می‌شود
APARAT_PROFILES_AUDIO = ("240p", "144p", "360p", "480p", "720p", "1080p")   # فقط صدا لازم است: کوچک‌ترین فایل


def aparat_hash(url: str) -> str | None:
    m = _RX_APARAT.search(url or "")
    return m.group(1) if m else None


def _aparat_api(vh: str, url: str) -> dict:
    import requests
    sess = requests.Session()
    px = proxy_for(url)
    if px == "":
        sess.trust_env = False
    elif px:
        sess.proxies = {"http": px, "https": px}
    r = sess.get(APARAT_API.format(vh), headers={"User-Agent": _UA, "Accept": "application/json"}, timeout=(15, 40))
    r.raise_for_status()
    return r.json()


def _download_aparat(url: str, out_dir: Path, need_video: bool = True) -> tuple[Path, dict]:
    """لینک مستقیم mp4 از API عمومی آپارات (data.attributes.file_link_all[].profile/urls) و دانلود مستقیم آن."""
    vh = aparat_hash(url)
    a = ((_aparat_api(vh, url) or {}).get("data") or {}).get("attributes") or {}
    links = {str(f.get("profile")): [u for u in (f.get("urls") or []) if u] for f in (a.get("file_link_all") or []) if isinstance(f, dict)}
    order = APARAT_PROFILES_VIDEO if need_video else APARAT_PROFILES_AUDIO
    pick = next((p for p in order if links.get(p)), None) or next((p for p in links if links[p]), None)
    if not pick:
        raise RuntimeError("API آپارات لینک فایلی برنگرداند (ویدیوی خصوصی/حذف‌شده یا تغییر API)")
    last = None
    for u in links[pick]:                                 # چند سرور (persian / caspian)
        try:
            path, _ = _download_direct(u, out_dir)
            print(f"[transcriber] آپارات: {pick} از {urlparse(u).hostname}")
            return path, {"title": a.get("title") or vh, "duration": a.get("duration"), "id": vh, "format": pick,
                          "webpage_url": f"https://www.aparat.com/v/{vh}"}
        except Exception as e:
            last = e
    raise RuntimeError(f"دانلود فایل آپارات ناموفق: {last}")


_MEDIA_EXT = (".mp4", ".webm", ".mkv", ".mov", ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac")


def _is_direct_file(url: str) -> bool:
    return urlparse(url).path.lower().endswith(_MEDIA_EXT)


def _download_direct(url: str, out_dir: Path, tries: int = 5) -> tuple[Path, dict]:
    """دانلود مستقیم لینک فایل (مثلاً mp4 با توکن wmsAuthSign) با هدر مرورگر و Referer همان سایت.
    اگر اتصال وسط کار قطع شود، از همان نقطه ادامه می‌دهد (Range). سایت‌های ایرانی بدون پروکسی/VPN."""
    import hashlib
    import time
    import requests
    u = urlparse(url)
    name = Path(unquote(u.path)).name
    path = out_dir / f"{hashlib.sha1(url.encode()).hexdigest()[:12]}{Path(name).suffix.lower() or '.mp4'}"
    sess = requests.Session()
    px = proxy_for(url)
    if px == "":
        sess.trust_env = False                            # پروکسی سیستم (VPN) نادیده گرفته شود
    elif px:
        sess.proxies = {"http": px, "https": px}
    path.unlink(missing_ok=True)
    last = None
    for attempt in range(1, tries + 1):
        have = path.stat().st_size if path.exists() else 0
        headers = {"User-Agent": _UA, "Referer": f"{u.scheme}://{u.netloc}/"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with sess.get(url, headers=headers, stream=True, timeout=(20, 120)) as r:
                if r.status_code in (401, 403, 410):
                    raise RuntimeError(f"سایت اجازهٔ دانلود نداد (HTTP {r.status_code}). لینک‌های دارای توکن (wmsAuthSign و مانند آن) "
                                       "معمولاً زود منقضی می‌شوند؛ لینک را تازه کپی کنید یا فایل را دانلود و آپلود کنید.")
                if r.status_code == 416:                  # فایل کامل شده بود
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(path, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            last = None
            break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            last = e
            got = path.stat().st_size if path.exists() else 0
            print(f"[transcriber] قطع دانلود ({type(e).__name__})، تلاش {attempt}/{tries} از {got / 1e6:.1f}MB")
            time.sleep(min(2 * attempt, 10))
    if last is not None:
        raise RuntimeError(f"دانلود از {u.hostname} چند بار قطع شد. اگر VPN روشن است خاموشش کنید یا فایل را در مرورگر "
                           f"دانلود و آپلود کنید. (جزئیات: {str(last)[:150]})")
    return path, {"title": Path(name).stem or path.stem}


_models: dict = {}                            # مدل‌های Whisper بارگذاری‌شده (برای ویدیو و ویس ممکن است فرق کنند)


def release():
    """آزاد کردن مدل(های) Whisper از رم (برای LOW_RAM)؛ دفعهٔ بعد دوباره بارگذاری می‌شود."""
    global _model
    if _model is not None or _models:
        _model = None
        _models.clear()
        import gc
        gc.collect()


_failed: dict = {}                            # مدل‌هایی که دانلودشان شکست خورد (تا هر ویس دوباره چند دقیقه معطل دانلود نشود)
warnings: list = []                            # هشدارهایی که باید در گزارش پردازش نمایش داده شوند


def _is_download_error(e: Exception) -> bool:
    m = f"{type(e).__name__} {e}".lower()
    return any(k in m for k in ("snapshot", "could not be reached", "connecterror", "connection", "ssl", "localentrynotfound",
                                "cas client", "timed out", "offline", "outgoing traffic", "timeout", "model.bin", "huggingface", "hf.co", "proxy", "max retries"))


def download_hint(name: str) -> str:
    return (f"مدل Whisper «{name}» از HuggingFace دانلود نشد (فیلتر یا قطع اتصال). یک‌بار با VPN اجرا کنید:  python download_models.py  "
            "— اگر VPN فقط پروکسی محلی است، در .env بگذارید HF_PROXY=http://127.0.0.1:10808")


def taraneh_hint(name: str) -> str:
    size = str(name).strip().lower().replace("taraneh-", "") if str(name).lower() in config.TARANEH_REPOS else "medium"
    return (f"مدل ترانه «{name}» هنوز ساخته نشده (پوشهٔ {config.whisper_repo(name)} خالی است). یک‌بار اجرا کنید:  "
            f"python convert_taraneh.py {size}   (دانلود از HuggingFace با VPN، یا با --src پوشهٔ مدلی که قبلاً دانلود کرده‌اید)")


def _cuda_dlls():
    """ویندوز: DLLهای CUDA که با pip نصب شده‌اند (nvidia-cublas-cu12 و nvidia-cudnn-cu12) برای CTranslate2 پیدا شوند."""
    if os.name != "nt":
        return
    try:
        import nvidia
        roots = list(getattr(nvidia, "__path__", []))
    except Exception:
        return
    for root in roots:
        for b in Path(root).glob("*/bin"):
            try:
                os.add_dll_directory(str(b))
            except OSError:
                pass
            if str(b) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")


def device_compute(force_cpu: bool = False) -> tuple[str, str]:
    """WHISPER_DEVICE=auto: اگر کارت گرافیک NVIDIA و CUDA در دسترس است GPU، وگرنه CPU.
    روی GPU، int8 به int8_float16 تبدیل می‌شود (کمترین حافظه؛ Taraneh-WMedium در حدود ۱ گیگ از ۲ گیگ MX450)."""
    dev = "cpu" if force_cpu else (config.WHISPER_DEVICE or "cpu")
    if dev == "auto":
        try:
            _cuda_dlls()
            import ctranslate2
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            dev = "cpu"
    comp = config.WHISPER_COMPUTE or "int8"
    if dev == "cpu" and "float16" in comp:
        comp = "int8"
    elif dev == "cuda" and comp == "int8":
        comp = "int8_float16"
    if dev == "cuda":
        _cuda_dlls()
    return dev, comp


def _load(name, device, compute, local_only=False):
    from faster_whisper import WhisperModel
    if config.is_taraneh(name):                       # ترانه فقط از پوشهٔ محلی بارگذاری می‌شود (هرگز دانلود خودکار ۳ گیگی)
        d = Path(config.whisper_repo(name))
        if not (d / "model.bin").is_file():
            raise FileNotFoundError("model.bin " + taraneh_hint(name))
        return WhisperModel(str(d), device=device, compute_type=compute,
                            cpu_threads=(os.cpu_count() or 4) if device == "cpu" else 0, local_files_only=True)
    kw = dict(device=device, compute_type=compute, cpu_threads=(os.cpu_count() or 4) if device == "cpu" else 0)
    if local_only or whisper_cached(name):            # روی دیسک هست: بدون هیچ اتصال اینترنتی
        kw["local_files_only"] = True
    else:
        msg = f"⬇️ مدل Whisper «{name}» روی دیسک نیست و از HuggingFace دانلود می‌شود (در {config.HF_HUB_CACHE})"
        print(f"[transcriber] {msg}")
        if msg not in warnings:
            warnings.append(msg)
    with config.hf_proxy():
        return WhisperModel(name, **kw)


def _whisper(force_cpu: bool = False, name: str | None = None):
    """مدل Whisper را بارگذاری می‌کند. اگر مدل خواسته‌شده دانلود نشود، به یک مدل کوچک‌تری که قبلاً دانلود شده برمی‌گردد
    (با هشدار در گزارش)، به‌جای این‌که همهٔ ویس‌ها شکست بخورند."""
    global _model
    import time
    name = name or config.WHISPER_MODEL
    want = name
    if name in _failed and time.time() - _failed[name] < 900:      # ۱۵ دقیقه دوباره امتحان نکن
        name = _fallback_name(want)
    if name not in _models or force_cpu:
        if config.LOW_RAM != "0":                  # فقط یک مدل Whisper در رم
            _models.clear()
        device, compute = device_compute(force_cpu)
        try:
            try:
                _models[name] = _load(name, device, compute)
            except Exception as e:
                if device == "cpu" or not _is_gpu_error(e):
                    raise
                print(f"[transcriber] GPU در دسترس نیست ({e}); رونویسی روی CPU انجام می‌شود.")
                _models[name] = _load(name, "cpu", "int8")
        except Exception as e:
            if not _is_download_error(e):
                raise
            _failed[name] = time.time()
            fb = _fallback_name(want, exclude=name)
            hint = taraneh_hint(name) if config.is_taraneh(name) else download_hint(name)
            if not fb:
                raise RuntimeError(hint + f"  (جزئیات: {str(e)[:200]})") from e
            msg = hint + f"  فعلاً با مدل «{fb}» که روی دیسک هست رونویسی می‌شود."
            print(f"[transcriber] {msg}")
            if msg not in warnings:
                warnings.append(msg)
            name = fb
            if name not in _models:
                _models[name] = _load(name, *device_compute(force_cpu), local_only=True)
    _model = _models[name]
    return _model


def _fallback_name(want: str, exclude: str = "") -> str | None:
    """اولین مدل Whisper که کامل روی دیسک هست (بدون اینترنت)."""
    order = [config.VOICE_WHISPER_MODEL, config.WHISPER_MODEL, *config.TARANEH_REPOS,
             "large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"]
    for m in dict.fromkeys(order):
        if m == exclude or m in _failed:
            continue
        if m in _models or whisper_cached(m):
            return m
    return None


def whisper_cached(name: str) -> bool:
    """آیا مدل کامل (با model.bin) روی دیسک هست؟"""
    if config.is_taraneh(name):
        return (Path(config.whisper_repo(name)) / "model.bin").is_file()
    return config.hf_cached(config.whisper_repo(name))


def _is_gpu_error(e: Exception) -> bool:
    """کتابخانه‌های CUDA (cublas/cudnn) نصب نیستند یا کارت گرافیک پشتیبانی نمی‌شود."""
    m = str(e).lower()
    return any(k in m for k in ("cublas", "cudnn", "cuda", "gpu", "float16", "compute type", "out of memory"))


def _load_audio(path: Path) -> np.ndarray:
    """استخراج صدا با ffmpeg به صورت mono 16kHz float32 (دور زدن مشکل نسخه PyAV)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-nostdin", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def transcribe(path: Path, on_segment=None, voice: bool = False, start_at: float = 0.0) -> tuple[list[dict], str]:
    """رونویسی کاملاً محلی با faster-whisper. خروجی: (لیست قطعات {start,end,text}، کد زبان)
    on_segment(segment, percent): برای نمایش زندهٔ متن در سایت، هم‌زمان با رونویسی.
    start_at: ادامهٔ رونویسی نیمه‌کاره از این ثانیه (زمان قطعه‌ها نسبت به ابتدای کل فایل است).
    voice=True: ویس چت — مدل دقیق‌تر (VOICE_WHISPER_MODEL)، زبان ثابت (VOICE_LANGUAGE)، beam بزرگ‌تر و بدون حالت دسته‌ای."""
    name = config.VOICE_WHISPER_MODEL if voice else config.WHISPER_MODEL
    lang = (config.VOICE_LANGUAGE if voice else config.WHISPER_LANGUAGE) or None
    beam = config.VOICE_BEAM if voice else config.WHISPER_BEAM
    prompt = (config.VOICE_PROMPT if voice and (lang or "fa") == "fa" else config.WHISPER_PROMPT) or None
    batch = 0 if voice else config.WHISPER_BATCH
    try:
        audio = _load_audio(path)
    except Exception as e:
        print(f"[transcriber] استخراج صدا با ffmpeg ناموفق ({e}); تلاش با خواندن مستقیم.")
        audio = str(path)
    off = 0.0
    if start_at > 0 and not isinstance(audio, str):     # ادامه از جای قطع‌شده: فقط باقی صدا رونویسی می‌شود
        off = min(float(start_at), len(audio) / 16000)
        audio = audio[int(off * 16000):]
        if len(audio) < 16000 * 0.5:                     # کمتر از نیم ثانیه مانده بود
            return [], (config.VOICE_LANGUAGE if voice else config.WHISPER_LANGUAGE) or "fa"

    def run(model):
        if used_name[0] and config.is_taraneh(used_name[0]):
            return _run_taraneh(model, audio, voice, on_segment, off)
        kw = dict(language=lang, beam_size=beam, initial_prompt=prompt, vad_filter=True)
        if voice:                                    # ویس: سکوت کوتاه بین جمله‌ها کلمه‌ها را نبُرد
            kw["vad_parameters"] = {"min_silence_duration_ms": 700, "speech_pad_ms": 400}
        segments = info = None
        if batch > 1:                     # رونویسی دسته‌ای: چند تکهٔ صدا هم‌زمان (۲ تا ۴ برابر سریع‌تر)
            try:
                from faster_whisper import BatchedInferencePipeline
                segments, info = BatchedInferencePipeline(model=model).transcribe(audio, batch_size=batch, **kw)
            except (ImportError, TypeError) as e:
                print(f"[transcriber] حالت دسته‌ای در دسترس نیست ({e}); رونویسی معمولی.")
        if segments is None:
            segments, info = model.transcribe(audio, condition_on_previous_text=False, **kw)   # جلوگیری از تکرار زنجیره‌ای
        total = (getattr(info, "duration", 0) or 0) + off
        out = []
        for s in segments:
            t = s.text.strip()
            if not t or (prompt and t in prompt and len(t) > 0.6 * len(prompt)):   # متن راهنما که روی سکوت تکرار شده
                continue
            seg = {"start": s.start + off, "end": s.end + off, "text": s.text.strip()}
            out.append(seg)
            if on_segment:
                on_segment(seg, min(100, int(100 * seg["end"] / total)) if total else None)
        return out, info.language
    used_name = [None]

    def load(force_cpu=False):
        m = _whisper(force_cpu=force_cpu, name=name)
        used_name[0] = next((k for k, v in _models.items() if v is m), name)   # شاید به مدل دیگری برگشته باشد
        return m
    try:
        return run(load())
    except Exception as e:                       # مثلاً cublas64_12.dll پیدا نشد یا حافظهٔ گرافیک کم بود
        if not _is_gpu_error(e):
            raise
        print(f"[transcriber] خطای GPU ({e}); تلاش دوباره روی CPU.")
        return run(load(force_cpu=True))


def _run_taraneh(model, audio, voice: bool, on_segment=None, off: float = 0.0) -> tuple[list[dict], str]:
    """ترانه بدون توکن زمان آموزش دیده و هر بار فقط ۳۰ ثانیه صدا می‌شنود. پس صدای بلند با VAD در مرز سکوت به تکه‌های
    حداکثر TARANEH_CHUNK_SEC ثانیه تقسیم می‌شود؛ زمان شروع/پایان هر قطعه از همین تکه‌ها می‌آید و چند تکه با هم
    (BatchedInferencePipeline) رونویسی می‌شوند. زبان همیشه فارسی، بدون متن راهنما (مدل خودش فارسی محاوره‌ای را بلد است)."""
    from faster_whisper import BatchedInferencePipeline
    vad = {"min_silence_duration_ms": 700 if voice else 500, "speech_pad_ms": 400 if voice else 200}
    segments, info = BatchedInferencePipeline(model=model).transcribe(
        audio, language="fa", task="transcribe", beam_size=config.TARANEH_BEAM, batch_size=max(1, config.TARANEH_BATCH),
        chunk_length=max(5, min(30, config.TARANEH_CHUNK_SEC)), vad_filter=True, vad_parameters=vad,
        without_timestamps=True, temperature=0.0, condition_on_previous_text=False)
    total = (getattr(info, "duration", 0) or 0) + off
    out = []
    for s in segments:
        t = s.text.strip()
        if not t:
            continue
        seg = {"start": s.start + off, "end": s.end + off, "text": t}
        out.append(seg)
        if on_segment:
            on_segment(seg, min(100, int(100 * seg["end"] / total)) if total else None)
    return out, "fa"


FIX_PROMPT = """You fix automatic speech recognition (ASR) output. Input is a JSON list of N transcript segments (Persian or English).
Return ONLY a JSON list of exactly N strings in the same order: each segment with spelling, spacing (half-space/ZWNJ), punctuation and obviously mis-recognized words fixed.
Rules: keep the speaker's meaning and colloquial style; never add, remove, merge or reorder content; if unsure keep the original.
Segments: {data}"""


def polish(segs: list[dict], batch: int = 25, on_batch=None) -> list[dict]:
    """اصلاح املایی رونوشت با LLM محلی (مدل FIX_MODEL). متن اصلی در raw می‌ماند و تغییرهای مشکوک رد می‌شود."""
    parts = [segs[i:i + batch] for i in range(0, len(segs), batch)]

    def fix(part):
        try:
            fixed = llm.parse_json(llm.chat(FIX_PROMPT.format(data=json.dumps([s["text"] for s in part], ensure_ascii=False)),
                                            max_tokens=4000, model=config.FIX_MODEL))
            ok = isinstance(fixed, list) and len(fixed) == len(part) and all(isinstance(x, str) for x in fixed)
        except Exception:
            ok = False
        res = []
        for j, s in enumerate(part):
            new = fixed[j].strip() if ok else ""
            if new and 0.4 * len(s["text"]) <= len(new) <= 2 * len(s["text"]) + 20:
                res.append({**s, "raw": s["text"], "text": new})
            else:
                res.append(s)
        return res

    out = []
    for i, part in enumerate(parts):                      # Ollama محلی درخواست‌ها را یکی‌یکی اجرا می‌کند
        res = fix(part)
        out += res
        if on_batch:
            on_batch(res, int(100 * (i + 1) / len(parts)))
    return out
