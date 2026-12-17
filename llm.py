"""لایهٔ ساده روی LLM محلی: متن + تصویر (Vision) از طریق API بومی Ollama.
فقط هوش مصنوعی محلی استفاده می‌شود؛ هیچ درخواستی به سرویس ابری فرستاده نمی‌شود."""
import base64
import json
import re

import requests

import config


def _check_provider():
    if config.LLM_PROVIDER == "none":
        raise RuntimeError("LLM غیرفعال است (LLM_PROVIDER=none)")
    if config.LLM_PROVIDER != "ollama":
        raise RuntimeError(f"LLM_PROVIDER={config.LLM_PROVIDER!r} پشتیبانی نمی‌شود؛ این پروژه فقط با Ollama محلی کار می‌کند "
                           "(در .env مقدار LLM_PROVIDER=ollama یا none بگذارید).")


# ---------- مدل هر مرحله: بررسی نصب‌بودن و جایگزین خودکار ----------
_tags = {"t": 0.0, "models": None}          # فهرست مدل‌های نصب‌شده روی Ollama (هر ۶۰ ثانیه تازه می‌شود)
_warned: set = set()
_last = {"model": None}                     # آخرین مدلی که در رم بارگذاری شد (برای LOW_RAM)


def installed_models(refresh: bool = False) -> dict | None:
    """{نام مدل: حجم بایت} از GET /api/tags؛ None اگر Ollama در دسترس نباشد."""
    import time
    if refresh or _tags["models"] is None or time.time() - _tags["t"] > 60:
        try:
            r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
            r.raise_for_status()
            _tags["models"] = {m["name"]: m.get("size", 0) for m in r.json().get("models", [])}
        except Exception:
            _tags["models"] = None
        _tags["t"] = time.time()
    return _tags["models"]


OLLAMA_DOWN = ("Ollama خاموش است یا در دسترس نیست. رونویسی بدون Ollama انجام شد و ذخیره ماند، ولی ساخت بردار (ایندکس)، "
               "تحلیل تصویر و اصلاح املا به Ollama نیاز دارند. Ollama را روشن کنید و در کتابخانه «ادامه» را بزنید "
               "(یا همان فایل/لینک/چت را دوباره بدهید) تا فقط ایندکس انجام شود، بدون رونویسی دوباره.")


def ollama_up() -> bool:
    """آیا Ollama همین الان جواب می‌دهد؟"""
    return installed_models(refresh=True) is not None


def is_down_error(e: BaseException) -> bool:
    """خطای «Ollama در دسترس نیست» (اتصال رد شد / سرور خاموش)."""
    import requests as _rq
    return isinstance(e, (ConnectionError, _rq.ConnectionError)) or "در دسترس نیست" in str(e)


def _find(name: str, have: dict) -> str | None:
    if not name:
        return None
    if name in have:
        return name
    if ":" not in name and f"{name}:latest" in have:
        return f"{name}:latest"
    if name.endswith(":latest") and name[:-7] in have:
        return name[:-7]
    return None


_EMBED_HINT = re.compile(r"(embed|bge|e5|minilm|nomic|arctic|rerank)", re.I)


def resolve(model: str | None, vision: bool = False) -> str:
    """اگر مدل خواسته‌شده نصب نباشد: LLM_MODEL، سپس اولین مدل متنی نصب‌شده (با یک هشدار در کنسول)."""
    model = model or (config.VISION_MODEL if vision else config.LLM_MODEL)
    have = installed_models()
    if not have:                             # Ollama در دسترس نیست / هیچ مدلی نیست: خطای اصلی را خود درخواست نشان می‌دهد
        return model
    got = _find(model, have)
    if got:
        return got
    chain = [config.VISION_MODEL, config.LLM_MODEL] if vision else [config.LLM_MODEL, config.ANSWER_MODEL]
    chain += [m for m in have if not _EMBED_HINT.search(m)]
    for m in chain:
        got = _find(m, have)
        if got:
            if model not in _warned:
                _warned.add(model)
                print(f"[llm] مدل {model!r} نصب نیست؛ به‌جای آن {got!r} استفاده می‌شود (برای نصب: ollama pull {model})")
            return got
    return model


def unload(model: str):
    """خارج کردن مدل از رم (keep_alive=0)."""
    try:
        requests.post(f"{config.OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
    except Exception:
        pass


def _swap(model: str):
    """بارگذاری ترتیبی مدل‌ها برای رم کم: پیش از بارگذاری مدل جدید، مدل قبلی خارج شود."""
    prev, _last["model"] = _last["model"], model
    if not prev or prev == model or config.LOW_RAM in ("0", "off", "no"):
        return
    if config.LOW_RAM == "auto":
        have = installed_models() or {}
        big = config.LOW_RAM_BIG_GB * 1e9
        if have.get(prev, 0) < big and have.get(model, 0) < big:
            return
    unload(prev)


def _body(user, system, images, max_tokens, model, stream, temperature=None):
    _check_provider()
    images = images or []
    model = resolve(model, vision=bool(images))
    _swap(model)
    msg = {"role": "user", "content": user}
    if images:
        msg["images"] = [base64.b64encode(i).decode() for i in images]
    return model, {
        "model": model,
        "messages": ([{"role": "system", "content": system}] if system else []) + [msg],
        "stream": stream,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,           # مدل در حافظه بماند تا هر درخواست دوباره بارگذاری نشود
        "options": {"num_predict": max_tokens, "num_ctx": config.OLLAMA_NUM_CTX,
                    **({"temperature": temperature} if temperature is not None else {})},
    }


def _post(body, model, stream=False):
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=config.OLLAMA_TIMEOUT, stream=stream)
    except requests.ConnectionError as e:
        raise ConnectionError(f"Ollama در {config.OLLAMA_URL} در دسترس نیست؛ برنامهٔ Ollama را اجرا کنید (ollama serve).") from e
    if r.status_code == 404 and "not found" in r.text.lower():
        raise RuntimeError(f"مدل {model!r} روی Ollama نصب نیست؛ اجرا کنید: ollama pull {model}")
    r.raise_for_status()
    return r


def chat(user: str, system: str = "", images: list[bytes] | None = None,
         max_tokens: int = 2000, model: str | None = None) -> str:
    """ارسال پیام به Ollama محلی (POST /api/chat) و برگرداندن متن پاسخ."""
    model, body = _body(user, system, images, max_tokens, model, False)
    return (_post(body, model).json().get("message") or {}).get("content", "") or ""


def chat_stream(user: str, system: str = "", images: list[bytes] | None = None,
                max_tokens: int = 2000, model: str | None = None, temperature: float | None = None):
    """مثل chat ولی پاسخ را کلمه‌به‌کلمه (هم‌زمان با تولید) برمی‌گرداند."""
    model, body = _body(user, system, images, max_tokens, model, True, temperature)
    with _post(body, model, stream=True) as r:
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            if d.get("error"):
                raise RuntimeError(d["error"])
            piece = (d.get("message") or {}).get("content", "")
            if piece:
                yield piece
            if d.get("done"):
                break


def parse_json(text: str):
    """استخراج اولین JSON معتبر از خروجی LLM (حتی اگر داخل ```json باشد)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)      # مدل‌های استدلالی محلی (مثل qwen3/deepseek-r1)
    text = re.sub(r"```(?:json)?", "", text).strip()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return json.JSONDecoder().raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("JSON not found in LLM output")
