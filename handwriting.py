"""خواندن دست‌نوشتهٔ فارسی (عکس یا اسکن PDF) => متن قابل جستجو.

موتور اصلی: Bina (مخصوص فارسی، مجوز CC BY-NC یعنی فقط غیرتجاری؛ برای پروژهٔ درسی مشکلی ندارد) با subprocess:
  - Bina-0.4-Microscopy (پیشنهادی): ۹.۵ میلیون پارامتر، ONNX روی CPU، با همان Python 3.13 و venv برنامه
    (فقط pip install -r requirements.txt داخل پوشهٔ مدل). خطای حرفی روی ۵۰ صفحهٔ دست‌نویس سازنده ~۱۴.۵٪.
  - Bina-0.4-Rizeh: ۷۱ میلیون پارامتر، دقیق‌تر (~۱۱٪) ولی Python 3.10-3.12 و torch/surya خاص => venv جدا (BINA_PYTHON).
BINA_DIR هر کدام را که microscopy.py یا rizeh.py داشته باشد به کار می‌برد.

    BINA_DIR=D:\\rag\\Bina-0.4-Microscopy     (پوشهٔ مدل که با hf download گرفته شده)
    BINA_PYTHON=                               (خالی = پایتون همین برنامه؛ برای Rizeh: python.exe venv جدا)
    BINA_DEVICE=cpu                            (کارت MX450 با ۲ گیگ معمولاً کافی نیست؛ cuda را امتحان کنید)

جایگزین: اگر Bina نصب نباشد (یا HANDWRITING_OCR=vision)، مدل تصویری Ollama (VISION_MODEL، پیشنهاد qwen2.5vl:7b) متن را
رونویسی می‌کند؛ کندتر و برای دست‌خط فارسی ضعیف‌تر.

    python handwriting.py page1.jpg page2.png      # آزمایش: متن خوانده‌شده چاپ می‌شود"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import config

VISION_PROMPT = """This image is a page of HANDWRITTEN (or scanned) Persian/Farsi text, maybe with some English.
Transcribe ALL the text exactly as written, line by line, top to bottom, right to left. Keep the original language and
spelling; do not translate, summarize, explain or add anything. If a word is unreadable write [?].
Return ONLY the transcribed text."""


def _script() -> str:
    """microscopy.py (Bina-0.4-Microscopy، ۹.۵ میلیون پارامتر، ONNX روی CPU، با همان Python 3.13 برنامه)
    یا rizeh.py (Bina-0.4-Rizeh، دقیق‌تر ولی venv جدا با Python 3.10-3.12)."""
    d = Path(config.BINA_DIR) if config.BINA_DIR else None
    for name in ("microscopy.py", "rizeh.py"):
        if d and (d / name).is_file():
            return name
    return ""


def _python() -> str:
    """BINA_PYTHON؛ خالی = همان پایتونی که برنامه با آن اجرا شده (برای Microscopy کافی است)."""
    return config.BINA_PYTHON or sys.executable


def bina_ready() -> tuple[bool, str]:
    """(آماده است؟، توضیح)"""
    d, sc, py = config.BINA_DIR, _script(), _python()
    if not sc:
        return False, f"microscopy.py یا rizeh.py در BINA_DIR پیدا نشد ({d or 'خالی'})"
    if not Path(py).is_file():
        return False, f"BINA_PYTHON پیدا نشد ({py})"
    return True, f"Bina {'Microscopy' if sc == 'microscopy.py' else 'Rizeh'} ({d})"


def engine() -> str:
    """bina | vision | none"""
    mode = config.HANDWRITING_OCR
    if mode in ("off", "0", "none"):
        return "none"
    if mode == "vision":
        return "vision" if config.LLM_PROVIDER != "none" else "none"
    ok, _ = bina_ready()
    if ok:
        return "bina"
    if mode == "bina":
        return "none"
    return "vision" if config.LLM_PROVIDER != "none" else "none"


def _bina(paths: list[Path], log=print) -> list[str]:
    """همهٔ عکس‌ها با یک بار اجرای rizeh.py (مدل یک بار بارگذاری می‌شود)."""
    out = Path(tempfile.mkdtemp(prefix="bina_"))
    try:
        sc = _script()
        cmd = [_python(), sc, *[str(p.resolve()) for p in paths], "--out", str(out), "--device", config.BINA_DEVICE]
        if sc == "rizeh.py":
            cmd += ["--input-type", config.BINA_INPUT_TYPE]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")   # ویندوز: Bina فایل‌ها را بدون encoding می‌خواند (cp1252)
        tp = Path(config.BINA_DIR) / ".rizeh-runtime" / "table" / "Scripts" / "python.exe"   # ویندوز: Bina پیش‌فرض bin/python را می‌گردد
        if tp.is_file():
            env.setdefault("BINA_TABLE_PYTHON", str(tp))
        env.setdefault("MODEL_CACHE_DIR", str(Path(config.BINA_DIR).parent / "surya_models"))   # مدل‌های Surya کنار Bina، نه درایو C
        if config.BINA_DEVICE == "cpu":
            env.setdefault("GATE_DEVICE", "cpu")
            env.setdefault("CUDA_VISIBLE_DEVICES", "")
        if config.HF_PROXY:                                      # بار اول مدل چیدمان Surya دانلود می‌شود
            env.update(HTTPS_PROXY=config.HF_PROXY, HTTP_PROXY=config.HF_PROXY)
        t = time.time()
        log(f"✍️ Bina ({sc[:-3]}): خواندن {len(paths)} صفحهٔ دست‌نوشته روی {config.BINA_DEVICE}...")
        r = subprocess.run(cmd, cwd=config.BINA_DIR, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=config.BINA_TIMEOUT)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-6:]
            raise RuntimeError("Bina خطا داد:\n" + "\n".join(tail))
        texts = []
        for p in paths:
            f = out / f"{p.stem}.txt"
            if not f.is_file():                                    # بعضی نسخه‌ها فقط json می‌نویسند
                j = out / f"{p.stem}.json"
                texts.append(json.loads(j.read_text(encoding="utf-8")).get("text", "") if j.is_file() else "")
            else:
                texts.append(f.read_text(encoding="utf-8"))
        log(f"✍️ Bina: {sum(len(x) for x in texts)} نویسه در {time.time() - t:.0f} ثانیه")
        return [x.strip() for x in texts]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _vision(paths: list[Path], log=print) -> list[str]:
    import llm
    out = []
    for i, p in enumerate(paths, 1):
        try:
            txt = llm.chat(VISION_PROMPT, images=[p.read_bytes()], max_tokens=2500, model=config.VISION_MODEL)
        except Exception as e:
            log(f"✍️ مدل تصویری: صفحهٔ {i} خوانده نشد: {e}")
            txt = ""
        out.append((txt or "").strip().strip("`").strip())
        log(f"✍️ مدل تصویری ({config.VISION_MODEL}): صفحهٔ {i}/{len(paths)}، {len(out[-1])} نویسه")
    return out


def read_pages(paths: list[Path], log=print) -> tuple[list[str], str]:
    """(متن هر صفحه، موتور به‌کاررفته). اگر Bina خطا داد، مدل تصویری جایش کار می‌کند."""
    paths = [Path(p) for p in paths]
    eng = engine()
    if eng == "bina":
        try:
            out, step = [], max(1, config.HANDWRITING_BATCH)
            for i in range(0, len(paths), step):              # کتاب ۴۰۰ صفحه‌ای: چند صفحه در هر اجرا، با گزارش پیشرفت
                if len(paths) > step:
                    log(f"✍️ صفحه‌های {i + 1} تا {min(i + step, len(paths))} از {len(paths)}")
                out += _bina(paths[i:i + step], log)
            return out, "bina"
        except Exception as e:
            log(f"⚠️ {e}\nبه‌جای آن مدل تصویری Ollama به کار می‌رود.")
            if config.LLM_PROVIDER == "none":
                return [""] * len(paths), "none"
            eng = "vision"
    if eng == "vision":
        return _vision(paths, log), "vision"
    raise RuntimeError("موتور خواندن دست‌نوشته در دسترس نیست: Bina نصب نیست (BINA_DIR/BINA_PYTHON در .env) "
                       "و مدل تصویری Ollama هم خاموش است.")


def status() -> dict:
    ok, why = bina_ready()
    return {"engine": engine(), "bina": ok, "detail": why, "vision_model": config.VISION_MODEL}


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(status())
    texts, eng = read_pages(sys.argv[1:])
    for f, t in zip(sys.argv[1:], texts):
        print(f"===== {f} ({eng}) =====\n{t}\n")
