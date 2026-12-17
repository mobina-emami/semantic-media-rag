"""ساخت یک‌بارهٔ مدل فارسی «ترانه» (Taraneh) برای faster-whisper.

مدل‌های ترانه (https://github.com/areffarhadi/persian-asr) روی HuggingFace با قالب transformers منتشر شده‌اند؛
faster-whisper قالب CTranslate2 می‌خواهد. این اسکریپت مدل را دانلود (یا از پوشهٔ محلی برمی‌دارد)، تبدیل و فشرده (int8)
می‌کند و در TARANEH_DIR (پیش‌فرض models/taraneh/taraneh-medium) می‌گذارد. بعد از آن هیچ اینترنتی لازم نیست.

    python convert_taraneh.py medium                       # دانلود areffarhadi/Taraneh-WMedium (حدود ۳ گیگ، با VPN) و تبدیل
    python convert_taraneh.py medium --src D:\\rag\\Taraneh-WMedium   # مدلی که قبلاً دانلود کرده‌اید (بدون اینترنت)
    python convert_taraneh.py base                         # نسخهٔ سریع‌تر و کم‌دقت‌تر (حدود ۳۰۰ مگ)

پیش‌نیاز فقط برای همین تبدیل:  pip install transformers torch
اندازه‌ها: base ← حدود ۸۰ مگ، medium ← حدود ۸۰۰ مگ، large ← حدود ۱.۶ گیگ روی دیسک (بعد از int8).
روی کارت گرافیک ۲ گیگی (MX450) medium جا می‌شود؛ large نه (روی CPU کار می‌کند ولی کند است).
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"           # این اسکریپت مخصوص دانلود است
import config  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
          "merges.txt", "added_tokens.json", "special_tokens_map.json", "normalizer.json", "model.safetensors"]


def download(repo: str, tries: int = 5) -> Path:
    from huggingface_hub import snapshot_download
    for i in range(1, tries + 1):
        try:
            with config.hf_proxy():
                return Path(snapshot_download(repo, cache_dir=str(config.HF_HUB_CACHE),
                                              allow_patterns=_FILES + ["*.safetensors", "*.json", "*.txt"]))
        except Exception as e:
            print(f"   ✗ تلاش {i}/{tries}: {type(e).__name__}: {str(e)[:200]}")
            time.sleep(min(30, 5 * i))
    sys.exit("دانلود نشد. VPN را روشن کنید (یا HF_PROXY را در .env بگذارید) و دوباره اجرا کنید؛ از همان‌جا ادامه می‌دهد.\n"
             f"یا فایل‌ها را از https://huggingface.co/{repo}/tree/main در مرورگر دانلود کنید و با --src پوشه را بدهید.")


def convert(src: Path, out: Path, quant: str) -> None:
    try:
        from ctranslate2.converters import TransformersConverter
        from transformers import WhisperTokenizerFast
        import torch  # noqa: F401
    except ImportError as e:
        sys.exit(f"کتابخانهٔ لازم برای تبدیل نصب نیست ({e.name}). اجرا کنید:  pip install transformers torch ctranslate2")
    tmp = Path(tempfile.mkdtemp(prefix="taraneh_", dir=str(out.parent)))
    try:
        print(f"🔧 تبدیل به CTranslate2 ({quant}) ... (چند دقیقه طول می‌کشد)")
        copy = [f for f in ("preprocessor_config.json",) if (src / f).is_file()]
        TransformersConverter(str(src), copy_files=copy, low_cpu_mem_usage=True).convert(str(tmp), quantization=quant, force=True)
        # ترانه tokenizer.json ندارد؛ بدون آن faster-whisper توکنایزر را از اینترنت (openai/whisper-tiny) می‌خواهد
        tok = WhisperTokenizerFast.from_pretrained(str(src))
        tok_dir = tmp / "_tok"
        tok.save_pretrained(str(tok_dir))
        shutil.copy2(tok_dir / "tokenizer.json", tmp / "tokenizer.json")
        shutil.rmtree(tok_dir, ignore_errors=True)
        if not (tmp / "preprocessor_config.json").is_file():
            import json
            n_mels = json.loads((src / "config.json").read_text(encoding="utf-8")).get("num_mel_bins", 80)
            (tmp / "preprocessor_config.json").write_text(json.dumps({"feature_size": n_mels, "sampling_rate": 16000,
                                                                     "hop_length": 160, "chunk_length": 30, "n_fft": 400}))
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"   ✓ ساخته شد: {out}  ({sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f} MB)")


def check(out: Path) -> None:
    """بارگذاری آزمایشی و رونویسی یک ثانیه سکوت (فقط برای اطمینان از سالم بودن خروجی)."""
    import numpy as np
    from faster_whisper import WhisperModel
    m = WhisperModel(str(out), device="cpu", compute_type="int8", local_files_only=True)
    segs, info = m.transcribe(np.zeros(16000, np.float32), language="fa", without_timestamps=True, vad_filter=False)
    list(segs)
    ok = "<|fa|>" in m.hf_tokenizer.get_vocab()
    print(f"   ✓ آزمایش بارگذاری: n_mels={m.feature_extractor.mel_filters.shape[0]}، زبان فارسی در توکنایزر: {'بله' if ok else 'خیر'}")


def main():
    ap = argparse.ArgumentParser(description="ساخت مدل ترانه برای faster-whisper")
    ap.add_argument("size", nargs="?", default="medium", choices=["base", "medium", "large"])
    ap.add_argument("--src", help="پوشهٔ مدل transformers که قبلاً دانلود شده (config.json و model.safetensors داخلش است)")
    ap.add_argument("--quant", default="int8_float16", help="int8_float16 (پیش‌فرض؛ روی CPU و GPU) | int8 | float16")
    a = ap.parse_args()
    name = f"taraneh-{a.size}"
    out = config.taraneh_dir(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    if (out / "model.bin").is_file() and (out / "tokenizer.json").is_file():
        print(f"✓ {name} از قبل ساخته شده: {out}  (برای ساخت دوباره پوشه را پاک کنید)")
        return
    if a.src:
        src = Path(a.src).expanduser().resolve()
        if not (src / "config.json").is_file():
            sys.exit(f"در {src} فایل config.json نیست؛ پوشه‌ای را بدهید که فایل‌های مدل مستقیم داخلش هستند.")
    else:
        repo = config.TARANEH_REPOS[name]
        print(f"⬇️ دانلود {repo} از HuggingFace در {config.HF_HUB_CACHE}  (پروکسی: {config.HF_PROXY or 'ندارد'})")
        src = download(repo)
    convert(src, out, a.quant)
    try:
        check(out)
    except Exception as e:
        print(f"   ⚠️ آزمایش بارگذاری ناموفق: {e}")
    print(f"\nدر .env بنویسید:\n  WHISPER_MODEL={name}\n  VOICE_WHISPER_MODEL={name}\n"
          "فایل دانلودی اصلی (model.safetensors) دیگر لازم نیست و می‌توانید پاکش کنید.")


if __name__ == "__main__":
    main()
