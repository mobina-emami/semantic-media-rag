"""آزمون سرتاسری فقط با هوش مصنوعی محلی (Ollama + faster-whisper) روی یک لینک نمونه.
  python smoke_local.py "https://www.aparat.com/v/xxxx" "پرسش دربارهٔ محتوای ویدیو"
  python smoke_local.py "https://site.ir/page-with-video" "پرسش" --site      (خزش صفحه و یافتن رسانه با LLM)
داده‌ها در پوشهٔ جدای data_smoke ذخیره می‌شوند تا بانک اصلی شما دست نخورد.
هر مرحله با ✓ یا ✗ و راهنمای رفع خطا چاپ می‌شود."""
import os
import sys
import time

os.environ.setdefault("DATA_DIR", "data_smoke")

import requests  # noqa: E402

import config  # noqa: E402

OK, BAD = "✓", "✗"


def step(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"{OK} {name} ({time.time() - t:.0f} ثانیه)")
        return r
    except Exception as e:
        print(f"{BAD} {name}: {e}")
        sys.exit(1)


def check_ollama():
    try:
        tags = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=10).json()
    except requests.RequestException:
        raise RuntimeError(f"Ollama در {config.OLLAMA_URL} جواب نمی‌دهد؛ برنامهٔ Ollama را باز کنید یا اجرا کنید: ollama serve")
    have = {m["name"] for m in tags.get("models", [])}
    have |= {n.split(":")[0] for n in have if n.endswith(":latest")}
    need = {config.LLM_MODEL}                    # مدل اصلی حتماً لازم است؛ بقیه اگر نباشند جایگزین می‌شوند
    if config.EMBED_PROVIDER == "ollama":
        need.add(config.OLLAMA_EMBED_MODEL)
    missing = sorted(m for m in need if m not in have)
    if missing:
        raise RuntimeError("این مدل‌ها روی Ollama نصب نیستند: " + "، ".join(missing)
                           + " ← اجرا کنید: " + " ; ".join(f"ollama pull {m}" for m in missing))
    import llm
    for label, m, vis in [("تشخیص لینک", config.LINK_MODEL, False), ("گسترش پرسش", config.QUERY_MODEL, False),
                          ("پاسخ", config.ANSWER_MODEL, False), ("اصلاح املا", config.FIX_MODEL, False),
                          ("عکس و جدول", config.VISION_MODEL, True)]:
        used = llm.resolve(m, vision=vis)
        print(f"   {label}: {used}" + ("" if used == m or used.split(':latest')[0] == m else f"   (⚠️ {m} نصب نیست ← ollama pull {m})"))
    print(f"   مدل‌ها: LLM={config.LLM_MODEL}  embedding="
          + config.embed_id()
          + f"  reranker={config.RERANK_MODEL if config.RERANK_ENABLED else 'خاموش'}  whisper={config.WHISPER_MODEL}")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        sys.exit(2)
    url, question, site = argv[0], argv[1], "--site" in argv
    if config.LLM_PROVIDER != "ollama":
        print(f"{BAD} LLM_PROVIDER={config.LLM_PROVIDER}؛ برای این آزمون در .env بگذارید LLM_PROVIDER=ollama")
        sys.exit(1)
    step("۰) اتصال به Ollama و وجود مدل‌ها", check_ollama)
    import indexer
    import pipeline
    import search
    import transcriber
    step("۰) بارگذاری مدل embedding", lambda: indexer.embed(["آزمون"]))
    step("۰) بارگذاری Whisper محلی", lambda: transcriber._whisper())
    if site:
        n = step("۱-۴) خزش، یافتن رسانه با LLM، رونویسی و درج در بانک برداری",
                 lambda: pipeline.ingest_site([url], max_pages=1, with_visual=False))
    else:
        n = step("۳-۴) دانلود، رونویسی و درج در بانک برداری", lambda: pipeline.process_media(url, with_visual=False))
    if not n and not indexer.collection_exists():
        print(f"{BAD} هیچ قطعه‌ای ایندکس نشد (رسانه‌ای پیدا نشد یا دانلود ناموفق بود؛ پیام‌های بالا را ببینید)")
        sys.exit(1)
    print(f"   {n} قطعه ایندکس شد (پوشهٔ {config.DATA_DIR})")
    r = step("۶-۹) گسترش پرسش، جستجو، رتبه‌بندی و پاسخ", lambda: search.answer(question))
    print("\nپاسخ:\n" + r["answer"] + "\n")
    for i, s in enumerate(r["sources"], 1):
        print(f"  [{i}] امتیاز {s.get('score', 0):.2f}  {s.get('link') or s.get('source_url', '')}")
    print(f"\n{OK} همهٔ مراحل فقط با مدل‌های محلی اجرا شد.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
