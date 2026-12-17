"""دانلود یک‌بارهٔ همهٔ مدل‌های محلی از HuggingFace: Whisper (ویس و ویدیو)، embedding و reranker.
(مدل فارسی ترانه با convert_taraneh.py ساخته می‌شود.)

    python download_models.py                  # همهٔ مدل‌هایی که .env لازم دارد
    python download_models.py large-v3-turbo   # فقط یک مدل Whisper (یا نام کامل مخزن)

همه در یک پوشهٔ ثابت ذخیره می‌شوند (HF_CACHE_DIR در .env، یا پوشهٔ hf_cache کنار برنامه). مدلی که کامل روی دیسک است دوباره
دانلود نمی‌شود، و وقتی همهٔ مدل‌ها روی دیسک باشند برنامه دیگر هیچ اتصالی به HuggingFace نمی‌گیرد (VPN لازم نیست).
اگر دانلود قطع شد دوباره اجرا کنید؛ از همان‌جا ادامه می‌دهد.
در ایران: VPN را روشن کنید. اگر VPN فقط پروکسی محلی می‌دهد (v2rayN)، در .env بگذارید HF_PROXY=http://127.0.0.1:10808
"""
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "0"           # این اسکریپت مخصوص دانلود است
import config  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def fetch(repo: str, tries: int = 5) -> bool:
    from huggingface_hub import snapshot_download
    for i in range(1, tries + 1):
        try:
            with config.hf_proxy():
                snapshot_download(repo, cache_dir=str(config.HF_HUB_CACHE))
            if config.hf_cached(repo):
                print("   ✓ کامل شد")
                return True
        except Exception as e:
            print(f"   ✗ تلاش {i}/{tries}: {type(e).__name__}: {str(e)[:200]}")
        time.sleep(min(30, 5 * i))
    return False


def main(names):
    print(f"پوشهٔ مدل‌ها: {config.HF_HUB_CACHE}")
    print(f"پروکسی HuggingFace: {config.HF_PROXY or '(ندارد؛ VPN سیستم یا اتصال مستقیم)'}")
    items = [("Whisper", config.whisper_repo(n)) for n in names] if names else config.needed_hf_models()
    bad = []
    for label, repo in items:
        if config.is_taraneh(repo):                 # ترانه دانلود + تبدیل لازم دارد، نه فقط دانلود
            if config.hf_cached(repo):
                print(f"✓ {label}: {repo} (مدل ترانه از قبل ساخته شده)")
            else:
                size = next((k.split("-")[1] for k in config.TARANEH_REPOS if repo.lower().endswith(k)), "medium")
                print(f"⚠️ {label}: مدل ترانه هنوز ساخته نشده. اجرا کنید:  python convert_taraneh.py {size}")
                bad.append(repo)
            continue
        if config.hf_cached(repo):
            print(f"✓ {label}: {repo} (از قبل روی دیسک هست)")
            continue
        print(f"⬇️ {label}: {repo}")
        if not fetch(repo):
            bad.append(repo)
    if bad:
        print("\nدانلود نشد: " + "، ".join(bad) + "\nVPN را عوض کنید یا HF_PROXY را در .env درست کنید و دوباره اجرا کنید.")
        sys.exit(1)
    print("\nهمهٔ مدل‌ها روی دیسک‌اند؛ از این به بعد برنامه بدون VPN و بدون اتصال به HuggingFace کار می‌کند.")


if __name__ == "__main__":
    main(sys.argv[1:])
