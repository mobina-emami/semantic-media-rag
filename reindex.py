"""ساخت دوبارهٔ بردارها از متن‌های ذخیره‌شده (بدون رونویسی دوباره).

دو کاربرد:
  ۱) بعد از عوض‌کردن مدل embedding (مثلاً bge-m3 => qwen3-embedding:0.6b): هر مدل بانک جدای خودش را دارد؛
     این دستور قطعه‌های بانک قبلی را با مدل جدید بردار می‌کند. بانک قبلی دست‌نخورده می‌ماند (برگشت = عوض‌کردن .env).
  ۲) افزودن «واژه‌های انگلیسیِ فارسی‌نوشته» (آیس کریم = ice cream = بستنی) به ویدیوهایی که قبلاً ایندکس شده‌اند.
     (اگر بانک دیگری نباشد، همین بانک فعلی بازسازی می‌شود.)

    python reindex.py            # خودکار
    python reindex.py --list     # فهرست بانک‌ها
    python reindex.py media_rag  # از یک بانک مشخص
    python reindex.py --check-words --dry   # فقط نشان می‌دهد چه واژه‌هایی حذف می‌شوند (بدون تغییر)
    python reindex.py --check-words   # فقط بررسی دوم واژه‌ها با جملهٔ اطراف («ریلی» = rail، نه really)؛ سریع
    python reindex.py --fresh-words   # واژه‌های انگلیسی همه‌چیز دوباره از LLM پرسیده شود (کند؛ وقتی واژه‌ای جا مانده)
Ollama باید روشن باشد. روی CPU برای هر چند قطعه یک درخواست LLM (واژه‌ها) زمان می‌برد؛ اگر قطع شد دوباره اجرا کنید:
قطعه‌هایی که واژه‌هایشان پیدا شده دوباره به LLM داده نمی‌شوند.
"""
import sys

import config
import indexer

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main(args):
    print(f"مدل embedding فعلی: {config.embed_id()}  =>  بانک «{config.COLLECTION}»")
    print(f"پوشهٔ بانک برداری: {config.QDRANT_PATH}")
    if args and args[0] == "--list":
        for name in indexer.all_collections():
            print(f"  {'*' if name == config.COLLECTION else ' '} {name}: {indexer._count(name)} قطعه")
        return
    if args and args[0] == "--check-words":
        indexer.check_words(dry_run="--dry" in args)
        print("حالا سرور را (دوباره) اجرا کنید.")
        return
    fresh = "--fresh-words" in args
    args = [a for a in args if a != "--fresh-words"]
    n = indexer.reindex(args[0] if args else None, fresh_words=fresh)
    if n:
        print(f"✅ {n} قطعه دوباره بردار شد. حالا سرور را (دوباره) اجرا کنید.")


if __name__ == "__main__":
    main(sys.argv[1:])
