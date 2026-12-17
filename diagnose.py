"""تشخیص علت پاسخ نادرست: رونویسی؟ بازیابی؟ یا تولید پاسخ؟
  python diagnose.py "پرسش کاربر" "کلمه‌ای که باید در ویدیو باشد" [--expand]
مثال:  python diagnose.py "th چجوری تلفظ میشه؟" mother
  python diagnose.py --dump           (کل رونوشت در یک فایل متنی)
  python diagnose.py --around 242      (متن رونوشت اطراف ثانیهٔ ۲۴۲)"""
import json
import sys

import config
import search
from textutils import fmt_time, normalize


def _segments():
    for f in sorted(config.TRANSCRIPT_DIR.glob("*.json")):
        yield from json.loads(f.read_text(encoding="utf-8")).get("segments", [])


def main(argv):
    if argv and argv[0] == "--dump":                    # کل رونوشت‌ها در یک فایل متنی برای جستجو با Ctrl+F در Notepad
        out = config.DATA_DIR / "transcript_dump.txt"
        with open(out, "w", encoding="utf-8") as fo:
            for f in sorted(config.TRANSCRIPT_DIR.glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                fo.write(f"\n===== {d.get('title', f.name)} =====\n")
                fo.writelines(f"[{fmt_time(s['start'])}] {s['text']}\n" for s in d.get("segments", []))
        print(f"ذخیره شد: {out}")
        return
    if argv and argv[0] == "--around":                  # همهٔ قطعات رونوشت در ±۶۰ ثانیهٔ اطراف یک زمان
        t = float(argv[1])
        for s in _segments():
            if abs(s["start"] - t) <= 60:
                print(f"[{fmt_time(s['start'])}] {s['text']}")
                if s.get("raw") and s["raw"] != s["text"]:
                    print(f"      (قبل از اصلاح: {s['raw']})")
        return
    q, kw = argv[0], argv[1]
    expand = "--expand" in argv
    kn = normalize(kw).lower()
    print(f"\n۱) رونوشت‌های ذخیره‌شده: قطعات حاوی «{kw}»")
    n = 0
    for f in sorted(config.TRANSCRIPT_DIR.glob("*.json")):
        for s in json.loads(f.read_text(encoding="utf-8")).get("segments", []):
            if kn in normalize(s["text"]).lower() or kn in normalize(s.get("raw", "")).lower():
                n += 1
                if n <= 8:
                    print(f"  [{fmt_time(s['start'])}] {s['text']}")
                    if s.get("raw") and s["raw"] != s["text"]:
                        print(f"      (قبل از اصلاح املایی: {s['raw']})")
    if not n:
        print("  هیچ قطعه‌ای نیست ← مشکل از رونویسی است (یا کلمه با املای دیگری نوشته شده؛ املای فارسی/دیگر را هم امتحان کنید).")
        return
    docs = search._all_docs()["docs"]
    ids = {d["id"] for d in docs if kn in normalize(d["payload"]["text"]).lower()}
    print(f"\n۲) chunkهای حاوی کلمه در بانک: {len(ids)} از {len(docs)}")
    print("\n۳) رتبهٔ آن chunkها در هر روش بازیابی (۳۰ نتیجهٔ اول):")
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        r = search.retrieve(q, mode, 30, expand, visual=True)
        pos = [i + 1 for i, h in enumerate(r) if h["id"] in ids]
        print(f"  {mode:15} {pos[:6] if pos else 'در ۳۰ نتیجهٔ اول نیست'}")
    print("\nتفسیر: رتبه ۱ تا ۵ ولی پاسخ غلط ← مشکل از تولید پاسخ؛ رتبه بالاتر از ۵ یا غایب ← مشکل از بازیابی/پرسش.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
