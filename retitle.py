"""عنوان معنی‌دار و چکیدهٔ یک‌خطی برای محتواهایی که قبلاً پردازش شده‌اند (بدون رونویسی یا ساخت دوبارهٔ بردار).

  python retitle.py --dry-run            فقط نمایش پیشنهادها (هیچ چیز ذخیره نمی‌شود)
  python retitle.py                      اسم‌های بی‌معنی + محتواهای بدون چکیده
  python retitle.py --only-junk          فقط اسم‌های بی‌معنی
  python retitle.py --force              همه، حتی آن‌هایی که چکیده دارند
  python retitle.py --source "<منبع>"    فقط یک مورد

اسم معنی‌دار فایل (مثل «شاهنامه رستم و سهراب قسمت ۳») همیشه همان می‌ماند؛ فقط چکیده به آن اضافه می‌شود.
اگر سرور (uvicorn api:app) روشن باشد، تغییرها از راه همان سرور ثبت می‌شوند (بانک برداری محلی هم‌زمان فقط یک برنامه را می‌پذیرد)."""
import argparse
import sys
import time

import requests

import autotitle
import config
import pipeline


def quality(source: str, e: dict) -> str:
    if autotitle.is_local(source):
        return autotitle.name_quality(source)
    return autotitle.title_quality(e.get("orig_name") or e.get("title", ""), source)


def candidates(db: dict, only_junk: bool, force: bool, source: str = "") -> list[str]:
    out = []
    for s, e in db.items():
        if s.startswith("telegram:") or e.get("kind") == "chat" or (source and s != source):
            continue
        junk = quality(s, e) != "keep"
        if source or force or junk or (not only_junk and not e.get("summary")):
            out.append(s)
    return out


def _server(url: str) -> bool:
    try:
        return requests.get(f"{url}/api/library", timeout=3).ok
    except Exception:
        return False


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="فقط نمایش؛ چیزی ذخیره نمی‌شود")
    ap.add_argument("--force", action="store_true", help="همهٔ محتواها، حتی آن‌هایی که چکیده دارند")
    ap.add_argument("--only-junk", action="store_true", help="فقط محتواهایی که اسم/عنوانشان بی‌معنی است")
    ap.add_argument("--source", default="", help="فقط همین منبع")
    ap.add_argument("--api", default="http://127.0.0.1:8000", help="نشانی سرور، اگر روشن است")
    a = ap.parse_args()
    db = pipeline._db()
    todo = candidates(db, a.only_junk, a.force, a.source)
    print(f"{len(todo)} از {len(db)} محتوا  (مدل: {config.TITLE_MODEL}{' — فقط نمایش' if a.dry_run else ''})\n")
    via_api = not a.dry_run and _server(a.api)
    if via_api:
        print(f"سرور روشن است؛ تغییرها از راه {a.api} ثبت می‌شوند\n")
    total, rows = time.time(), []
    for i, s in enumerate(todo, 1):
        e = db[s]
        r = autotitle.retitle(s, dry_run=True)
        status = "خطا: " + r["error"] if r["error"] else ("عنوان جدید" if r["title"] != e.get("title") else "عنوان همان")
        print(f"[{i}/{len(todo)}] {s[:90]}")
        print(f"   قبلی : {e.get('title', '')}")
        print(f"   جدید : {r['title']}   [{r['how']}]")
        print(f"   چکیده: {r['summary'] or '—'}")
        print(f"   زمان LLM: {r['sec']} ثانیه   ({status})\n")
        rows.append((s, e.get("title", ""), r))
        if a.dry_run or r["error"]:
            continue
        summary = r["summary"] or e.get("summary", "")
        if via_api:
            resp = requests.post(f"{a.api}/api/retitle", json={"source": s, "title": r["title"], "summary": summary}, timeout=60)
            if not resp.ok:
                print(f"   ⚠️ ثبت ناموفق: {resp.text[:200]}")
        else:
            autotitle.apply(s, r["title"], summary, r["orig_name"])
    secs = [r["sec"] for _, _, r in rows if r["sec"]]
    print(f"پایان: {len(rows)} مورد در {time.time() - total:.0f} ثانیه"
          + (f"؛ میانگین هر فراخوانی LLM {sum(secs) / len(secs):.1f} ثانیه" if secs else ""))
    if a.dry_run:
        print("چیزی ذخیره نشد (--dry-run). برای ثبت، بدون --dry-run اجرا کنید.")


if __name__ == "__main__":
    main()
