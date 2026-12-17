"""نرمال‌سازی متن فارسی/انگلیسی، توکن‌سازی و ابزارهای زمان."""
import re

_AR2FA = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا", "آ": "ا"})   # آیس = ایس (رونویسی گاهی کلاه را نمی‌گذارد)
_DIAC = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)


def normalize(text: str) -> str:
    text = text.translate(_AR2FA)
    text = _DIAC.sub("", text)
    text = text.replace("\u200c", " ").translate(_DIGITS)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text).lower())


# ---------- ریشه‌یابی سبک فارسی برای BM25 (قاعده‌ای و محتاط) ----------
_FA_WORD = re.compile(r"^[ء-ی]+$")
_PLURAL = ("ترین", "های", "تر", "ها", "ات", "مان", "تان", "شان")   # بقیه دست‌کم ۳ حرف
_LONG = ("ان",)                                                    # «ان» جمع: بقیه دست‌کم ۴ حرف (ایران => ایران). پسوند تک‌حرفی (م، ت، ش، ی) نه: رستم، سیاوش، شناخت
_PERSON = ("ند", "ید", "یم")                                        # شناختند => شناخت (فقط بعد از بن ماضی ...ت/...د)


def fa_stem(w: str) -> str:
    """شناختن/بشناخت/میشناختند => شناخت ، کتابها => کتاب. واژهٔ لاتین و واژهٔ کوتاه (است، شد) دست نمی‌خورد.
    هر قاعده فقط وقتی اجرا می‌شود که ریشهٔ باقی‌مانده به‌اندازهٔ کافی بلند بماند؛ در شک، واژه همان می‌ماند."""
    if len(w) < 4 or not _FA_WORD.match(w):
        return w
    s = w
    for p in ("نمی", "می"):                                         # پیشوند استمراری چسبیده (میشناخت)
        if s.startswith(p) and len(s) - len(p) >= 3:
            s = s[len(p):]
            break
    if len(s) >= 4 and s[-2:] in ("تن", "دن"):                      # مصدر => بن ماضی
        s = s[:-1]
    elif any(s.endswith(x) and len(s) - len(x) >= 3 and s[-len(x) - 1] in "تد" for x in _PERSON):
        x = next(x for x in _PERSON if s.endswith(x) and len(s) - len(x) >= 3 and s[-len(x) - 1] in "تد")
        s = s[:-len(x)]                                              # شناختند => شناخت
    elif any(s.endswith(x) and len(s) - len(x) >= 3 for x in _PLURAL):
        s = s[:-len(next(x for x in _PLURAL if s.endswith(x) and len(s) - len(x) >= 3))]
    elif any(s.endswith(x) and len(s) - len(x) >= 4 for x in _LONG):
        s = s[:-len(next(x for x in _LONG if s.endswith(x) and len(s) - len(x) >= 4))]
    if s[:1] in ("ب", "ن") and len(s) - 1 >= 4 and s[-1] in "تد":   # بشناخت => شناخت (بلند و نبرد دست نمی‌خورند)
        s = s[1:]
    return s if len(s) >= 3 else w


def stem_tokens(toks: list[str]) -> list[str]:
    """واژه‌های اصلی + ریشهٔ آن‌هایی که ریشه‌شان فرق دارد (تطبیق دقیق همچنان امتیاز بیشتری می‌گیرد)."""
    return toks + [x for x in (fa_stem(t) for t in toks) if x not in toks]

def fmt_time(sec) -> str:
    sec = int(sec or 0)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def timestamp_link(url: str, start) -> str:
    s = int(start or 0)
    if "youtube.com" in url or "youtu.be" in url:
        return f"{url}{'&' if '?' in url else '?'}t={s}s"
    return f"{url}#t={s}"


# ---------- تاریخ و ساعت (برای ویس‌های چت) ----------
_WEEKDAYS_FA = ["دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "جمعه", "شنبه", "یکشنبه"]


def to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    """تبدیل تاریخ میلادی به شمسی (الگوریتم حسابی، بدون کتابخانه)."""
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + 365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400 + gd + g_d_m[gm - 1]
    jy = -1595 + 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        return jy, 1 + days // 31, 1 + days % 31
    return jy, 7 + (days - 186) // 30, 1 + (days - 186) % 30


def local_tz(name: str = "Asia/Tehran"):
    """منطقهٔ زمانی؛ در ویندوز بدون بستهٔ tzdata، ساعت ثابت ایران (+۳:۳۰، ایران از ۱۴۰۱ ساعت تابستانی ندارد)."""
    from datetime import timedelta, timezone
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:
        return timezone(timedelta(hours=3, minutes=30), "IRST")


def describe_time(unix: float, tz_name: str = "Asia/Tehran") -> dict:
    """زمان ارسال پیام به‌صورت شمسی، میلادی، روز هفته و ساعت محلی."""
    from datetime import datetime
    d = datetime.fromtimestamp(float(unix), local_tz(tz_name))
    jy, jm, jd = to_jalali(d.year, d.month, d.day)
    return {"jalali": f"{jy:04d}/{jm:02d}/{jd:02d}", "gregorian": d.strftime("%Y-%m-%d"),
            "clock": d.strftime("%H:%M:%S"), "weekday": _WEEKDAYS_FA[d.weekday()], "iso": d.isoformat()}
