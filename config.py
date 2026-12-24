"""تنظیمات مرکزی پروژه (همه از متغیرهای محیطی / فایل .env خوانده می‌شوند)."""
import os
import re
from pathlib import Path
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent             # پوشهٔ برنامه: همهٔ مسیرهای نسبی از اینجا حساب می‌شوند، نه از پوشهٔ فعلی ترمینال
if os.getenv("NO_DOTENV") != "1":                 # تست‌ها: تنظیمات .env کاربر روی نتیجهٔ تست اثر نگذارد
    load_dotenv(HERE / ".env")


def _rel(p) -> Path:
    """مسیر نسبی => نسبت به پوشهٔ برنامه (اجرا از VS Code یا هر پوشهٔ دیگری همان داده‌ها را می‌بیند)."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else HERE / p
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# دانلود مدل‌ها از HuggingFace: روش جدید Xet از ایران/پشت VPN معمولاً قطع می‌شود (SSL EOF)؛ دانلود معمولی پایدارتر است
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
# یک پوشهٔ ثابت برای همهٔ مدل‌های HuggingFace (Whisper، bge-m3، reranker). اگر خالی باشد و پوشهٔ hf_cache کنار برنامه
# وجود داشته باشد همان استفاده می‌شود؛ وگرنه پوشهٔ پیش‌فرض ‎%USERPROFILE%\.cache\huggingface
_hfc = os.getenv("HF_CACHE_DIR", "").strip() or ("hf_cache" if (HERE / "hf_cache").is_dir() else "")
_hfc = str(_rel(_hfc)) if _hfc else ""
if _hfc:
    _p = Path(_hfc).expanduser().resolve()
    # هر دو شکل پذیرفته می‌شود: پوشهٔ HF_HOME (که زیرش hub/models--... است) یا خود پوشهٔ hub (models--... مستقیم داخلش)
    if (_p / "hub").is_dir() or not any(_p.glob("models--*")):
        os.environ["HF_HOME"] = str(_p)
        os.environ["HF_HUB_CACHE"] = str(_p / "hub")
    else:
        os.environ["HF_HOME"] = str(_p.parent if _p.name == "hub" else _p)
        os.environ["HF_HUB_CACHE"] = str(_p)
HF_HOME = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
HF_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE") or HF_HOME / "hub")
# پروکسی فقط برای دانلود مدل‌ها از HuggingFace (پورت mixed در v2rayN: http://127.0.0.1:10808)؛ Ollama و آپارات مستقیم می‌مانند
HF_PROXY = os.getenv("HF_PROXY", "").strip()
_np = os.environ.get("NO_PROXY", "")
if "localhost" not in _np:                       # درخواست به Ollama محلی هرگز از پروکسی رد نشود
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(x for x in (_np, "localhost", "127.0.0.1") if x)


class hf_proxy:
    """with config.hf_proxy(): ...  — فقط در زمان دانلود/بارگذاری مدل از HuggingFace، پروکسی HF_PROXY فعال است."""
    _keys = ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self._keys}
        if HF_PROXY:
            for k in self._keys:
                os.environ[k] = HF_PROXY
        return self

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

DATA_DIR = _rel(os.getenv("DATA_DIR", "data"))
MEDIA_DIR = DATA_DIR / "media"
FRAMES_DIR = DATA_DIR / "frames"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
QDRANT_PATH = Path(os.getenv("QDRANT_PATH")) if os.getenv("QDRANT_PATH") else DATA_DIR / "qdrant"   # بانک‌های آزمایشی: data/qdrant_exp
PROCESSED_DB = DATA_DIR / "processed.json"
DOCX_FONT = os.getenv("DOCX_FONT", "Tahoma")      # قلم خروجی Word (مثلاً B Nazanin یا Vazirmatn اگر نصب است)
CHATS_DIR = DATA_DIR / "chats"                # رونوشت ویس‌های هر چت + نشانی فایل‌ها برای پخش
for p in (MEDIA_DIR, FRAMES_DIR, TRANSCRIPT_DIR, QDRANT_PATH, CHATS_DIR):
    p.mkdir(parents=True, exist_ok=True)

# LLM — فقط هوش مصنوعی محلی (Ollama). هیچ داده‌ای به سرویس ابری فرستاده نمی‌شود.
# LLM_PROVIDER: ollama | none (none = بدون LLM: لینک‌یابی با قواعد، OCR محلی، پاسخ استخراجی)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:4b")              # مدل متنی (ollama pull gemma3:4b)
VISION_MODEL = os.getenv("VISION_MODEL", "") or LLM_MODEL   # مدل تصویری؛ gemma3 تصویر هم می‌خواند (یا qwen2.5vl:7b)
FAST_MODEL = os.getenv("FAST_MODEL", "") or LLM_MODEL      # (قدیمی) مدل سبک؛ اگر مدل‌های مرحله‌ای زیر خالی باشند همین استفاده می‌شود

# مدل جدا برای هر مرحله: کار ساده با مدل کوچک و سریع، پاسخ نهایی با مدل قوی‌تر.
# اگر مدلی روی Ollama نصب نباشد خودکار به LLM_MODEL (و در نهایت به اولین مدل نصب‌شده) برمی‌گردد.
QUERY_MODEL = os.getenv("QUERY_MODEL", "") or os.getenv("FAST_MODEL", "") or "qwen2.5:3b"   # مرحله ۶: گسترش پرسش
LINK_MODEL = os.getenv("LINK_MODEL", "") or os.getenv("FAST_MODEL", "") or "qwen2.5:3b"     # مرحله ۲: تشخیص لینک صوت/ویدیو
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "") or LLM_MODEL                                    # مرحله ۹: نوشتن پاسخ
FIX_MODEL = os.getenv("FIX_MODEL", "") or os.getenv("FAST_MODEL", "") or LLM_MODEL          # اصلاح املا/نگارش (فارسی: gemma3 بهتر است)
# عنوان و چکیدهٔ خودکار بعد از رونویسی (فایل‌هایی که اسمشان بی‌معنی است، مثل AUD-20261209-WA0003.opus)
AUTO_TITLE = os.getenv("AUTO_TITLE", "1") == "1"            # اسم بی‌معنی => عنوان کوتاه فارسی از روی متن (اسم معنی‌دار دست نمی‌خورد)
AUTO_SUMMARY = os.getenv("AUTO_SUMMARY", "1") == "1"        # چکیدهٔ یک‌خطی «بحث دربارهٔ چیست» زیر عنوان در کتابخانه
TITLE_MODEL = os.getenv("TITLE_MODEL", "") or LLM_MODEL     # مدل عنوان/چکیده (فارسی: gemma3 بهتر است)
TITLE_CHARS = int(os.getenv("TITLE_CHARS", "3000"))         # چند نویسه از ابتدای متن (به‌علاوهٔ نمونه‌ای از وسط و آخر) به LLM داده شود
# مدیریت رم (۸ تا ۱۶ گیگ): مدل‌ها به‌ترتیب بارگذاری می‌شوند.
# auto = وقتی مدل بزرگ (بیش از LOW_RAM_BIG_GB، مثلاً qwen2.5vl:7b) وارد یا خارج می‌شود، مدل قبلی از رم خارج شود
# 1 = با هر عوض‌شدن مدل، قبلی خارج شود (برای ۸ گیگ)   0 = Ollama خودش تصمیم بگیرد
LOW_RAM = os.getenv("LOW_RAM", "auto").strip().lower()
LOW_RAM_BIG_GB = float(os.getenv("LOW_RAM_BIG_GB", "4.5"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))   # طول زمینه؛ پیش‌فرض Ollama کوتاه است و متن را می‌بُرد
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))    # ثانیه (مدل محلی روی CPU کند است)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")  # مدت ماندن مدل در حافظه بعد از آخرین درخواست
ANSWER_IMAGES = int(os.getenv("ANSWER_IMAGES", "0"))      # چند فریم همراه پاسخ به مدل فرستاده شود (روی CPU بسیار کند؛ توضیح متنی فریم‌ها کافی است)
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "700"))
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0") or 0)  # اگر امتیاز ربط بهترین بخش (Reranker) کمتر بود: «در ویدیو صحبت نشد»
GROUNDING_CHECK = os.getenv("GROUNDING_CHECK", "1") == "1"  # پاسخی که از متن ویدیو نیامده رد شود
NOT_FOUND_TEXT = os.getenv("NOT_FOUND_TEXT", "در ویدیو دربارهٔ این موضوع صحبت نشده است.")
RERANK_POOL = int(os.getenv("RERANK_POOL", "30"))         # چند نامزد برتر با Reranker دقیق امتیاز بگیرند
RETRIEVE_POOL = int(os.getenv("RETRIEVE_POOL", "70"))     # جستجوی گسترده: چند نامزد اول از بانک برداری و BM25 برداشته شود
RESULTS_K = int(os.getenv("RESULTS_K", "0"))              # تعداد نتایج نمایش‌داده‌شده؛ ۰ = خودکار (سیستم از روی افت امتیاز تصمیم می‌گیرد)
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "20"))         # سقف نتایج در حالت خودکار
ANSWER_CTX = int(os.getenv("ANSWER_CTX", "8"))            # حداکثر چند بخش برای نوشتن پاسخ به LLM داده شود (حداقل ۵ اگر مرتبط باشند)
TIER_GAP = float(os.getenv("TIER_GAP", "0") or 0)           # افت ناگهانی امتیاز (بین دو نتیجهٔ پشت‌سرهم) که مرز «کاملاً مرتبط» است
MAYBE_MIN = float(os.getenv("MAYBE_MIN", "0") or 0) or None   # کمترین امتیاز «شاید مرتبط»؛ خالی/۰ = نصف MIN_RELEVANCE
CLEAN_TEXT = os.getenv("CLEAN_TEXT", "0") == "1"          # متن نتایج با LLM از نظر املا اصلاح شود (کند؛ با مدل ترانه لازم نیست)
CLEAN_MAX = int(os.getenv("CLEAN_MAX", "8"))              # حداکثر چند نتیجه اصلاح شود
TERM_BONUS = float(os.getenv("TERM_BONUS", "0.25"))        # قطعه‌ای که خودِ واژهٔ کلیدی پرسش را دارد (Ice cream / آیس کریم) بالا بیاید
CITE_CHECK = os.getenv("CITE_CHECK", "1") != "0"          # هر بیت/ادعای پاسخ در همان بخشی باشد که به آن ارجاع داده (شماره درست یا ادعا برداشته شود)
ANSWER_CACHE = os.getenv("ANSWER_CACHE", "1") != "0"      # پاسخ پرسش تکراری از حافظه (با تغییر کتابخانه، مدل یا تنظیمات باطل می‌شود)
CONTEXT_LINE = os.getenv("CONTEXT_LINE", "0") != "0"      # خط زمینهٔ هر بخش (عنوان و نام‌ها، build_ctx.py) در BM25 و بردار به کار رود
PRF = os.getenv("PRF", "0") == "1"                         # بازخورد ربط کاذب (Rocchio): واژه‌ها و بردار ۵ نتیجهٔ اول به پرسش افزوده شود؛ بی‌LLM
PRF_DOCS = int(os.getenv("PRF_DOCS", "5"))                  # چند نتیجهٔ اول «مرتبط فرضی» باشند
PRF_TERMS = int(os.getenv("PRF_TERMS", "5"))                # چند واژهٔ پرامتیاز (tf·idf) از آن‌ها به پرسش افزوده شود
PRF_BETA = float(os.getenv("PRF_BETA", "0.5"))              # Rocchio: q' = q + β·میانگین بردار اسناد مرتبط فرضی
PRF_WEIGHT = float(os.getenv("PRF_WEIGHT", "0.2"))         # وزن فهرست‌های بازخورد در ترکیب RRF (پرسش اصلی = ۱)
EXPAND_WEIGHT = float(os.getenv("EXPAND_WEIGHT", "0.35"))  # وزن نسخه‌های گسترش‌یافتهٔ LLM در برابر خودِ پرسش (=۱)؛ گسترش فقط اضافه می‌کند
VISUAL_SLOTS = int(os.getenv("VISUAL_SLOTS", "2"))         # پرسش دربارهٔ جدول/نمودار/اسلاید: چند بخش تصویری حتماً در نتایج اول بیاید
VISUAL_TABLE_KINDS = tuple(x.strip() for x in os.getenv("VISUAL_TABLE_KINDS", "table,chart,slide,image,diagram,text").split(",") if x.strip())
BM25_STEM = os.getenv("BM25_STEM", "1") != "0"                  # BM25 با ریشه‌یابی سبک فارسی (شناختن ~ شناخت)؛ 0 = فقط واژهٔ کامل
LEX_BONUS = float(os.getenv("LEX_BONUS", "0.15"))          # بدون Reranker: پاداش تطبیق واژه (BM25) روی شباهت کسینوسی
ANSWER_NEIGHBORS = int(os.getenv("ANSWER_NEIGHBORS", "1"))   # قطعهٔ قبل و بعد هر بخش هم به LLM داده شود (جمله‌های بریده کامل شوند)
NEIGHBOR_CHARS = int(os.getenv("NEIGHBOR_CHARS", "500"))     # حداکثر نویسه از هر همسایه
WHY_NEIGHBORS = int(os.getenv("WHY_NEIGHBORS", "4"))         # پرسش «چرا»: چند قطعهٔ پیش از هر بخش (دلیل معمولاً پیش از رویداد است)
WHY_CHARS = int(os.getenv("WHY_CHARS", "2400"))              # پرسش «چرا»: حداکثر نویسهٔ بافت پیشین
WHY_TWO_STAGE = os.getenv("WHY_TWO_STAGE", "0") != "0"      # ارزیابی ۱۴۰۵/۱۰/۰۳: یک‌مرحله‌ای بهتر و سریع‌تر بود (۴ از ۴)؛ پرسش «چرا»: اول دلیلِ گفته‌شده در هر بخش، بعد پاسخ از روی همین دلیل‌ها؛ 0 = خاموش
WHY_NOTES_MODEL = os.getenv("WHY_NOTES_MODEL", "").strip()   # مدل مرحلهٔ اول (خالی = همان ANSWER_MODEL)
WHY_TOP = int(os.getenv("WHY_TOP", "3"))                     # پرسش «چرا»: فقط برای این تعداد بخش اول (متن ورودی مدل زیاد بلند نشود)
SHAHNAMEH_MEANINGS = os.getenv("SHAHNAMEH_MEANINGS", "1") != "0"  # معنی نثر بیت‌ها (گنجور) کنار شعر به مدل پاسخ داده شود؛ 0 = خاموش
SHAHNAMEH_MAX_TOP = int(os.getenv("SHAHNAMEH_MAX_TOP", "2"))  # حداکثر تکهٔ متن شاهنامه (گنجور) در ۵ نتیجهٔ اول؛ 0 = بدون سقف
SCENE_CAP = int(os.getenv("SCENE_CAP", "1"))               # حداکثر توصیف صحنه در ۵ نتیجه (مگر پرسش دربارهٔ تصویر باشد)

# مدل‌ها (همه محلی؛ فقط بار اول از HuggingFace دانلود و سپس آفلاین اجرا می‌شوند)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
# EMBED_PROVIDER: hf = sentence-transformers (یک‌بار دانلود از HuggingFace) | ollama = بردار از خود Ollama (ollama pull bge-m3)
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama").strip().lower()   # پیش‌فرض Ollama: بدون دانلود از HuggingFace
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")   # bge-m3 (پیش‌فرض) | qwen3-embedding:0.6b (چندزبانه، ۶۳۹ مگ)
# دستور پرسش: بعضی مدل‌ها پرسش و سند را با پیشوند جدا می‌کنند. auto = از روی نام مدل (qwen3-embedding / mxbai / nomic / e5)
EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "auto")
EMBED_DOC_PREFIX = os.getenv("EMBED_DOC_PREFIX", "auto")
_QP = {"qwen3-embedding": "Instruct: Given a search question, retrieve transcript passages of videos and voice messages that answer it\nQuery: ",
       "mxbai-embed": "Represent this sentence for searching relevant passages: ", "nomic-embed": "search_query: ", "e5": "query: "}
_DP = {"nomic-embed": "search_document: ", "e5": "passage: "}


def _prefix(table: dict, val: str) -> str:
    if val.strip().lower() != "auto":
        return val.replace("\\n", "\n")
    m = OLLAMA_EMBED_MODEL.lower() if EMBED_PROVIDER == "ollama" else EMBED_MODEL.lower()
    return next((v for k, v in table.items() if k in m), "")
# Reranker محلی (CrossEncoder از HuggingFace). خالی یا none = بدون Reranker: امتیاز ربط = شباهت کسینوسی برداری
RERANK_MODEL = os.getenv("RERANK_MODEL", "none")          # پیش‌فرض خاموش (۲.۳ گیگ دانلود از HuggingFace)؛ دقیق‌تر: BAAI/bge-reranker-v2-m3
RERANK_ENABLED = RERANK_MODEL.strip().lower() not in ("", "none", "0", "off")
# امتیاز Reranker احتمال ۰ تا ۱ است ولی شباهت کسینوسی bge-m3 فشرده‌تر (معمولاً ۰.۳ تا ۰.۸)؛ پیش‌فرض‌ها متناسب با همان
MIN_RELEVANCE = MIN_RELEVANCE or (0.2 if RERANK_ENABLED else 0.45)
# دروازهٔ «پیدا نشد» در حالت ترکیبی: اگر بیشترین شباهت کسینوسی پرسش با بخش‌ها کمتر از این بود، مدل پاسخ اجرا نمی‌شود.
# روی bge-m3 پرسش‌های منفی ۰٫۳۷ تا ۰٫۵۵ و پرسش‌های واقعی ۰٫۴۶ به بالا بودند (data/eval). ۰ = خاموش
MIN_DENSE_SIM = float(os.getenv("MIN_DENSE_SIM", "0.45") or 0)
CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", "2.5"))   # برآورد محتاطانه برای فارسی (اندازه‌گیری روی Dorna2: حدود ۲٫۸)
TIER_GAP = TIER_GAP or (0.12 if RERANK_ENABLED else 0.05)
# رونویسی محلی با faster-whisper. پیش‌فرض: مدل فارسی «ترانه» (Taraneh، Whisper آموزش‌دیده روی ۱۵۶۰ ساعت گفتار فارسی)
# taraneh-base (سریع) | taraneh-medium (پیشنهادی) | taraneh-large (دقیق‌ترین؛ روی GPU دو گیگی جا نمی‌شود) | small | large-v3-turbo | مسیر پوشه
# مدل ترانه یک‌بار باید ساخته شود:  python convert_taraneh.py medium   (به پوشهٔ TARANEH_DIR)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "taraneh-medium")
if WHISPER_MODEL.strip().lower() in ("turbo", "large-turbo", "large-v3turbo"):
    WHISPER_MODEL = "large-v3-turbo"
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "")           # fa | en | خالی = تشخیص خودکار (مدل ترانه همیشه فارسی)
WHISPER_PROMPT = os.getenv("WHISPER_PROMPT", "")               # اصطلاحات تخصصی ویدیو برای بهبود دقت
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto").strip().lower()   # auto = کارت گرافیک اگر کار کند، وگرنه CPU | cpu | cuda
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")     # int8 (روی GPU خودکار int8_float16 می‌شود: کمترین حافظهٔ گرافیک)
WHISPER_BEAM = int(os.getenv("WHISPER_BEAM", "1"))         # ۱ = سریع‌ترین (حدود ۲ برابر سریع‌تر از ۵)؛ برای دقت بیشتر ۵
WHISPER_BATCH = int(os.getenv("WHISPER_BATCH", "8"))       # رونویسی دسته‌ای موازی (۰ = خاموش)
# تنظیمات مدل ترانه (برای ویدیو و ویس): صدا با VAD در مرز سکوت به تکه‌های حداکثر TARANEH_CHUNK_SEC ثانیه بریده می‌شود
# (ترانه بدون زمان‌بندی آموزش دیده و هر بار فقط ۳۰ ثانیه می‌شنود) و چند تکه با هم رونویسی می‌شوند
TARANEH_DIR = _rel(os.getenv("TARANEH_DIR", "models/taraneh"))
TARANEH_CHUNK_SEC = int(os.getenv("TARANEH_CHUNK_SEC", "20"))
TARANEH_BATCH = int(os.getenv("TARANEH_BATCH", "4"))       # روی GPU دو گیگی ۴ امن است؛ کمبود حافظه => ۲
TARANEH_BEAM = int(os.getenv("TARANEH_BEAM", "1"))         # خود ترانه با beam=1 ارزیابی شده
TARANEH_REPOS = {"taraneh-base": "areffarhadi/Taraneh-WBase", "taraneh-medium": "areffarhadi/Taraneh-WMedium",
                 "taraneh-large": "areffarhadi/Taraneh-WLarge"}


def is_taraneh(name: str) -> bool:
    n = str(name).strip().lower()
    return n in TARANEH_REPOS or "taraneh" in Path(n).name


def taraneh_dir(name: str) -> Path:
    """پوشهٔ مدل تبدیل‌شده (CTranslate2) ترانه، مثلاً models/taraneh/taraneh-medium"""
    n = str(name).strip().lower()
    return (TARANEH_DIR / n).resolve() if n in TARANEH_REPOS else Path(name).expanduser().resolve()


YTDLP_PROXY = os.getenv("YTDLP_PROXY", "")                # مثلاً http://127.0.0.1:10808 (پروکسی VPN برای یوتیوب/اینستاگرام)
# سایت‌های ایرانی همیشه مستقیم و بدون پروکسی/VPN (آپارات به IP خارجی کند است یا جواب نمی‌دهد)
DIRECT_HOSTS = [h.strip().lower() for h in os.getenv("DIRECT_HOSTS", "aparat.com,aparat.cloud,.ir").split(",") if h.strip()]
YTDLP_COOKIES_BROWSER = os.getenv("YTDLP_COOKIES_BROWSER", "")   # firefox | chrome | edge (برای اینستاگرام و یوتیوب)
YTDLP_COOKIES_FILE = os.getenv("YTDLP_COOKIES_FILE", "")         # یا مسیر فایل cookies.txt

# بانک برداری: هر مدل embedding بانک (collection) خودش را دارد، چون بردار دو مدل قابل مقایسه نیست
# (حتی با اندازهٔ یکسان: bge-m3 و qwen3-embedding:0.6b هر دو ۱۰۲۴ بعدی‌اند). bge-m3 همان بانک قبلی «media_rag» است.
# بعد از عوض‌کردن مدل یک‌بار:  python reindex.py   (بردارها از متن ذخیره‌شده دوباره ساخته می‌شوند؛ رونویسی دوباره لازم نیست)
def embed_id() -> str:
    return f"ollama:{OLLAMA_EMBED_MODEL}" if EMBED_PROVIDER == "ollama" else f"hf:{EMBED_MODEL}"


def collection_for(eid: str) -> str:
    if re.search(r"bge-m3", eid, re.I):
        return "media_rag"
    return "media_rag__" + re.sub(r"[^a-z0-9]+", "-", eid.lower()).strip("-")


COLLECTION = os.getenv("COLLECTION", "").strip() or collection_for(embed_id())

# واژه‌های انگلیسیِ فارسی‌نوشته: ترانه «ice cream» را «آیس کریم» می‌نویسد. موقع ایندکس، LLM این واژه‌ها را پیدا می‌کند
# و «آیس کریم = ice cream = بستنی» کنار قطعه ذخیره می‌شود (متن اصلی دست نمی‌خورد) تا جستجو با هر سه شکل پیدا کند.
VOCAB_ALIASES = os.getenv("VOCAB_ALIASES", "0") == "1"            # برای گفتار ویدیو/صوت؛ پیش‌فرض خاموش (کتابخانهٔ فارسی شاهنامه واژهٔ انگلیسی ندارد و هر بخش یک درخواست LLM می‌خواست). ویدیوی فارسی-انگلیسی: VOCAB_ALIASES=1
VOCAB_ALIASES_VOICE = os.getenv("VOCAB_ALIASES_VOICE", "0") == "1"  # برای ویس‌های چت (تعدادشان زیاد است؛ پیش‌فرض خاموش)
VOCAB_VISUAL = os.getenv("VOCAB_VISUAL", "1") == "1"              # واژه‌های انگلیسی تصویر/فریم با ترجمهٔ فارسی (Ice cream = بستنی)
LINK_FINDER = os.getenv("LINK_FINDER", "llm").strip().lower()   # llm: ریجکس + LLM انتخاب می‌کند | regex: فقط ریجکس (سریع، بدون LLM)
VOCAB_VERIFY = os.getenv("VOCAB_VERIFY", "0") == "1"              # بررسی دوم با LLM و جملهٔ اطراف؛ خاموش: مدل‌های ۳-۴B قابل اعتماد نبودند (liquid را فارسی گرفتند). به‌جایش دکمهٔ «×»
VOCAB_CROSS = os.getenv("VOCAB_CROSS", "1") == "1"                # واژهٔ تصویر (insect) که در گفتار همان ویدیو آمده (اینسکت) => بدون LLM
VOCAB_BATCH = int(os.getenv("VOCAB_BATCH", "6"))                   # چند قطعه در هر درخواست LLM

# تحلیل تصویری ویدیو
FRAME_SAMPLE_SEC = 2          # هر چند ثانیه یک فریم بررسی شود
FRAME_MIN_DIFF = 0.04         # حداقل تغییر تصویر برای نگه‌داشتن فریم جدید (۰ تا ۱)
MAX_FRAMES_PER_VIDEO = int(os.getenv("MAX_FRAMES_PER_VIDEO", "24"))   # سقف فریم‌های ارسالی به مدل تصویری محلی
VISUAL_DEDUP = os.getenv("VISUAL_DEDUP", "1") == "1"               # حذف فریم‌های تکراری (همان نمودار چند بار) پیش از مدل تصویری
VISUAL_DEDUP_DIFF = float(os.getenv("VISUAL_DEDUP_DIFF", str(FRAME_MIN_DIFF)))
VISUAL_SEC_PER_FRAME = float(os.getenv("VISUAL_SEC_PER_FRAME", "20"))  # حدود هر چند ثانیه ویدیو یک فریم به مدل تصویری (سقف: MAX_FRAMES_PER_VIDEO)
VISION_WORKERS = int(os.getenv("VISION_WORKERS", "1"))                  # Ollama درخواست‌ها را معمولاً یکی‌یکی اجرا می‌کند
FRAME_MODE = os.getenv("FRAME_MODE", "all")                # all: توصیف همه فریم‌ها | informative: فقط جدول/اسلاید
TRANSCRIPT_FIX = os.getenv("TRANSCRIPT_FIX", "0") == "1"      # اصلاح املایی رونوشت با LLM (کند؛ در سایت قابل روشن‌کردن)

# عکس و جدولِ صفحه‌های وب، فایل‌های عکس و PDF (doc_visuals.py)
PAGE_VISUALS = os.getenv("PAGE_VISUALS", "1") == "1"            # جدول‌ها و عکس‌های صفحه‌های خزیده‌شده هم ایندکس شوند
PAGE_DOCS = os.getenv("PAGE_DOCS", "1") == "1"                  # فایل‌های PDF لینک‌شده در صفحه‌ها هم پردازش شوند
MAX_PAGE_TABLES = int(os.getenv("MAX_PAGE_TABLES", "10"))
MAX_PAGE_IMAGES = int(os.getenv("MAX_PAGE_IMAGES", "5"))        # هر عکس روی CPU چند ده ثانیه زمان مدل تصویری می‌گیرد
MAX_PAGE_DOCS = int(os.getenv("MAX_PAGE_DOCS", "5"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "60"))
MAX_PDF_IMAGES = int(os.getenv("MAX_PDF_IMAGES", "15"))         # سقف عکس‌های یک PDF که به مدل تصویری داده می‌شود
MIN_IMAGE_PX = int(os.getenv("MIN_IMAGE_PX", "150"))            # عکس کوچک‌تر (آیکون/دکمه) نادیده گرفته می‌شود
KEEP_MEDIA = False            # بعد از پردازش فایل دانلودشده پاک شود

# جستجو در ویس‌های یک چت خصوصی (خروجی Telegram Desktop)
TIMEZONE = os.getenv("TIMEZONE", "Asia/Tehran")             # تاریخ و ساعت ویس‌ها به وقت ایران نمایش داده می‌شود
VOICE_NOT_FOUND_TEXT = os.getenv("VOICE_NOT_FOUND_TEXT", "در ویس‌های این چت دربارهٔ این موضوع صحبت نشده است.")
CHAT_MEDIA_TYPES = [t.strip() for t in os.getenv("CHAT_MEDIA_TYPES", "voice_message,video_message").split(",") if t.strip()]
VOICE_CHUNK_CHARS = int(os.getenv("VOICE_CHUNK_CHARS", "350"))   # ویس‌ها کوتاه‌اند: قطعه‌های کوچک‌تر تا ثانیهٔ دقیق پیدا شود
# رونویسی ویس‌ها: ویس کوتاه است، پس مدل دقیق‌تر هزینهٔ کمی دارد. small + تشخیص خودکار زبان روی ویس فارسی متن نامفهوم می‌دهد.
VOICE_WHISPER_MODEL = os.getenv("VOICE_WHISPER_MODEL", "taraneh-medium")   # taraneh-medium | taraneh-base | large-v3-turbo | ...
VOICE_LANGUAGE = os.getenv("VOICE_LANGUAGE", "fa")           # زبان ویس‌ها (خالی = تشخیص خودکار؛ روی ویس کوتاه اشتباه می‌کند)
VOICE_BEAM = int(os.getenv("VOICE_BEAM", "5"))               # جست‌وجوی پرتو: ۵ دقیق‌تر از ۱
VOICE_PROMPT = os.getenv("VOICE_PROMPT", "سلام، این یک پیام صوتی فارسی و محاوره‌ای است.")   # جهت‌دادن به خط و سبک فارسی
VOICE_FIX = os.getenv("VOICE_FIX", "0") == "1"               # اصلاح غلط املایی رونوشت ویس‌ها با LLM (در سایت هم قابل انتخاب)

EXPORTS_DIR = DATA_DIR / "exports"             # (قدیمی) ویس‌هایی که برنامه خودش دانلود کرده بود؛ با حذف چت پاک می‌شوند


# ---------- نام‌ها با GLiNER2 (اختیاری): شخصیت‌ها و جاهای هر قطعه، برای نمایش، فیلتر و امتیاز اضافه ----------
ENTITIES = os.getenv("ENTITIES", "0") == "1"                  # ۱ = هنگام ایندکس نام‌ها استخراج شوند (python entities.py برای قطعه‌های قبلی)
ENTITY_MODEL = os.getenv("ENTITY_MODEL", "fastino/gliner2.5-multi-v1")   # چندزبانه، ۲۸۷ میلیون پارامتر، Apache-2.0، روی CPU
ENTITY_LABELS = [x.strip() for x in os.getenv("ENTITY_LABELS", "person,location,work").split(",") if x.strip()]
ENTITY_THRESHOLD = float(os.getenv("ENTITY_THRESHOLD", "0.5"))
ENTITY_BATCH = int(os.getenv("ENTITY_BATCH", "8"))
ENTITY_BONUS = float(os.getenv("ENTITY_BONUS", "0.1"))       # بخشی که نامِ آمده در پرسش (رستم) را دارد کمی بالاتر بیاید
ENTITY_AUTO = os.getenv("ENTITY_AUTO", "1") != "0"           # نام آمده در پرسش (سیاوش) خودکار فیلتر شود؛ 0 = خاموش
ENTITY_AUTO_GLINER = os.getenv("ENTITY_AUTO_GLINER", "1") != "0"   # تشخیص نام پرسش با GLiNER2 (به‌علاوهٔ فهرست نام‌های کتابخانه)؛ 0 = فقط فهرست
ENTITY_AUTO_MIN = int(os.getenv("ENTITY_AUTO_MIN", "3"))     # نام باید دست‌کم در این تعداد قطعه آمده باشد تا فیلتر شود
ENTITY_AUTO_MIN_HITS = int(os.getenv("ENTITY_AUTO_MIN_HITS", "5"))   # کمتر از این تعداد قطعهٔ فیلترشده: فیلتر سست‌تر یا بی‌فیلتر
ENTITY_AUTO_SCOPE = os.getenv("ENTITY_AUTO_SCOPE", "source").strip().lower()   # source = فقط گفتارها/داستان‌ها/کتابی که از آن نام گفته‌اند (همهٔ بخش‌هایشان)؛ chunk = فقط بخش‌هایی که خود نام را دارند
ENTITY_AUTO_SRC_MIN = int(os.getenv("ENTITY_AUTO_SRC_MIN", "2"))   # منبعی که نام دست‌کم در این تعداد بخشش آمده (یک اشارهٔ گذرا حساب نمی‌شود)
ENTITY_SKIP_EXPAND = os.getenv("ENTITY_SKIP_EXPAND", "1") != "0"     # «گسترش خودکار»: نام فیلتر شد و پرسش کامل است => بدون گسترش LLM
ENTITY_SKIP_EXPAND_WORDS = int(os.getenv("ENTITY_SKIP_EXPAND_WORDS", "4"))
EXPAND_SHORT_WORDS = int(os.getenv("EXPAND_SHORT_WORDS", "3"))  # «گسترش خودکار»: پرسش بی‌نام با این تعداد واژه یا کمتر => گسترش با LLM

# ---------- دست‌نوشتهٔ فارسی (عکس/اسکن) ----------
HANDWRITING_OCR = os.getenv("HANDWRITING_OCR", "auto").strip().lower()   # auto = Bina اگر نصب است وگرنه مدل تصویری | bina | vision | off
BINA_DIR = str(_rel(os.getenv("BINA_DIR", "").strip())) if os.getenv("BINA_DIR", "").strip() else ""                  # پوشهٔ Bina-0.4-Rizeh (rizeh.py داخلش)
BINA_PYTHON = str(_rel(os.getenv("BINA_PYTHON", "").strip())) if os.getenv("BINA_PYTHON", "").strip() else ""            # python.exe یک venv جدا با Python 3.10-3.12
BINA_DEVICE = os.getenv("BINA_DEVICE", "cpu").strip().lower()  # cpu | cuda
BINA_INPUT_TYPE = os.getenv("BINA_INPUT_TYPE", "auto").strip().lower()   # auto | page | crop
BINA_TIMEOUT = int(os.getenv("BINA_TIMEOUT", "3600"))
HANDWRITING_DPI = int(os.getenv("HANDWRITING_DPI", "200"))
HANDWRITING_MAX_PAGES = int(os.getenv("HANDWRITING_MAX_PAGES", "2000"))   # کتاب اسکن‌شده: همهٔ صفحه‌ها (MAX_PDF_PAGES=60 فقط برای PDF معمولی)
HANDWRITING_BATCH = int(os.getenv("HANDWRITING_BATCH", "25"))  # چند صفحه در هر اجرای Bina (گزارش پیشرفت، و فرمان کوتاه برای ویندوز)     # رزولوشن تبدیل صفحهٔ PDF دست‌نویس به عکس


# ---------- مدل‌های HuggingFace روی دیسک: اگر همه هستند، بدون اینترنت (و بدون VPN) کار کن ----------
WHISPER_REPOS = {"tiny": "Systran/faster-whisper-tiny", "base": "Systran/faster-whisper-base",
                 "small": "Systran/faster-whisper-small", "medium": "Systran/faster-whisper-medium",
                 "large-v2": "Systran/faster-whisper-large-v2", "large-v3": "Systran/faster-whisper-large-v3",
                 "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"}
_WEIGHTS = ("model.bin", "model.safetensors", "pytorch_model.bin")


def whisper_repo(name: str) -> str:
    """نام مدل => مخزن HuggingFace، یا برای ترانه پوشهٔ محلی مدل تبدیل‌شده."""
    if is_taraneh(name):
        return str(taraneh_dir(name))
    return WHISPER_REPOS.get(name, name)


def hf_cached(repo: str) -> bool:
    """آیا مدل کامل (با فایل وزن‌ها) روی دیسک هست؟ فقط با نگاه به پوشه، بدون اینترنت."""
    p = Path(repo).expanduser()
    if p.is_dir():
        return any((p / w).is_file() for w in _WEIGHTS)
    snaps = HF_HUB_CACHE / f"models--{repo.replace('/', '--')}" / "snapshots"
    try:
        return any((d / w).is_file() for d in snaps.iterdir() for w in _WEIGHTS) or \
            any(f.suffix == ".safetensors" and f.is_file() for d in snaps.iterdir() for f in d.iterdir())   # GLiNER2 و ...
    except OSError:
        return False


def needed_hf_models() -> list[tuple[str, str]]:
    """(کاربرد، مخزن) همهٔ مدل‌های HuggingFace که تنظیمات فعلی لازم دارد."""
    out = [("رونویسی ویس‌ها", whisper_repo(VOICE_WHISPER_MODEL)), ("رونویسی ویدیو", whisper_repo(WHISPER_MODEL))]
    if EMBED_PROVIDER == "hf":
        out.append(("ساخت بردار", EMBED_MODEL))
    if RERANK_ENABLED:
        out.append(("رتبه‌بندی دقیق", RERANK_MODEL))
    if ENTITIES:
        out.append(("استخراج نام‌ها", ENTITY_MODEL))
    seen, res = set(), []
    for label, repo in out:
        if repo not in seen:
            seen.add(repo)
            res.append((label, repo))
    return res


# HF_OFFLINE: auto = اگر همهٔ مدل‌های لازم روی دیسک باشند هیچ اتصالی به HuggingFace برقرار نمی‌شود | 1 = همیشه آفلاین | 0 = همیشه آنلاین
HF_OFFLINE = os.getenv("HF_OFFLINE", "auto").strip().lower()
# مدل Whisper ویدیو اگر روی دیسک نباشد مانع آفلاین‌شدن نمی‌شود: در آن صورت مدل ویس (که روی دیسک است) جایش استفاده می‌شود
_must = [r for label, r in needed_hf_models() if label != "رونویسی ویدیو"]
if HF_OFFLINE == "1" or (HF_OFFLINE == "auto" and _must and all(hf_cached(r) for r in _must)):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HF_IS_OFFLINE = os.environ.get("HF_HUB_OFFLINE") == "1"
