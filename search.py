"""مراحل ۶ تا ۹: گسترش پرسش، بردارسازی، جست‌وجوی ترکیبی (Dense + BM25 + RRF)، Reranker و تولید پاسخ با LLM."""
import math
import re

from rank_bm25 import BM25Okapi

import config
import indexer
import llm
import tolerant
import vocab
from textutils import normalize, tokenize, fmt_time, timestamp_link, stem_tokens

SEARCH_VERSION = "1405-09-19 (v4.15: نام شخصیت‌ها و جاها با GLiNER2 (فیلتر و امتیاز)، دست‌نوشتهٔ فارسی با Bina؛ v4.14: ردِ انگلیسی => «صحبت نشده»، پاسخ غیرفارسی به پرسش فارسی یک بار دوباره به فارسی؛ v4.13: پرسش اصلی همیشه وزن اول در گسترش، گسترش کوتاه‌تر و ذخیره‌شده، جای ثابت برای جدول/اسلاید، پاسخ کوتاه بدون نام گوینده؛ v4.12: حذف واژه‌های ساختگی «کنید = wikipedia»، حذف فریم تکراری؛ v4.11: دانلود آپارات با API؛ v4.10: آزمون سرتاسری e2e_check.py)"   # در صفحهٔ سایت و هنگام روشن‌شدن سرور چاپ می‌شود
_bm25 = {"n": -1, "model": None, "docs": [], "kgram": None}
_reranker = None


# ---------- مرحله ۶: توسعهٔ پرسش ----------
EXPAND_PROMPT = """Search question: "{q}"
Produce JSON (short values; return ONLY JSON) to help search Persian/English video transcripts:
{{"rewritten": "clearer question, same language",
  "translation": "question in the other language (fa<->en)",
  "hypothetical_answer": "1-2 sentence plausible answer, same language",
  "key_terms": ["1-3 key words in English AND Persian, e.g. ice cream, بستنی, آیس کریم (no generic words)"],
  "persian_spelling": "English words of the question written in Persian letters as pronounced (ice cream -> آیس کریم), else empty",
  "asks_about_visuals": true only if asking what is SHOWN on screen, else false}}"""


_VIS_CUE = re.compile(r"(صحنه|تصویر|عکس|شخصیت|کارتون|فریم|نمایش داده|روی صفحه|scene|on screen|appear|character|picture|image|frame)", re.I)


_LETTER_FA = {"a": "ای", "b": "بی", "c": "سی", "d": "دی", "e": "ای", "f": "اف", "g": "جی", "h": "ایچ", "i": "آی", "j": "جی",
              "k": "کی", "l": "ال", "m": "ام", "n": "ان", "o": "او", "p": "پی", "q": "کیو", "r": "آر", "s": "اس", "t": "تی",
              "u": "یو", "v": "وی", "w": "دابلیو", "x": "اکس", "y": "وای", "z": "زد"}


def spelled_variants(q: str) -> list[str]:
    """گوینده فارسی‌زبان حروف را نام می‌برد («دابلیو ایچ») و رونویسی همان را می‌نویسد؛ پس th را به «تی ایچ» هم برمی‌گردانیم.
    فقط خوشه‌های بدون واکه (th, wh, sh) و مخفف‌های حروف بزرگ (GPT)."""
    toks = {t for t in re.findall(r"(?<![A-Za-z])[A-Za-z]{2,4}(?![A-Za-z])", q)
            if t.isupper() or not re.search(r"[aeiouy]", t.lower())}
    if not toks:
        return []
    outs = []
    for h in ("ایچ", "اچ"):
        new = q
        for t in toks:
            names = " ".join(h if c == "h" else _LETTER_FA[c] for c in t.lower())
            new = re.sub(rf"(?<![A-Za-z]){t}(?![A-Za-z])", names, new, flags=re.I)
        if new not in outs:
            outs.append(new)
    return outs


_last_hypo = {"text": "", "terms": []}     # «پاسخ فرضی» که LLM ساخته: برای پیدا کردن نامزدها مفید است ولی در امتیاز نهایی حساب نمی‌شود


_exp_cache: dict = {}                      # گسترش پرسش هر پرسش فقط یک بار از LLM (پرسش تکراری = بدون معطلی)


def _expand(q: str):
    key = (normalize(q), config.QUERY_MODEL)
    if key in _exp_cache:
        out, flag, hypo = _exp_cache[key]
        _last_hypo.update(text=hypo["text"], terms=list(hypo["terms"]))
        return list(out), flag
    out, flag = _expand_llm(q)
    if len(out) > 1:                                     # خطای LLM ذخیره نشود
        if len(_exp_cache) > 256:
            _exp_cache.pop(next(iter(_exp_cache)))
        _exp_cache[key] = (list(out), flag, {"text": _last_hypo["text"], "terms": list(_last_hypo["terms"])})
    return out, flag


def _expand_llm(q: str):
    flag = False
    try:
        d = llm.parse_json(llm.chat(EXPAND_PROMPT.format(q=q), max_tokens=220, model=config.QUERY_MODEL))
        flag = bool(d.get("asks_about_visuals"))
        qs = [q, d.get("rewritten", ""), d.get("translation", ""), str(d.get("persian_spelling") or ""),
              d.get("hypothetical_answer", "")]
        _last_hypo["text"] = (d.get("hypothetical_answer") or "").strip()
        kt = d.get("key_terms") or []
        kt = [kt] if isinstance(kt, str) else kt
        terms = [str(x).strip() for x in kt if isinstance(x, (str, int)) and 2 <= len(str(x).strip()) <= 40]
        ps = str(d.get("persian_spelling") or "").strip()
        _last_hypo["terms"] = terms + ([ps] if ps and len(ps) <= 40 else [])
    except Exception as e:
        print(f"[expand] {e}")
        qs = [q]
        _last_hypo["text"], _last_hypo["terms"] = "", []
    out = []
    for x in qs:
        if x and x.strip() and x not in out:
            out.append(x.strip())
    return out, flag


def expand_query(q: str) -> list[str]:
    return _expand(q)[0]


# ---------- بازیابی ----------
def _bm25_toks(toks: list[str]) -> list[str]:
    """BM25_STEM: واژه‌ها + ریشهٔ فارسی‌شان (شناختن ~ شناخت)؛ هم برای اسناد و هم برای پرسش."""
    return stem_tokens(toks) if config.BM25_STEM else toks


def _all_docs():
    c = indexer.client()
    n = c.count(config.COLLECTION).count
    if _bm25["n"] != n:
        docs, off = [], None
        while True:
            pts, off = c.scroll(config.COLLECTION, limit=256, offset=off, with_payload=True)
            docs += [{"id": str(p.id), "payload": p.payload} for p in pts]
            if off is None:
                break
        toks = [tokenize(vocab.index_text(d["payload"]["text"], d["payload"].get("extra") or {})) or ["_"] for d in docs]
        _bm25.update(n=n, docs=docs, model=BM25Okapi([_bm25_toks(x) for x in toks]), kgram=tolerant.KGramIndex(toks))   # لکچر ۳: واژه‌نامه + k-gram
    return _bm25


def _payload_ok(p: dict, sources=None, filters=None) -> bool:
    """همان شرط‌های فیلتر Qdrant، برای BM25 (که بیرون از Qdrant اجرا می‌شود)."""
    if sources and p.get("source_url") not in sources:
        return False
    if filters:
        ex = p.get("extra") or {}
        t = ex.get("sent_unix")
        if filters.get("date_from") is not None and (t is None or t < filters["date_from"]):
            return False
        if filters.get("date_to") is not None and (t is None or t > filters["date_to"]):
            return False
        if filters.get("sender") and ex.get("sender") != filters["sender"]:
            return False
        if filters.get("visual_kinds") and p.get("visual_kind") not in filters["visual_kinds"]:
            return False
        if filters.get("entities") and not set(filters["entities"]) & set(ex.get("entity_names") or []):
            return False
    return True


def _qdrant_filter(sources=None, filters=None):
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
    must = []
    if sources:
        must.append(FieldCondition(key="source_url", match=MatchAny(any=list(sources))))
    if filters:
        if filters.get("date_from") is not None or filters.get("date_to") is not None:
            from qdrant_client.models import Range
            must.append(FieldCondition(key="extra.sent_unix", range=Range(gte=filters.get("date_from"), lte=filters.get("date_to"))))
        if filters.get("sender"):
            must.append(FieldCondition(key="extra.sender", match=MatchValue(value=filters["sender"])))
        if filters.get("visual_kinds"):
            must.append(FieldCondition(key="visual_kind", match=MatchAny(any=list(filters["visual_kinds"]))))
        if filters.get("entities"):                    # نام شخصیت/جا (GLiNER2): قطعه‌ای که دست‌کم یکی از این نام‌ها را دارد
            must.append(FieldCondition(key="extra.entity_names", match=MatchAny(any=list(filters["entities"]))))
    return Filter(must=must) if must else None


def _dense(query: str, k: int, sources=None, filters=None) -> list[dict]:
    v = indexer.embed_query(query).tolist()
    flt = _qdrant_filter(sources, filters)
    res = indexer.client().query_points(config.COLLECTION, query=v, limit=k, with_payload=True, query_filter=flt).points
    return [{"id": str(r.id), "payload": r.payload, "score": r.score} for r in res]


def _sparse(query: str, k: int, sources=None, filters=None) -> list[dict]:
    b = _all_docs()
    scores = b["model"].get_scores(_bm25_toks(tokenize(query)))
    if sources or filters:
        allowed = set(sources) if sources else None
        scores = [s if _payload_ok(d["payload"], allowed, filters) else 0 for s, d in zip(scores, b["docs"])]
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{**b["docs"][i], "score": float(scores[i])} for i in top if scores[i] > 0]


def _rrf(lists: list[list[dict]], k: int = 60, weights: list[float] | None = None) -> list[dict]:
    fused, meta = {}, {}
    for j, lst in enumerate(lists):
        w = weights[j] if weights else 1.0
        for rank, h in enumerate(lst):
            fused[h["id"]] = fused.get(h["id"], 0) + w / (k + rank + 1)
            meta.setdefault(h["id"], h)
    ranked = sorted(fused, key=lambda i: -fused[i])
    mx = fused[ranked[0]] if ranked else 1
    return [{**meta[i], "score": fused[i] / mx} for i in ranked]


def _get_reranker():
    global _reranker
    if not config.RERANK_ENABLED:
        return None
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = indexer.config_load(CrossEncoder, config.RERANK_MODEL, "رتبه‌بندی دقیق (reranker)", max_length=512)
    return _reranker


def warmup():
    """بارگذاری embedding و reranker هنگام روشن‌شدن سرور، تا اولین پردازش/پرسش معطل بارگذاری نماند."""
    indexer.embed(["warmup"])
    _get_reranker()


_STOP = set("""چی چیه چه چرا کجا کجاست کی کیه چطور چطوری چگونه چند چندم است هست نیست بود شد میشه می‌شه میشود می‌شود میگه گفت گفته
به در از که را رو و یا با برای این اون آن یه یک های ها هم تو توی روی بر تا اگر پس دیگه شده کرد کنه کن کردن داره دارد
what is are was the a an in of to on for how why where when who which does do did say said english mean meaning""".split())


def highlight_terms(query: str, key_terms: list[str] | None = None) -> list[str]:
    """واژه‌هایی که در متن نتایج پررنگ می‌شوند: واژه‌های محتوایی پرسش + واژه‌های کلیدی دوزبانهٔ گسترش پرسش."""
    out = [t for t in tokenize(query) if len(t) >= 2 and t not in _STOP and not t.isdigit()]
    for t in key_terms or []:
        t = str(t).strip()
        if t and t.lower() not in _STOP and t not in out:
            out.append(t)
    return out[:12]


def _term_hit(terms: list[str], p: dict) -> bool:
    """یکی از واژه‌های کلیدی پرسش (کامل، با مرز واژه) در متن قطعه یا خط واژه‌هایش هست؟"""
    if not terms:
        return False
    toks = tokenize(vocab.index_text(p.get("text", ""), p.get("extra") or {}))
    joined = " " + " ".join(toks) + " "
    for t in terms:
        tt = tokenize(t)
        if tt and f" {' '.join(tt)} " in joined:
            return True
    return False


def _entity_bonus(query: str, p: dict) -> float:
    """نامی که GLiNER2 در این قطعه پیدا کرده (رستم) در پرسش هم آمده است => امتیاز اضافهٔ کوچک ENTITY_BONUS."""
    if not config.ENTITY_BONUS or not (p.get("extra") or {}).get("entity_names"):
        return 0.0
    import entities
    return config.ENTITY_BONUS if entities.query_hit(normalize(query), p) else 0.0


def _rerank(query: str, hits: list[dict], cosine: dict | None = None, lexical: dict | None = None,
            terms: list[str] | None = None) -> list[dict]:
    rr = _get_reranker()
    if rr is None:
        # بدون Reranker: امتیاز ربط = شباهت کسینوسی با خود پرسش (و بازنویسی/ترجمه‌اش، نه «پاسخ فرضی» LLM)
        # + پاداش واژگانی BM25 (LEX_BONUS). قبلاً فقط کسینوسی بود و نتیجه‌های خوب BM25 پایین می‌افتادند.
        cosine, lexical = cosine or {}, lexical or {}
        for h in hits:
            h["raw"] = (max(0.0, float(cosine.get(h["id"], 0.0))) + config.LEX_BONUS * lexical.get(h["id"], 0.0)
                        + (config.TERM_BONUS if _term_hit(terms or [], h["payload"]) else 0.0) + _entity_bonus(query, h["payload"]))
            h["score"] = min(1.0, h["raw"])
        # ترتیب با امتیاز بریده‌نشده: وقتی پاداش‌ها چند نتیجه را به ۱٫۰ می‌رسانند، ترتیبشان تصادفی نشود
        return sorted(hits, key=lambda h: (-h["score"], -h["raw"]))
    s = rr.predict([(query, h["payload"]["text"]) for h in hits])
    vals = [float(x) for x in s]
    if min(vals) < 0 or max(vals) > 1:                       # لاجیت خام => سیگموید؛ اگر مدل خودش احتمال داده، دوباره سیگموید نزن
        vals = [1 / (1 + math.exp(-x)) for x in vals]
    for h, x in zip(hits, vals):
        h["raw"] = x + (config.TERM_BONUS if _term_hit(terms or [], h["payload"]) else 0.0) + _entity_bonus(query, h["payload"])
        h["score"] = min(1.0, h["raw"])                                                         # احتمال ربط ۰ تا ۱
    return sorted(hits, key=lambda h: (-h["score"], -h["raw"]))


def _orig_first(hits: list[dict], orig_ids: set) -> list[dict]:
    """گسترش پرسش فقط «اضافه» می‌کند: سندی که خودِ پرسش اصلی پیدا کرده هرگز زیر سندی نمی‌رود که فقط
    نسخه‌های گسترش‌یافته (LLM) پیدا کرده‌اند. امتیاز سندهای فقط-گسترش هم از کمترین امتیاز سندهای اصلی بیشتر نمی‌شود."""
    a = [h for h in hits if h["id"] in orig_ids]
    b = [h for h in hits if h["id"] not in orig_ids]
    if a and b:
        floor = min(h["score"] for h in a)
        for h in b:
            h["score"] = min(h["score"], floor * 0.999)
    return a + b


_VIS_TABLE = re.compile(r"(جدول|نمودار|اسلاید|تصویر|عکس|صفحه|فرمول|table|chart|graph|slide|diagram|formula|figure|screen)", re.I)


def _visual_slots(query: str, mode: str, pool: int, sources=None, filters=None) -> list[dict]:
    """پرسش دربارهٔ جدول/نمودار/اسلاید/فرمول است: جستجوی جداگانه فقط در بخش‌های تصویری (جدول، نمودار، اسلاید...).
    متن گفتار معمولاً طولانی‌تر و هم‌زبان پرسش است و بخش‌های تصویری را از ۵ تای اول بیرون می‌راند."""
    if config.VISUAL_SLOTS <= 0 or not _VIS_TABLE.search(query):
        return []
    f = dict(filters or {}, visual_kinds=list(config.VISUAL_TABLE_KINDS))
    lists = []
    if mode in ("dense", "hybrid", "hybrid_rerank"):
        lists.append(_dense(query, pool, sources, f))
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        lists.append(_sparse(query, pool, sources, f))
    return _rrf([l for l in lists if l])[:config.VISUAL_SLOTS]


def _insert_slots(hits: list[dict], vis: list[dict]) -> list[dict]:
    """بهترین بخش‌های تصویری از رتبهٔ ۲ به بعد جا می‌گیرند (رتبهٔ ۱ همان نتیجهٔ اصلی می‌ماند)؛ امتیازشان = امتیاز همان جایگاه."""
    if not vis or not hits:
        return hits or vis
    top_ids = {h["id"] for h in hits[:1 + len(vis)]}
    vis = [v for v in vis if v["id"] not in top_ids]
    if not vis:
        return hits
    rest = [h for h in hits if h["id"] not in {v["id"] for v in vis}]
    out = rest[:1]
    for i, v in enumerate(vis):
        anchor = rest[min(i + 1, len(rest) - 1)]["score"] if len(rest) > 1 else rest[0]["score"]
        prev = next((h for h in hits if h["id"] == v["id"]), None)
        out.append({**(prev or v), "score": anchor, "visual_slot": True})
    return out + rest[1:]


def _cap_poems(hits: list[dict], top: int = 5) -> list[dict]:
    """متن شاهنامه (گنجور) پر از نام رستم و سهراب است و پادکست‌ها و کتاب را از ۵ نتیجهٔ اول بیرون می‌کند:
    در ۵ نتیجهٔ اول حداکثر SHAHNAMEH_MAX_TOP تکهٔ شاهنامه؛ بقیه درست بعد از آن‌ها می‌آیند (حذف نمی‌شوند).
    اگر تکهٔ دیگری نباشد (مثلاً فقط شاهنامه انتخاب شده) ترتیب دست نمی‌خورد."""
    n = config.SHAHNAMEH_MAX_TOP
    if n <= 0:
        return hits
    head, later, seen = [], [], 0
    for i, h in enumerate(hits):
        if len(head) >= top:
            return head + later + hits[i:]
        if (h["payload"].get("extra") or {}).get("poem"):
            if seen >= n:
                later.append(h)
                continue
            seen += 1
        head.append(h)
    return head + later


def spell_fix(query: str) -> tuple[str, dict]:
    """اصلاح املایی پرسش با واژه‌نامهٔ خود مجموعه (k-gram + فاصلهٔ ویرایشی)."""
    kg = _all_docs()["kgram"]
    return kg.correct(query) if kg else (query, {})


# ---------- مرحله ۸ (پویا): چند نتیجه و در چه دسته‌ای ----------
TIER_NAMES = {"high": "کاملاً مرتبط", "mid": "مرتبط", "low": "شاید مرتبط"}


def assign_tiers(hits: list[dict], rel: float | None = None) -> int:
    """نتایج مرتب‌شده را سه دسته می‌کند و تعداد «کاملاً مرتبط» را برمی‌گرداند.
    کاملاً مرتبط = تا جایی که امتیاز یک‌باره افت کند (بزرگ‌ترین افتِ ≥ TIER_GAP میان نتایج بالای MIN_RELEVANCE)؛
    اگر افت ناگهانی نبود، هر چه تا TIER_GAP پایین‌تر از نفر اول است.
    مرتبط = بقیهٔ نتایج با امتیاز ≥ MIN_RELEVANCE.   شاید مرتبط = امتیاز بین MAYBE_MIN و MIN_RELEVANCE.  بقیه: بدون دسته (None)."""
    if not hits:
        return 0
    rel = config.MIN_RELEVANCE if rel is None else rel
    maybe = config.MAYBE_MIN if config.MAYBE_MIN is not None else rel / 2
    sc = [h["score"] for h in hits]
    n_rel = sum(x >= rel for x in sc)
    n_high = 0
    if n_rel:
        best, gap_best = None, 0.0
        for i in range(min(n_rel, config.MAX_RESULTS, len(sc) - 1)):     # افت تا نتیجهٔ بعدی (حتی اگر زیر آستانه باشد)
            gap = sc[i] - sc[i + 1]
            if gap >= config.TIER_GAP and gap > gap_best + 1e-9:
                best, gap_best = i, gap
        n_high = best + 1 if best is not None else sum(x >= max(rel, sc[0] - config.TIER_GAP) for x in sc[:n_rel])
        n_high = max(1, min(n_high, n_rel))
    for i, h in enumerate(hits):
        h["tier"] = "high" if i < n_high else "mid" if sc[i] >= rel else "low" if sc[i] >= maybe else None
    return n_high


def retrieve(query: str, mode: str = "hybrid_rerank", k: int | None = 5, expand: bool = True, pool: int | None = None, sources=None,
             visual=None, on_stage=None, filters=None, stats: dict | None = None) -> list[dict]:
    """mode: dense | bm25 | hybrid | hybrid_rerank
    k: تعداد نتایج؛ None یا ۰ = خودکار (از روی افت امتیاز). stats: آمار جستجو (پیدا شده، امتیازدهی دقیق، دسته‌ها) اینجا پر می‌شود."""
    stats = stats if stats is not None else {}
    msg = indexer.need_reindex()
    if msg:                                    # بی‌صدا «پیدا نشد» نگوییم: مدل embedding عوض شده و بانکش هنوز ساخته نشده
        raise RuntimeError(msg)
    if not indexer.collection_exists() or (sources is not None and len(sources) == 0):
        return []
    pool = pool or config.RETRIEVE_POOL
    sources = list(sources) if sources else None
    stage = on_stage or (lambda *_: None)
    if expand:
        stage("گسترش معنایی پرسش با LLM...")
    exp_q, vflag = _expand(query) if expand else ([query], False)
    exp_q = [x for x in exp_q if x != query]                            # نسخه‌های LLM (بازنویسی، ترجمه، پاسخ فرضی...)
    if exp_q:
        stage("پرسش‌های گسترش‌یافته: " + " | ".join(exp_q))
    stage("تبدیل پرسش به بردار و جستجو در بانک برداری...")
    orig_q = [query] + [v for v in spelled_variants(query) if v != query]   # خودِ پرسش کاربر (بدون LLM)
    exp_q = [x for x in exp_q if x not in orig_q]
    hypo = _last_hypo["text"] if expand else ""
    queries = orig_q + exp_q
    orig_sparse = list(orig_q)
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        fixed, fixes = spell_fix(query)
        if fixes:
            stage("اصلاح املایی با شاخص k-gram و فاصلهٔ ویرایشی: " + "، ".join(f"{a} ← {b}" for a, b in fixes.items()))
            orig_sparse.append(fixed)
    if visual is None:
        visual = vflag or bool(_VIS_CUE.search(query))
    W = config.EXPAND_WEIGHT                                             # وزن نسخه‌های گسترش‌یافته (پرسش اصلی = ۱)
    lists, weights, is_orig = [], [], []

    def add(lst, orig):
        lists.append(lst)
        weights.append(1.0 if orig else W)
        is_orig.append(orig)
    if mode in ("dense", "hybrid", "hybrid_rerank"):
        for q in queries:                                                # مرحله ۷ + جستجوی برداری
            add(_dense(q, pool, sources, filters), q in orig_q)
    n_dense = len(lists)
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        for q in orig_sparse + exp_q:
            add(_sparse(q, pool, sources, filters), q in orig_sparse)
    n_o, n_e = sum(is_orig), len(is_orig) - sum(is_orig)
    if n_e:              # همهٔ فهرست‌های گسترش روی هم = W برابرِ همهٔ فهرست‌های پرسش اصلی (نه W برای هر کدام؛ ۴ نسخه × ۲ روش زیاد است)
        weights = [w if o else W * n_o / n_e for w, o in zip(weights, is_orig)]
    orig_ids = {h["id"] for lst, o in zip(lists, is_orig) if o for h in lst}
    hits = _orig_first(_rrf(lists, weights=weights), orig_ids)[:pool]   # جستجوی گسترده (مثلاً ۷۰ نامزد)
    stats["found"] = len(hits)
    # شباهت کسینوسی: پرسش اصلی پایه است؛ نسخه‌های گسترش فقط «اضافه» می‌کنند (هرگز کم نمی‌کنند)
    cos_o, cos_e = {}, {}
    for j in range(n_dense):
        tgt = cos_o if is_orig[j] else cos_e
        f = 0.8 if (hypo and queries[j] == hypo) else 1.0               # پاسخ فرضی LLM: اعتماد کم‌تر
        for h in lists[j]:
            tgt[h["id"]] = max(tgt.get(h["id"], -1.0), h["score"] * f)
    best = {}
    for i in set(cos_o) | set(cos_e):
        o, e = cos_o.get(i), cos_e.get(i)
        best[i] = e * 0.8 if o is None else o + W * max(0.0, (e if e is not None else o) - o)
    lexical = {}                                                         # امتیاز BM25 نرمال‌شده (۰ تا ۱) هر سند
    if mode in ("hybrid", "hybrid_rerank"):
        for j in range(n_dense, len(lists)):
            mx = max((h["score"] for h in lists[j]), default=0) or 1
            w = 1.0 if is_orig[j] else W
            for h in lists[j]:
                lexical[h["id"]] = max(lexical.get(h["id"], 0.0), w * h["score"] / mx)
    if mode == "dense":                                                  # برای dense خالص امتیاز کسینوسی
        hits = _orig_first(sorted(({**h, "score": best[h["id"]]} for h in hits), key=lambda h: -h["score"]), orig_ids)
    if mode == "hybrid_rerank":
        stage(f"{len(hits)} نامزد پیدا شد؛ امتیازدهی دقیق {min(len(hits), config.RERANK_POOL)} نامزد اول با "
              + ("Reranker..." if config.RERANK_ENABLED else "شباهت کسینوسی (Reranker خاموش)..."))
        terms = _last_hypo["terms"] if expand else []
        if terms:
            stage("واژه‌های کلیدی (تطبیق دقیق امتیاز اضافه می‌گیرد): " + "، ".join(terms))
        hits = _orig_first(_rerank(query, hits[:config.RERANK_POOL], best, lexical, terms), orig_ids)
        stats["reranked"] = len(hits)
    vis = _visual_slots(query, mode, pool, sources, filters)
    if vis:
        stage("پرسش دربارهٔ جدول/نمودار/اسلاید است: بهترین بخش‌های تصویری هم در نتایج اول آمدند")
        hits = _insert_slots(hits, vis)
    if not visual:                                     # توصیف‌های صحنه نتایج را اشباع نکنند
        out, ns = [], 0
        for h in hits:
            if h["payload"].get("visual_kind") == "scene":
                if ns >= config.SCENE_CAP:
                    continue
                ns += 1
            out.append(h)
        hits = out
    hits = _cap_poems(hits)
    stats["terms"] = highlight_terms(query, _last_hypo["terms"] if expand else [])   # برای پررنگ‌کردن در متن نتایج
    n_high = assign_tiers(hits)
    if k:                                                                # تعداد را کاربر تعیین کرده
        hits = hits[:k]
        for h in hits:
            h["tier"] = h.get("tier") or "low"
    else:                                                                # خودکار: همهٔ نتایج دسته‌دار، تا سقف MAX_RESULTS
        kept = [h for h in hits if h.get("tier")][:config.MAX_RESULTS]
        if not kept:                                                     # هیچ‌کدام مرتبط نبود: چند نزدیک‌ترین برای نمایش
            kept = hits[:3]
            for h in kept:
                h["tier"] = "low"
        hits = kept
    stats["high"] = min(n_high, len(hits))
    stats["tiers"] = {t: sum(h["tier"] == t for h in hits) for t in TIER_NAMES}
    stats["shown"] = len(hits)
    stats["auto"] = not k
    if mode == "hybrid_rerank":
        stage("دسته‌بندی نتایج: " + "، ".join(f"{stats['tiers'][t]} {TIER_NAMES[t]}" for t in TIER_NAMES if stats["tiers"][t]))
    return hits                                                          # مرحله ۸: اسناد مرتبط رتبه‌بندی‌شده


# ---------- مرحله ۹: پاسخ ----------
ANSWER_SYSTEM = """You answer questions ONLY from the transcript excerpts (of videos or of voice messages in a chat) that are given to you.
You have NO other knowledge. Never use general knowledge, never add facts, examples, definitions or advice that are not
explicitly in the excerpts — even if you know them.
- Read ALL excerpts first. If ANY excerpt answers the question (fully or partly, also a table/slide/chart description),
  answer it. Reply with exactly NOT_FOUND only when NO excerpt is about the question.
- Answer in 1-3 short sentences in the SAME language as the question, in your own words (do NOT copy long passages),
  and put the excerpt number like [1] after each sentence. Start with the direct answer (the name, number or yes/no).
- Read numbers carefully and give the one the question asks for (e.g. free vs paid/premium, used vs recommended,
  rank 1 vs other ranks). Some excerpts describe tables, charts, slides or images (from a video frame, a web page,
  an image file or a PDF page); use their exact numbers and names.
- Only voice-message excerpts (header says "voice message") have a sender: when you use one, say who sent it and when,
  using the sender, date and time written in ITS header. Video excerpts have NO speaker name: never name or invent a speaker.
- The excerpts are automatic speech-to-text output and may contain spelling or recognition mistakes. Write your answer in
  correct, fluent spelling and grammar (fix obvious misspellings, spacing and half-spaces), but never change the meaning,
  names, numbers or quoted facts.
- Some podcast excerpts end with "(Shahnameh verse recited in this excerpt: ...)": the speaker read that couplet aloud.
  When it helps the answer, quote the couplet exactly as written there (not as the transcript misheard it) and say which
  story and couplet number it is.
- Write math in LaTeX: inline \\( ... \\), display \\[ ... \\]."""

ANSWER_USER = """Excerpts:
{ctx}

Question: {q}

Rules (repeat): use ONLY the excerpts above, nothing from your own knowledge. Cite like [1].
Write the answer in {lang}, even if the excerpts are in another language (translate what they say).
Speakers often say English words in Persian letters (e.g. "لیدی باگ" = "ladybug"); treat them as those English words.
If the question asks what a word is in English (or how it is said/spelled), give the English word in LATIN letters,
then the Persian-letter form in parentheses, e.g. "ice cream (آیس کریم)". The "English words" line under an excerpt lists such pairs.
Answer in 1-3 short sentences, direct answer first; do not copy long passages; never name a speaker of a video.
Only if NO excerpt is about the question, output exactly NOT_FOUND and nothing else."""


def answer_lang(q: str) -> str:
    """زبان پاسخ = زبان پرسش (مدل کوچک وقتی بخش‌ها انگلیسی‌اند، به انگلیسی جواب می‌داد)."""
    fa = len(re.findall(r"[\u0600-\u06FF]", q))
    en = len(re.findall(r"[A-Za-z]", q))
    return "Persian (فارسی)" if fa >= en else "English"


def _neighbors(p: dict) -> tuple[str, str]:
    """متن قطعهٔ قبلی و بعدی همان فایل/ویس (قطعه‌ها وسط جمله بریده می‌شوند؛ جواب گاهی در ادامهٔ قطعه است)."""
    if config.ANSWER_NEIGHBORS <= 0:
        return "", ""
    seq = (p.get("extra") or {}).get("seq")
    if p.get("kind") == "text" and seq is not None:      # متن PDF/کتاب اسکن‌شده: تکهٔ قبل و بعد به ترتیب متن
        same = {(d["payload"].get("extra") or {}).get("seq"): d["payload"]["text"] for d in _all_docs()["docs"]
                if d["payload"].get("source_url") == p["source_url"] and d["payload"].get("kind") == "text"}
        n = config.ANSWER_NEIGHBORS
        return (" ".join(same[i] for i in range(seq - n, seq) if i in same),
                " ".join(same[i] for i in range(seq + 1, seq + n + 1) if i in same))
    if p.get("kind") not in ("speech", "voice"):
        return "", ""
    msg = (p.get("extra") or {}).get("msg_id")
    same = [d["payload"] for d in _all_docs()["docs"]
            if d["payload"].get("source_url") == p["source_url"] and d["payload"].get("kind") == p["kind"]
            and (d["payload"].get("extra") or {}).get("msg_id") == msg]
    same.sort(key=lambda x: x["start"])
    before = [x for x in same if x["start"] < p["start"]][-config.ANSWER_NEIGHBORS:]
    after = [x for x in same if x["start"] > p["start"]][:config.ANSWER_NEIGHBORS]
    return " ".join(x["text"] for x in before), " ".join(x["text"] for x in after)


def _trim_overlap(a: str, b: str) -> str:
    """b بدون بخشی از ابتدایش که در انتهای a تکرار شده (قطعه‌ها یک جمله هم‌پوشانی دارند)."""
    for n in range(min(len(a), len(b), 400), 15, -1):
        if a.endswith(b[:n]):
            return b[n:]
    return b


def _with_context(p: dict) -> str:
    before, after = _neighbors(p)
    text = p["text"]
    if before:
        text = before[-config.NEIGHBOR_CHARS:] + " " + _trim_overlap(before, text)
    if after:
        text = text + " " + _trim_overlap(text, after)[:config.NEIGHBOR_CHARS]
    return text


def _is_latin(w: str) -> bool:
    return bool(re.match(r"[A-Za-z]", w))


def _same_script(w: str, have: set) -> bool:
    """آیا متن ویدیو این خط (لاتین/فارسی) را به‌اندازهٔ کافی دارد که نبودن واژه معنی‌دار باشد؟"""
    lat = sum(_is_latin(x) for x in have)
    share = lat / max(1, len(have))
    return share >= 0.2 if _is_latin(w) else share <= 0.8


def _in_ctx(w: str, have: set) -> bool:
    """واژه در متن هست، یا با یک حرف اختلاف (رونویسی خودکار: «ایس/آیس»، «کرم/کریم»)."""
    if w in have:
        return True
    return len(w) >= 4 and any(abs(len(w) - len(x)) <= 1 and tolerant.edit_distance(w, x) <= 1 for x in have)


def _grounded(answer: str, ctx: str) -> bool:
    """بررسی ساده: بیشتر واژه‌های محتوایی پاسخ باید در متن ویدیو آمده باشند (ضد پاسخ از دانش خود مدل)."""
    words = [w for w in tokenize(answer) if len(w) > 2 and not w.isdigit()]
    have = set(tokenize(ctx))
    # واژهٔ انگلیسی در پاسخ وقتی متن ویدیو فارسی است (یا برعکس) ترجمه/نویسه‌گردانی است، نه دانش بیرونی: شمرده نمی‌شود
    words = [w for w in words if w in have or _same_script(w, have)]
    if not words:
        return True
    if len(words) < 4:          # پاسخ کوتاه (مثلاً یک کلمه): دست‌کم یکی از واژه‌هایش باید در متن ویدیو باشد
        return any(_in_ctx(w, have) for w in words)
    overlap = sum(w in have for w in words) / len(words)
    cited = bool(re.search(r"\[\d+\]", answer))
    return overlap >= 0.5 or (cited and overlap >= 0.3)


def _ctx_header(i: int, p: dict) -> str:
    if p["kind"] == "voice":
        ex = p.get("extra") or {}
        where = f"{ex.get('chat_type', 'private')} chat \"{ex.get('chat', '')}\" | " if ex.get("chat") else ""
        return (f"[{i}] (voice message | {where}from: {ex.get('sender', '')} | date: {ex.get('jalali', '')} ({ex.get('gregorian', '')}, "
                f"{ex.get('weekday', '')}) | time: {ex.get('clock', '')[:5]} | second {fmt_time(p['start'])} of the voice)")
    ex = p.get("extra") or {}
    where = f"page {ex['page']}" if ex.get("page") else "web page" if ex.get("doc") and p["source_url"].startswith("http") \
        else "" if ex.get("doc") else fmt_time(p["start"])
    return (f"[{i}] ({p['kind']}{'/' + p['visual_kind'] if p.get('visual_kind') else ''} | "
            f"{p['title']}{' | ' + where if where else ''})")


# ---------- متن تمیز برای نمایش (رونوشت اصلی دست نمی‌خورد) ----------
_clean_cache: dict | None = None
_CLEAN_KINDS = ("speech", "voice")


def _clean_store() -> dict:
    global _clean_cache
    if _clean_cache is None:
        try:
            import json
            _clean_cache = json.loads((config.DATA_DIR / "clean_cache.json").read_text(encoding="utf-8"))
        except Exception:
            _clean_cache = {}
    return _clean_cache


def clean_texts(texts: list[str]) -> list[str]:
    """اصلاح املا و نگارش چند متن با LLM محلی (FIX_MODEL). نتیجه ذخیره می‌شود تا دفعهٔ بعد فوری باشد.
    اگر اصلاح مشکوک بود (طول خیلی متفاوت) همان متن اصلی برمی‌گردد."""
    import hashlib
    import json
    import transcriber
    store = _clean_store()
    keys = [hashlib.sha1(t.encode("utf-8")).hexdigest()[:16] for t in texts]
    todo = list({key: i for i, key in reversed(list(enumerate(keys))) if key not in store and texts[i].strip()}.values())
    for b in range(0, len(todo), max(1, config.CLEAN_MAX)):
        part = todo[b:b + max(1, config.CLEAN_MAX)]
        try:
            out = llm.parse_json(llm.chat(transcriber.FIX_PROMPT.format(data=json.dumps([texts[i] for i in part], ensure_ascii=False)),
                                          max_tokens=2500, model=config.FIX_MODEL))
        except Exception as e:                             # LLM در دسترس نبود: ذخیره نشود تا دفعهٔ بعد دوباره امتحان شود
            print(f"[clean] {e}")
            continue
        if not (isinstance(out, list) and len(out) == len(part)):
            continue
        for i, new in zip(part, out):
            t = texts[i]
            new = new.strip() if isinstance(new, str) else ""
            ok = new and 0.6 * len(t) <= len(new) <= 1.5 * len(t) + 20      # اصلاح نه بازنویسی: طول تقریباً همان
            store[keys[i]] = new if ok else t
    if todo:
        try:
            (config.DATA_DIR / "clean_cache.json").write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    return [store.get(key, t) for key, t in zip(keys, texts)]


def _clean_event(srcs: list[dict], hits: list[dict]) -> dict | None:
    pick = [(o, h) for o, h in zip(srcs, hits) if h["payload"]["kind"] in _CLEAN_KINDS][:config.CLEAN_MAX]
    if not pick:
        return None
    try:
        fixed = clean_texts([o["snippet"] for o, _ in pick])
    except Exception as e:
        print(f"[clean] {e}")
        return None
    items = {o["rank"]: f for (o, _), f in zip(pick, fixed) if f.strip() and f.strip() != o["snippet"].strip()}
    return {"type": "clean", "items": items} if items else None


def answer_stream(question: str, mode: str = "hybrid_rerank", k: int | None = None, expand: bool = True, sources=None, filters=None,
                  clean: bool | None = None):
    """نسخهٔ زنده: رویدادها را به‌ترتیب برمی‌گرداند تا سایت هر مرحله را همان لحظه نشان دهد.
    {"type": "stage", "text"} → {"type": "sources", "sources", "summary"} → {"type": "token", "text"}... → {"type": "clean", "items"}
    k: None/0 = تعداد خودکار نتایج (سه دسته)؛ عدد = همان تعداد.  clean: متن نمایشی نتایج با LLM تمیز شود."""
    import queue
    import threading
    q, res, stats = queue.Queue(), {}, {}
    clean = config.CLEAN_TEXT if clean is None else clean
    k = k or config.RESULTS_K or None

    def work():                                            # بازیابی در نخ جدا تا مراحل همان لحظه فرستاده شوند
        try:
            res["hits"] = retrieve(question, mode, k, expand, sources=sources, on_stage=q.put, filters=filters, stats=stats)
        except Exception as e:
            res["error"] = e
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (t := q.get()) is not None:
        yield {"type": "stage", "text": t}
    if "error" in res:
        raise res["error"]
    hits = res["hits"]
    if not hits:
        yield {"type": "token", "text": "در این بازهٔ تاریخ / این فرستنده ویسی پیدا نشد." if filters else
               "هنوز سندی ایندکس نشده است / No documents indexed or selected."}
        yield {"type": "sources", "sources": []}
        return
    srcs = _sources(hits, question)
    yield {"type": "sources", "sources": srcs, "summary": stats}         # منابع و امتیازها پیش از نوشتن پاسخ نمایش داده می‌شوند
    # بخش‌هایی که به LLM داده می‌شوند: همهٔ «کاملاً مرتبط»ها (حداقل ۵ و حداکثر ANSWER_CTX)
    n_ctx = min(len(hits), config.ANSWER_CTX, k if k else max(5, stats.get("high", 0)))
    ctx_hits = hits[:n_ctx]
    voice_only = all(h["payload"]["kind"] == "voice" for h in ctx_hits)
    not_found = config.VOICE_NOT_FOUND_TEXT if voice_only else config.NOT_FOUND_TEXT
    use_llm = config.LLM_PROVIDER != "none"
    for ev in _answer_events(question, mode, ctx_hits, voice_only, not_found):
        yield ev
    if clean and use_llm:
        yield {"type": "stage", "text": "اصلاح املا و نگارش متن نتایج برای نمایش (رونوشت اصلی دست نمی‌خورد)..."}
        ev = _clean_event(srcs, hits)
        if ev:
            yield ev


_ASKS_EN = re.compile(r"(انگلیسی|انگلیسیش|english|in english|spell|املای|تلفظ)", re.I)


def _fa_pattern(t: str) -> str:
    """الگوی regex برای واژهٔ فارسی: آ=ا، ی/ي، ک/ك، فاصله یا نیم‌فاصله."""
    cls = {"ا": "[اآ]", "آ": "[اآ]", "ی": "[یي]", "ي": "[یي]", "ک": "[کك]", "ك": "[کك]"}
    out = []
    for ch in t.strip():
        out.append(r"[\s\u200c]+" if ch.isspace() else cls.get(ch, re.escape(ch)))
    return re.sub(r"(\[\\s\\u200c\]\+)+", r"[\\s\\u200c]+", "".join(out))


def english_forms(question: str, answer: str, hits: list[dict]) -> str:
    """پرسش «… به انگلیسی چی میشه؟» و پاسخ «آیس کریم»: شکل لاتین هم نوشته شود => «ice cream (آیس کریم)».
    جفت‌ها از واژه‌های ذخیره‌شدهٔ همان بخش‌ها (فیلتر تلفظی) و از گسترش پرسش (persian_spelling ↔ key_terms) می‌آیند."""
    if not _ASKS_EN.search(question):
        return answer
    pairs = []
    for h in hits:
        pairs += [(a[0], a[1]) for a in vocab.clean((h["payload"].get("extra") or {}).get("aliases"))]
    latin = [t for t in _last_hypo.get("terms") or [] if re.match(r"^[A-Za-z][A-Za-z '\-]*$", t)]
    for t in _last_hypo.get("terms") or []:
        if not re.search(r"[A-Za-z]", t):
            pairs += [(t, en) for en in latin if vocab.sounds_like(t, en)]
    out, done = answer, set()
    for fa, en in sorted(pairs, key=lambda x: -len(x[0])):
        if en.lower() in done or re.search(rf"(?<![A-Za-z]){re.escape(en)}(?![A-Za-z])", out, re.I):
            continue
        pat = _fa_pattern(fa)
        new, n = re.subn(rf"(?<![\w\u200c])({pat})(?![\w])", lambda m: f"{en} ({m.group(1)})", out, count=1)
        if n:
            out, _ = new, done.add(en.lower())
    return out


_REFUSAL = re.compile(
    r"(do(es)? not (contain|mention|provide|include|discuss|say)|(is|are|was|were) not (mentioned|discussed|provided|covered|included)"
    r"|no (information|mention|details?) (about|on|regarding|of)|not (found|available) in the (excerpts?|video|transcripts?)"
    r"|cannot (be )?(find|found|answer)|there is no information"
    r"|اطلاعاتی (در|درباره|دربارهٔ|درباره‌ی|راجع)|اشاره‌?ای نشده|اشاره ای نشده|ذکر نشده|صحبتی نشده|صحبت نشده|مطرح نشده|پاسخی (برای|در) .{0,20}(وجود ندارد|نیست))",
    re.I)


def is_refusal(text: str) -> bool:
    """مدل به‌جای NOT_FOUND جملهٔ «در متن نیست» نوشته (گاهی انگلیسی و با توضیح اضافه)؟ فقط جملهٔ اول پاسخ بررسی می‌شود."""
    first = re.split(r"(?<=[.!؟?])\s|\n", text.strip(), maxsplit=1)[0]
    return bool(_REFUSAL.search(first[:220]))


def _mostly_persian(text: str) -> bool:
    """بیشتر حروف پاسخ فارسی است؟ (فرمول LaTeX، شمارهٔ منبع و نشانی‌ها شمرده نمی‌شوند)"""
    t = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]|\[\d[\d,\s]*\]|https?://\S+", " ", text, flags=re.S)
    fa = len(re.findall(r"[؀-ۿ]", t))
    en = len(re.findall(r"[A-Za-z]", t))
    return fa + en == 0 or fa >= 0.5 * (fa + en)


PERSIAN_RETRY = ("\n\nIMPORTANT: the question is in Persian. Write the WHOLE answer in Persian (فارسی), 1-3 short sentences. "
                 "Keep technical terms, names, numbers and formulas in Latin letters. ")


def _answer_events(question, mode, hits, voice_only, not_found):
    ctx, images = [], []
    for i, h in enumerate(hits, 1):
        p = h["payload"]
        al = vocab.alias_line(p)
        vl = __import__("verses").context_line(_verses(p, question)) if p.get("kind") in ("speech", "voice") else ""
        ex_ = p.get("extra") or {}
        if ex_.get("poem") and ex_.get("verse_url") and config.SHAHNAMEH_MEANINGS:    # تکهٔ شاهنامه: معنی نثر بیت‌ها هم
            ml = __import__("verses").meaning_line(ex_["verse_url"], *(ex_.get("verses") or [0, 0])[:2])
            vl = (vl + "\n" if vl else "") + ml if ml else vl
        ctx.append(f"{_ctx_header(i, p)}\n{_with_context(p)}" + (f"\n({al})" if al else "") + (f"\n({vl})" if vl else ""))
        if p["kind"] == "visual" and p.get("frame_path") and len(images) < config.ANSWER_IMAGES:
            try:
                images.append(open(p["frame_path"], "rb").read())
            except OSError:
                pass
    if config.LLM_PROVIDER == "none":                      # حالت بدون LLM: فقط مرتبط‌ترین بخش‌ها
        yield {"type": "token", "text": "(حالت بدون LLM) مرتبط‌ترین بخش‌های یافت‌شده:\n\n" + "\n\n".join(
            f"[{i}] {h['payload']['text'][:600]}" for i, h in enumerate(hits[:3], 1))}
        return
    if mode == "hybrid_rerank" and hits[0]["score"] < config.MIN_RELEVANCE:
        yield {"type": "stage", "text": f"هیچ بخشی از ویدیو به‌اندازهٔ کافی مرتبط نبود (بیشترین امتیاز {hits[0]['score']:.2f})"}
        yield {"type": "token", "text": not_found}
        return
    ctx_text = "\n\n".join(ctx)
    prompt = ANSWER_USER.format(ctx=ctx_text, q=question, lang=answer_lang(question))
    if images:
        prompt += f"\n\n({len(images)} frame image(s) from the top visual sources are attached.)"
    yield {"type": "stage", "text": "نوشتن پاسخ فقط از روی متن " + ("ویس‌ها..." if voice_only else
                                                        "ویدیو و ویس‌ها..." if any(h["payload"]["kind"] == "voice" for h in hits) else
                                                        "اسناد..." if any((h["payload"].get("extra") or {}).get("doc") for h in hits) else "ویدیو...")}
    text, buf, started, in_think = "", "", False, False
    for piece in llm.chat_stream(prompt, system=ANSWER_SYSTEM, images=images, max_tokens=config.ANSWER_MAX_TOKENS,
                                 model=config.ANSWER_MODEL if not images else None, temperature=0):
        if "<think>" in piece:
            in_think = True
        if in_think:                                       # بخش «فکر» مدل‌های استدلالی نمایش داده نمی‌شود
            in_think = "</think>" not in piece
            continue
        text += piece
        if not started:                                    # چند نویسهٔ اول نگه داشته می‌شود تا NOT_FOUND نمایش داده نشود
            buf += piece
            if len(buf.strip()) < 12 and "NOT_FOUND".startswith(buf.strip()[:9] or "N"):
                continue
            if "NOT_FOUND" in buf:
                break
            started = True
            piece = buf
        yield {"type": "token", "text": piece}
    if not started and buf.strip() and "NOT_FOUND" not in buf:
        yield {"type": "token", "text": buf}                # پاسخ خیلی کوتاه که در بافر ماند
    if text.strip() and "NOT_FOUND" not in text and not is_refusal(text) and answer_lang(question).startswith("Persian") \
            and not _mostly_persian(text):
        yield {"type": "stage", "text": "پاسخ به زبان دیگری نوشته شد؛ یک بار دیگر به فارسی..."}
        try:
            fa = llm.chat(prompt + PERSIAN_RETRY, system=ANSWER_SYSTEM, max_tokens=config.ANSWER_MAX_TOKENS,
                          model=config.ANSWER_MODEL)
            fa = re.sub(r"(?s)<think>.*?</think>", "", fa).strip()
            if fa and _mostly_persian(fa) and "NOT_FOUND" not in fa and not is_refusal(fa):   # تلاش دوباره «پیدا نشد» گفت: همان پاسخ اول می‌ماند
                text = fa
                yield {"type": "replace", "text": text}
        except Exception as e:
            print(f"[answer] {e}")
    if "NOT_FOUND" in text or not text.strip() or is_refusal(text):
        yield {"type": "replace", "text": not_found}
    elif config.GROUNDING_CHECK and not _grounded(text, ctx_text):
        yield {"type": "stage", "text": "پاسخ مدل از متن ویدیو نیامده بود و رد شد"}
        yield {"type": "replace", "text": not_found}
    else:
        fixed = english_forms(question, text, hits)
        if fixed != text:
            yield {"type": "replace", "text": fixed}


def answer(question: str, mode: str = "hybrid_rerank", k: int | None = None, expand: bool = True, sources=None, filters=None,
           clean: bool | None = None) -> dict:
    text, srcs, summary = "", [], {}
    for ev in answer_stream(question, mode, k, expand, sources, filters, clean):
        if ev["type"] == "token":
            text += ev["text"]
        elif ev["type"] == "replace":
            text = ev["text"]
        elif ev["type"] == "sources":
            srcs, summary = ev["sources"], ev.get("summary") or {}
        elif ev["type"] == "clean":
            for o in srcs:
                if o["rank"] in ev["items"]:
                    o["snippet_clean"] = ev["items"][o["rank"]]
    return {"answer": text.strip(), "sources": srcs, "summary": summary}


def _voice_link(p: dict) -> str:
    from urllib.parse import quote
    return f"/api/voice?source={quote(p['source_url'], safe='')}&msg={p['extra']['msg_id']}#t={int(p['start'])}"


def best_segment(query: str, segs: list[dict]) -> dict | None:
    """جملهٔ داخل قطعه که بیشترین واژهٔ مشترک با پرسش (و نسخهٔ اصلاح‌شدهٔ املایی آن) را دارد ← ثانیهٔ دقیق داخل ویس."""
    if not segs:
        return None
    q = set(tokenize(query)) | set(tokenize(spell_fix(query)[0]))
    scores = [len(q & set(tokenize(s["text"]))) for s in segs]
    best = max(range(len(segs)), key=lambda i: (scores[i], -i))
    return segs[best] if scores[best] else segs[0]


def _full_text(p: dict) -> str:
    try:
        return _with_context(p)
    except Exception:
        return p["text"]


def _entities_view(p: dict) -> list[dict]:
    ex = p.get("extra") or {}
    if not ex.get("entities"):
        return []
    import entities
    return entities.payload_view(ex)


def _verses(p: dict, query: str = "") -> list[dict]:
    """بیت‌های شاهنامه که در این قطعهٔ گفتار/ویس خوانده شده‌اند (verses.py). خطا جستجو را نمی‌خواباند."""
    if p.get("kind") not in ("speech", "voice"):
        return []
    try:
        import verses
        return verses.find(p.get("text") or "", top=8, query=query)
    except Exception as e:
        print(f"[verses] {e}")
        return []


def _sources(hits, query: str = "") -> list[dict]:
    out = [{
        "rank": i, "score": round(h["score"], 4), "kind": h["payload"]["kind"], "tier": h.get("tier") or "",
        "visual_kind": h["payload"].get("visual_kind", ""), "title": h["payload"]["title"],
        "url": h["payload"]["source_url"], "link": timestamp_link(h["payload"]["source_url"], h["payload"]["start"]),
        "time": fmt_time(h["payload"]["start"]), "snippet": h["payload"]["text"][:300],
        "full": _full_text(h["payload"]),                  # دکمهٔ «بیشتر»: کل قطعه + جملهٔ قبل و بعد
        "aliases": vocab.clean((h["payload"].get("extra") or {}).get("aliases")),   # آیس کریم = ice cream = بستنی
        "frame_path": h["payload"].get("frame_path", ""),
        "entities": _entities_view(h["payload"]),          # شخصیت‌ها و جاهای این بخش (GLiNER2)
    } for i, h in enumerate(hits, 1)]
    for o, h in zip(out, hits):                            # عکس/جدول/متن صفحهٔ وب، فایل عکس یا PDF: لینک صفحه و شمارهٔ صفحه به‌جای زمان
        ex = h["payload"].get("extra") or {}
        if ex.get("doc"):
            o["link"] = f"{o['url']}#page={ex['page']}" if ex.get("page") else (h["payload"].get("page_url") or o["url"])
            o["time"] = ""
            o["place"] = f"صفحهٔ {ex['page']}" if ex.get("page") else ("صفحهٔ وب" if o["url"].startswith("http") else "فایل")
            if ex.get("image_url"):
                o["image_url"] = ex["image_url"]
            if ex.get("verse_url"):
                a, b = (ex.get("verses") or [0, 0])[:2]
                o["link"] = ex["verse_url"]
                o["place"] = f"بیت {a}" + (f" تا {b}" if b != a else "")
    for o, h in zip(out, hits):                            # بیت شاهنامه که در پادکست خوانده شده => بیت اصلی و لینک گنجور
        vs = _verses(h["payload"], query)
        if vs:
            o["verses"] = vs
    for o, h in zip(out, hits):                            # ویس چت: فرستنده، تاریخ، ساعت و ثانیهٔ داخل ویس
        p = h["payload"]
        if p["kind"] == "voice" and (p.get("extra") or {}).get("msg_id") is not None:
            seg = best_segment(query, p["extra"].get("segs") or []) or {"start": p["start"], "end": p["end"]}
            o["voice"] = {k: v for k, v in p["extra"].items() if k != "segs"}
            o["voice"].update(start=seg["start"], end=seg["end"], chunk_start=p["start"], chunk_end=p["end"])
            o["link"] = _voice_link({**p, "start": seg["start"]})
            o["time"], o["time_end"] = fmt_time(seg["start"]), fmt_time(seg["end"])
    return out
