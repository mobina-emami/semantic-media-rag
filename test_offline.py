"""تست آفلاین: منطق پروژه با جایگزین‌های ساده برای Qdrant / BM25 / embedding / LLM"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import types, math, re, tempfile, os, json
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["NO_DOTENV"] = "1"          # .env کاربر روی تست اثر نگذارد
# بیشتر تست‌ها مسیر کامل (embedding با sentence-transformers + Reranker) را با جایگزین‌های ساختگی می‌آزمایند
os.environ.update(EMBED_PROVIDER="hf", RERANK_MODEL="BAAI/bge-reranker-v2-m3", MIN_RELEVANCE="0.2", TIER_GAP="0.12", HF_CACHE_DIR="")
import numpy as np

# ---------- جایگزین‌ها ----------
bm = types.ModuleType("rank_bm25")
class BM25Okapi:
    def __init__(s, docs): s.d = docs; s.N = len(docs)
    def get_scores(s, q):
        out = []
        for d in s.d:
            sc = 0
            for t in q:
                tf = d.count(t); df = sum(t in x for x in s.d)
                sc += tf * math.log(1 + (s.N - df + .5) / (df + .5)) / (tf + 1.2) if tf else 0
            out.append(sc)
        return np.array(out)
bm.BM25Okapi = BM25Okapi; sys.modules["rank_bm25"] = bm

qm = types.ModuleType("qdrant_client"); qmm = types.ModuleType("qdrant_client.models")
class _S:
    def __init__(s, **k): s.__dict__.update(k)
qmm.Distance = types.SimpleNamespace(COSINE="cos"); qmm.PointStruct = _S; qmm.VectorParams = _S
qmm.Filter = qmm.FieldCondition = qmm.MatchAny = qmm.MatchValue = qmm.FilterSelector = qmm.Range = _S
def _match(payload, flt):
    for c in (flt.must if flt else []):
        v = payload
        for part in c.key.split("."):
            v = (v or {}).get(part)
        if hasattr(c, "range"):
            if v is None or (c.range.gte is not None and v < c.range.gte) or (c.range.lte is not None and v > c.range.lte): return False
        elif hasattr(c.match, "any"):
            if v not in c.match.any: return False
        elif v != c.match.value: return False
    return True
class QdrantClient:
    store = {}
    def __init__(s, path=None): pass
    def collection_exists(s, n): return n in s.store
    def create_collection(s, n, vectors_config=None): s.store[n] = {}
    def upsert(s, n, pts):
        for p in pts: s.store[n][p.id] = p
    def count(s, n): return _S(count=len(s.store[n]))
    def retrieve(s, n, ids, with_payload=True): return [_S(id=i, payload=s.store[n][i].payload) for i in ids if i in s.store[n]]
    def delete(s, n, points_selector=None):
        for k in [k for k, p in s.store[n].items() if _match(p.payload, points_selector.filter)]: del s.store[n][k]
    def scroll(s, n, limit=256, offset=None, with_payload=True, scroll_filter=None, with_vectors=False):
        return [_S(id=p.id, payload=p.payload) for p in s.store[n].values() if _match(p.payload, scroll_filter)], None
    def query_points(s, n, query=None, limit=10, with_payload=True, query_filter=None):
        q = np.array(query)
        r = sorted(((float(np.dot(q, np.array(p.vector))), p) for p in s.store[n].values() if _match(p.payload, query_filter)), key=lambda x: -x[0])[:limit]
        return _S(points=[_S(id=p.id, payload=p.payload, score=sc) for sc, p in r])
qm.QdrantClient = QdrantClient; sys.modules.update({"qdrant_client": qm, "qdrant_client.models": qmm})

st = types.ModuleType("sentence_transformers")
def _vec(t):
    v = np.zeros(256)
    for w in re.findall(r"\w+", t.lower()): v[int(__import__("hashlib").md5(w.encode()).hexdigest(), 16) % 256] += 1
    n = np.linalg.norm(v); return v / n if n else v
class SentenceTransformer:
    def __init__(s, *a, **k): pass
    def encode(s, texts, **k): return np.array([_vec(t) for t in texts])
class CrossEncoder:
    def __init__(s, *a, **k): pass
    def predict(s, pairs): return np.array([float(np.dot(_vec(q), _vec(d))) * 8 - 2 for q, d in pairs])
st.SentenceTransformer = SentenceTransformer; st.CrossEncoder = CrossEncoder; sys.modules["sentence_transformers"] = st

import llm
real_chat = llm.chat
def fake_chat(user, system="", images=None, max_tokens=0, model=None):
    if "Select ONLY the links" in user:
        return '```json\n{"media":[{"url":"https://site.com/v/lec1.mp4","type":"video","title":"جلسه اول","language":"fa"},{"url":"https://evil.com/hallucinated.mp4","type":"video"}]}\n```'
    if "Analyze this video frame" in user:
        return json.dumps({"has_content": True, "kind": "table", "title": "جدول دقت مدل‌ها",
            "description": "جدول مقایسه دقت", "ocr_text": "BERT 91 GPT 94",
            "table_markdown": "|مدل|دقت|\n|BERT|91|\n|GPT|94|", "key_facts": ["GPT 94"]})
    if "help search Persian/English" in user:
        return '{"rewritten":"دقت مدل GPT در جدول چقدر است","translation":"What is the accuracy of GPT in the table","hypothetical_answer":"دقت GPT برابر ۹۴ است"}'
    return "دقت GPT برابر ۹۴ است [1]."
llm.chat = fake_chat
llm.chat_stream = lambda *a, temperature=None, **k: iter(re.findall(r"\S+\s*", llm.chat(*a, **k)))   # پاسخ زنده: تکه‌تکه

import config, textutils, media_finder, visual_analyzer, indexer, search, evaluate
config.ANSWER_CACHE = False                     # حافظهٔ پاسخ جدا آزموده می‌شود (پایین)
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or (c or sys.exit(1))

# 1 textutils
ok(textutils.normalize("كتاب ۱۲۳ يك") == "کتاب 123 یک", "نرمال‌سازی فارسی (ک/ی/ارقام)")
ok(textutils.fmt_time(3725) == "1:02:05", "فرمت زمان")
ok(textutils.timestamp_link("https://youtu.be/x", 90).endswith("?t=90s"), "لینک زمان‌دار")

# 2 media_finder
html = """<html><title>درس</title><video src="/v/lec1.mp4"></video><audio><source src="a.mp3"></audio>
<a href="/logo.png">x</a><a href="https://youtu.be/abc">yt</a></html>"""
t, c = media_finder.collect_candidates(html, "https://site.com/p")
ok(len(c) == 3, f"کاندیدها: {len(c)} (۳ مورد، png رد شد)")
items = media_finder.find_media("https://site.com/p", html)
ok(len(items) == 1 and items[0].url.endswith("lec1.mp4"), "فیلتر ضد‌توهم: لینک ساختگی LLM حذف شد")

# 3 keyframes روی ویدیوی مصنوعی
import cv2
vp = os.path.join(config.DATA_DIR, "t.mp4")
w = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
for i, txt in enumerate(["Slide A", "Slide B", "Slide C"]):
    for _ in range(60):
        f = np.full((360, 640, 3), 40 + i * 80, np.uint8)
        cv2.putText(f, txt, (100, 180), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5); w.write(f)
w.release()
frames = visual_analyzer.extract_keyframes(__import__("pathlib").Path(vp), config.FRAMES_DIR / "t")
ok(len(frames) == 3, f"تشخیص تغییر اسلاید: {len(frames)} فریم از ۳ اسلاید")
vis = visual_analyzer.analyze_video(__import__("pathlib").Path(vp), config.FRAMES_DIR / "t")
ok(len(vis) == 1, f"حذف فریم‌های تکراری از نظر محتوا: {len(vis)} مورد باقی ماند")
ok(visual_analyzer.extract_keyframes(__import__("pathlib").Path("/nonexistent.mp3"), config.FRAMES_DIR) == [], "فایل صوتی/نامعتبر => بدون فریم")

# 4 chunking + index
segs = [{"start": i * 10, "end": i * 10 + 10, "text": f"جمله شماره {i} دربارهٔ موضوعی مهم در بازیابی اطلاعات " * 2} for i in range(12)]
ch = indexer.chunk_transcript(segs, "https://site.com/v/lec1.mp4", "جلسه اول", "fa")
ok(len(ch) >= 2 and ch[0].start == 0 and ch[-1].end == 120, f"chunking: {len(ch)} قطعه با زمان درست")
segs2 = [{"start": 5, "end": 9, "text": "TF-IDF weights terms by frequency and inverse document frequency in information retrieval."}]
ch2 = indexer.chunk_transcript(segs2, "https://site.com/v/lec2.mp4", "Lecture 2", "en")
vc = indexer.visual_to_chunk({**vis[0]}, "https://site.com/v/lec1.mp4", "جلسه اول", "fa")
ok("GPT" in vc.text and "|مدل|دقت|" in vc.text, "chunk بصری شامل جدول Markdown و OCR")
indexer.add_chunks(ch + ch2 + [vc])
ok(indexer.client().count(config.COLLECTION).count == len(ch) + 2, "درج در بانک برداری")

# 5 retrieval + answer
for mode in ["dense", "bm25", "hybrid", "hybrid_rerank"]:
    r = search.retrieve("دقت GPT در جدول", mode, 5, expand=False)
    ok(r and r[0]["payload"]["kind"] == "visual", f"mode={mode}: جدول در رتبه ۱ (score={r[0]['score']:.2f})")
r = search.retrieve("accuracy of GPT table", "hybrid_rerank", 5, expand=True)
ok(len(r) <= 5 and all(0 <= h["score"] <= 1 for h in r), "حداکثر ۵ نتیجه و امتیاز در بازهٔ ۰..۱")
a = search.answer("دقت GPT در جدول ویدیو چقدر است؟")
ok(a["sources"][0]["frame_path"] and a["sources"][0]["link"].endswith("#t=0"), "پاسخ شامل لینک سند، فریم و امتیاز")
print("   پاسخ:", a["answer"], "| امتیاز:", a["sources"][0]["score"])
evs = list(search.answer_stream("دقت GPT در جدول ویدیو چقدر است؟", expand=True))
kinds = [e["type"] for e in evs]
ok(kinds[0] == "stage" and kinds.index("sources") < kinds.index("token") and kinds.count("token") > 1,
   "پاسخ زنده: مراحل، سپس منابع، سپس متن تکه‌تکه")
ok(any("Reranker" in e.get("text", "") for e in evs) and any("گسترش" in e.get("text", "") for e in evs), "پاسخ زنده: مراحل گسترش و رتبه‌بندی گزارش شد")
# فقط از ویدیو: «صحبت نشد» برای NOT_FOUND، ربط کم، و پاسخ از دانش خود مدل
_fc2 = llm.chat
llm.chat = lambda *a, **k: "NOT_FOUND"
a = search.answer("دقت GPT در جدول ویدیو چقدر است؟", expand=False)
ok(a["answer"] == config.NOT_FOUND_TEXT and a["sources"], "NOT_FOUND مدل => «در ویدیو صحبت نشده» (منابع نزدیک هم نمایش داده می‌شود)")
ok(not any(e.get("text", "").startswith("NOT") for e in search.answer_stream("دقت GPT در جدول", expand=False) if e["type"] == "token"),
   "کلمهٔ NOT_FOUND هرگز در پاسخ زنده نمایش داده نمی‌شود")
llm.chat = lambda *a, **k: "پایتون یک زبان برنامه‌نویسی سطح بالا است که توسط گیدو ون روسوم ساخته شده و کاربردهای فراوانی دارد."
ok(search.answer("دقت GPT در جدول ویدیو چقدر است؟", expand=False)["answer"] == config.NOT_FOUND_TEXT, "پاسخ از دانش خود مدل (خارج از ویدیو) رد شد")
llm.chat = _fc2
_mr = config.MIN_RELEVANCE; config.MIN_RELEVANCE = 1.01
ok(search.answer("دقت GPT در جدول", expand=False)["answer"] == config.NOT_FOUND_TEXT, "امتیاز ربط پایین => بدون فراخوانی LLM «صحبت نشده»")
config.MIN_RELEVANCE = _mr
ok("[1]" in search.answer("دقت GPT در جدول ویدیو چقدر است؟", expand=False)["answer"], "پاسخ برگرفته از ویدیو پذیرفته می‌شود")
ok(len(search.expand_query("x")) == 4, "گسترش پرسش: ۴ نسخه (اصلی، بازنویسی، ترجمه، پاسخ فرضی)")

# 6 evaluate
items = [{"question": "دقت GPT در جدول", "relevant_urls": ["https://site.com/v/lec1.mp4"]},
         {"question": "TF-IDF weights terms", "relevant_urls": ["https://site.com/v/lec2.mp4"]}]
res = evaluate.evaluate(items, "hybrid_rerank", False)
ok(res[0] == 1.0 and res[1] > 0.5, f"ارزیابی: Recall={res[0]:.2f} MRR={res[1]:.2f} nDCG={res[2]:.2f}")
# 6b فیلتر منبع
u2 = ["https://site.com/v/lec2.mp4"]
for mode in ["dense", "bm25", "hybrid", "hybrid_rerank"]:
    r = search.retrieve("TF-IDF weights terms", mode, 5, False, sources=u2)
    ok(r and all(h["payload"]["source_url"] == u2[0] for h in r), f"فیلتر منبع در حالت {mode}")
ok(search.retrieve("x", "dense", 5, False, sources=[]) == [], "هیچ منبعی انتخاب نشده => نتیجه خالی")
# 6c توصیف صحنه و اصلاح املایی
sys.modules.setdefault("yt_dlp", types.ModuleType("yt_dlp"))
import transcriber
_fc, _prov = llm.chat, config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
llm.chat = lambda *a, **k: json.dumps({"scene_description": "باب اسفنجی (SpongeBob) روی صفحه است", "has_content": False})
config.FRAME_MODE = "all"; r = visual_analyzer.analyze_frame(frames[0][1])
ok(r and r["kind"] == "scene" and "SpongeBob" in r["scene_description"], "فریم بدون متن هم توصیف می‌شود (باب اسفنجی)")
config.FRAME_MODE = "informative"
ok(visual_analyzer.analyze_frame(frames[0][1]) is None, "حالت informative فریم بی‌اطلاعات را رد می‌کند")
config.FRAME_MODE = "all"
ok("SpongeBob" in indexer.visual_to_chunk({**r, "time": 5}, "u", "t", "fa").text, "توصیف صحنه وارد chunk جستجو می‌شود")
st = [{"start": 0, "end": 2, "text": "سلام دوسط من"}, {"start": 2, "end": 4, "text": "خوبی"}]
llm.chat = lambda *a, **k: '["سلام دوست من.", "خوبی؟"]'
p = transcriber.polish(st)
ok(p[0]["text"] == "سلام دوست من." and p[0]["raw"] == "سلام دوسط من" and p[0]["start"] == 0, "اصلاح املایی: raw و زمان حفظ شد")
llm.chat = lambda *a, **k: '["x"]'
ok(transcriber.polish(st) == st, "طول نامطابق => رونوشت اصلی دست‌نخورده")
llm.chat = lambda *a, **k: '["' + "ب" * 500 + '", "خوبی؟"]'
ok(transcriber.polish(st)[0]["text"] == "سلام دوسط من", "تغییر شدید (احتمال توهم) رد می‌شود")
llm.chat, config.LLM_PROVIDER = _fc, _prov
# 6d سقف توصیف صحنه و حالت آفلاین
sc = [indexer.Chunk(f"دقت GPT جدول توصیف صحنه شماره {i}", "visual", "https://site.com/v/lec3.mp4", "L3", i * 10, i * 10, "fa", "", "scene") for i in range(3)]
indexer.add_chunks(sc)
cnt = lambda r: sum(1 for h in r if h["payload"].get("visual_kind") == "scene")
ok(cnt(search.retrieve("دقت GPT در جدول", "hybrid", 5, False)) <= config.SCENE_CAP, "سقف: توصیف صحنه نتایج پرسش معمولی را پر نمی‌کند")
ok(cnt(search.retrieve("دقت GPT در جدول", "hybrid", 5, False, visual=True)) >= 2, "پرسش دربارهٔ تصویر: سقف برداشته می‌شود")
ok(search._VIS_CUE.search("کدام صحنه کارتون بود") and not search._VIS_CUE.search("دقت GPT در جدول"), "کلیدواژه‌های پرسش تصویری")
# فقط Ollama محلی: درخواست به localhost، تصویر به base64، و خطای روشن برای سرویس غیرمحلی
_post0, _sent = llm.requests.post, {}
class _R:
    status_code, text = 200, ""
    def raise_for_status(s): pass
    def json(s): return {"message": {"content": "پاسخ محلی"}}
def _fake_post(url, json=None, timeout=None, **k): _sent.update(url=url, body=json); return _R()
llm.requests.post = _fake_post
config.LLM_PROVIDER = "ollama"
ok(real_chat("x", system="s", images=[b"img"]) == "پاسخ محلی", "LLM محلی: پاسخ از Ollama خوانده شد")
ok(_sent["url"] == config.OLLAMA_URL + "/api/chat" and "localhost" in _sent["url"], "LLM محلی: درخواست فقط به Ollama روی localhost")
ok(_sent["body"]["model"] == config.VISION_MODEL and _sent["body"]["messages"][-1]["images"], "LLM محلی: تصویر با مدل تصویری فرستاده شد")
ok(_sent["body"]["options"]["num_ctx"] == config.OLLAMA_NUM_CTX, "LLM محلی: طول زمینه تنظیم شد")
def _down(*a, **k): raise llm.requests.ConnectionError("refused")
llm.requests.post = _down
try: real_chat("x"); ok(False, "Ollama خاموش باید خطا بدهد")
except ConnectionError as e: ok("ollama serve" in str(e), "Ollama خاموش: خطای روشن با راهنما")
for prov in ("anthropic", "openai"):
    config.LLM_PROVIDER = prov
    try: real_chat("x"); ok(False, "سرویس ابری نباید پذیرفته شود")
    except RuntimeError: ok(True, f"سرویس ابری ({prov}) رد شد")
llm.requests.post = _post0; config.LLM_PROVIDER = _prov
ok(llm.parse_json("<think>{\"a\":0}</think> {\"b\": 1}") == {"b": 1}, "parse_json: بخش <think> مدل‌های استدلالی نادیده گرفته شد")
# 6e ابزار تشخیص
import diagnose, io, contextlib
(config.TRANSCRIPT_DIR / "d.json").write_text(json.dumps({"segments": [{"start": 3, "end": 5, "text": "GPT دقت", "raw": "جی پی تی"}]}), encoding="utf-8")
buf = io.StringIO()
with contextlib.redirect_stdout(buf): diagnose.main(["دقت GPT در جدول", "GPT"])
ok("قبل از اصلاح املایی" in buf.getvalue() and "hybrid_rerank" in buf.getvalue(), "diagnose: رونوشت و رتبه‌ها گزارش شد")
buf = io.StringIO()
with contextlib.redirect_stdout(buf): diagnose.main(["x", "zzzzqq"])
ok("مشکل از رونویسی" in buf.getvalue(), "diagnose: کلمهٔ غایب => مشکل رونویسی")
(config.TRANSCRIPT_DIR / "d.json").unlink()
# 7 حالت بدون LLM (رایگان)
llm.chat = real_chat; config.LLM_PROVIDER = "none"
ok(len(media_finder.find_media("https://site.com/p", html)) == 3, "none: لینک‌یابی با قواعد ساده (۳ کاندید)")
ok(search.expand_query("سؤال") == ["سؤال"], "none: گسترش پرسش خاموش")
visual_analyzer.ocr_frame = lambda p: {"has_content": True, "kind": "slide", "title": "t", "description": "",
    "ocr_text": "x" * 30, "table_markdown": "", "key_facts": []}
ok(visual_analyzer.analyze_frame(frames[0][1]) is not None, "none: تحلیل فریم به OCR هدایت شد")
a = search.answer("دقت GPT در جدول", expand=False)
ok(a["answer"].startswith("(حالت بدون LLM)") and a["sources"], "none: پاسخ استخراجی + منابع و امتیاز")
# 7b پردازش هم‌زمان (pipeline)
import pathlib, time as _tm, pipeline
_tmp = pathlib.Path(config.DATA_DIR) / "m.mp4"; _tmp.write_bytes(b"0")
_old = (pipeline.transcriber.download, pipeline.transcriber.transcribe, pipeline.visual_analyzer.analyze_video, pipeline.indexer.add_chunks)
pipeline.transcriber.download = lambda u, **k: (_tmp, {"title": "T", "local": True})
pipeline.transcriber.transcribe = lambda p, **k: ([{"start": 0, "end": 5, "text": "جمله " * 200}], "fa")
def _vis(p, d, cb=None): _tm.sleep(0.2); return [{"kind": "scene", "scene_description": "باب اسفنجی", "time": 3.0, "frame_path": ""}]
pipeline.visual_analyzer.analyze_video = _vis
got, stages = [], []
pipeline.indexer.add_chunks = lambda ch: got.extend(ch)
pipeline.process_media("job1", progress=stages.append)
ok(any(c.kind == "visual" for c in got) and any(c.kind == "speech" for c in got), "هم‌زمانی: chunk گفتار و تصویر هر دو ایندکس شد")
ok("انتظار برای پایان تحلیل تصویر" in stages, "مرحلهٔ انتظار برای تحلیل تصویر ثبت شد")
def _bad(p, d): raise RuntimeError("vision down")
pipeline.visual_analyzer.analyze_video = _bad; got.clear()
pipeline.process_media("job2")
ok(got and all(c.kind == "speech" for c in got), "شکست تحلیل تصویر، ایندکس گفتار را خراب نمی‌کند")
ok(_tmp.exists(), "فایل محلی پاک نشد")
(pipeline.transcriber.download, pipeline.transcriber.transcribe, pipeline.visual_analyzer.analyze_video, pipeline.indexer.add_chunks) = _old
# 8 حذف کامل
sys.modules.setdefault("yt_dlp", types.ModuleType("yt_dlp"))
import hashlib, pipeline
u1 = "https://site.com/v/lec1.mp4"; key = hashlib.sha1(u1.encode()).hexdigest()[:12]
up = config.DATA_DIR / "uploads"; up.mkdir(exist_ok=True)
fu = up / "x.mp4"; fu.write_bytes(b"0" * 1000); ext = config.DATA_DIR / "external.mp4"; ext.write_bytes(b"1")
(config.TRANSCRIPT_DIR / f"{key}.json").write_text("{}"); (config.FRAMES_DIR / key).mkdir(parents=True, exist_ok=True)
pipeline._save({u1: {"title": "t"}, str(fu): {"title": "u"}, str(ext): {"title": "e"}})
before = indexer.client().count(config.COLLECTION).count
n1 = sum(1 for p in indexer.client().store[config.COLLECTION].values() if p.payload["source_url"] == u1)
pipeline.delete_media(u1)
ok(n1 > 0 and indexer.client().count(config.COLLECTION).count == before - n1, f"حذف: {n1} chunk همان ویدیو پاک شد، بقیه ماند")
ok(not (config.TRANSCRIPT_DIR / f"{key}.json").exists() and not (config.FRAMES_DIR / key).exists(), "حذف: رونوشت و فریم‌ها پاک شد")
pipeline.delete_media(str(fu)); pipeline.delete_media(str(ext))
ok(not fu.exists(), "حذف: فایل آپلودشده پاک شد")
ok(ext.exists(), "حذف: فایل اصلی خارج از uploads دست‌نخورده ماند")
ok(pipeline.list_library() == [], "کتابخانه خالی شد")

# 9 ویس‌های یک پیوی (خروجی JSON تلگرام دسکتاپ)
import textutils as _tu, tolerant, chat_voices, pathlib as _pl
ok(_tu.to_jalali(2026, 11, 19) == (1405, 8, 28) and _tu.to_jalali(2025, 3, 21) == (1404, 1, 1), "تبدیل تاریخ میلادی به شمسی")
d = _tu.describe_time(1763551391)          # 2025-11-19 11:23:11 UTC
ok(d["clock"] == "14:53:11" and d["jalali"] == "1404/08/28" and d["weekday"] == "چهارشنبه", f"ساعت ایران و روز هفته: {d}")
ok(tolerant.edit_distance("ارایه", "ارائه") == 1 and tolerant.edit_distance("kitten", "sitting") == 3, "فاصلهٔ ویرایشی (لکچر ۳)")
kg = tolerant.KGramIndex([["جلسه", "فردا", "ساعت"], ["جلسه", "قرارداد"]])
ok(kg.suggest("قرارداذ") == "قرارداد" and kg.suggest("جلسه") is None, "پیشنهاد املایی با شاخص k-gram")
exp = _pl.Path(config.DATA_DIR) / "ChatExport_2026-11-19"; (exp / "voice_messages").mkdir(parents=True)
for i in (1, 2, 3, 4): (exp / "voice_messages" / f"audio_{i}.ogg").write_bytes(b"OggS")
msgs = [
 {"id": 10, "type": "message", "date": "2025-11-17T09:00:00", "date_unixtime": "1763357400", "from": "Ali", "from_id": "user1",
  "file": "voice_messages/audio_1.ogg", "media_type": "voice_message", "mime_type": "audio/ogg", "duration_seconds": 40, "text": ""},
 {"id": 11, "type": "message", "date": "2025-11-17T09:05:00", "date_unixtime": "1763357700", "from": "Poory", "text": "باشه"},
 {"id": 12, "type": "message", "date": "2025-11-18T20:10:00", "date_unixtime": "1763484000", "from": "Poory", "from_id": "user2",
  "file": "voice_messages/audio_2.ogg", "media_type": "voice_message", "duration_seconds": 25, "text": ""},
 {"id": 13, "type": "message", "date_unixtime": "1763490000", "from": "Ali", "media_type": "voice_message",
  "file": "(File not included. Change data exporting settings to download.)", "text": ""},
]
(exp / "result.json").write_text(json.dumps({"name": "Ali", "type": "personal_chat", "id": 777, "messages": msgs}, ensure_ascii=False), encoding="utf-8")
TR = {"audio_1.ogg": [{"start": 0.0, "end": 12.0, "text": "سلام، فردا جلسه با مشتری ساعت ده صبح است."},
                      {"start": 12.0, "end": 30.5, "text": "قرارداد را حتماً امضا شده بیاور، شمارهٔ حساب را هم بفرست."}],
      "audio_2.ogg": [{"start": 0.0, "end": 9.0, "text": "من امشب کتاب بازیابی اطلاعات را خواندم."},
                      {"start": 9.0, "end": 24.0, "text": "فصل سوم دربارهٔ فاصلهٔ ویرایشی و اصلاح املا بود."}],
      "audio_3.ogg": [{"start": 0.0, "end": 5.0, "text": "رمز وای فای خانه عوض شد."}]}
_tr_old = chat_voices.transcriber.transcribe
chat_voices.transcriber.transcribe = lambda p, **k: (TR[p.name], "fa")
logs = []
r9 = chat_voices.ingest_chat(str(exp), progress=lambda st, t=None, p=None: t and logs.append(t))
ok(r9["new"] == 2 and r9["missing"] == 1 and r9["source"] == "telegram:777", f"خواندن خروجی تلگرام: {r9}")
ok(any("فایلش در خروجی نیست" in x for x in logs) and any("[00:12]" in x for x in logs), "متن زندهٔ رونویسی ویس‌ها و هشدار ویس بی‌فایل")
ok(chat_voices.ingest_chat(str(exp))["new"] == 0, "اجرای دوباره: ویس تکراری پردازش نمی‌شود")
msgs.append({"id": 14, "type": "message", "date_unixtime": "1763550000", "from": "Ali", "media_type": "voice_message",
             "file": "voice_messages/audio_3.ogg", "duration_seconds": 5, "text": ""})
(exp / "voice_messages" / "audio_3.ogg").write_bytes(b"OggS")
(exp / "result.json").write_text(json.dumps({"name": "Ali", "type": "personal_chat", "id": 777, "messages": msgs}, ensure_ascii=False), encoding="utf-8")
ok(chat_voices.ingest_chat(str(exp / "result.json"))["new"] == 1, "خروجی تازه‌تر: فقط ویس جدید اضافه شد")
lib = {v["source"]: v for v in pipeline.list_library()}
ok(lib["telegram:777"]["voices"] == 3 and lib["telegram:777"]["kind"] == "chat", "چت در کتابخانه با تعداد ویس")
pts = [p for p in indexer.client().store[config.COLLECTION].values() if p.payload["source_url"] == "telegram:777"]
ok(len(pts) == len({p.id for p in pts}) >= 3, f"هر ویس شناسهٔ جدا در بانک برداری ({len(pts)} قطعه، بدون بازنویسی)")

hits = search.retrieve("قرارداد امضا شده", "hybrid_rerank", 5, expand=False, sources=["telegram:777"])
h = hits[0]["payload"]
ok(h["kind"] == "voice" and h["extra"]["sender"] == "Ali" and h["extra"]["msg_id"] == 10, "ویس درست پیدا شد")
src = search._sources(hits, "قرارداد امضا شده")[0]
ok(src["voice"]["jalali"] == "1404/08/26" and src["voice"]["clock"] == "09:00:00" and src["voice"]["weekday"] == "دوشنبه",
   f"تاریخ شمسی و ساعت ارسال ویس: {src['voice']['jalali']} {src['voice']['clock']}")
ok("msg=10" in src["link"] and src["link"].endswith("#t=12") and src["time"] == "00:12" and src["time_end"] == "00:30",
   f"ثانیهٔ دقیق جملهٔ مرتبط داخل ویس و لینک پخش: {src['time']} {src['link']}")
ok("segs" not in src["voice"], "فهرست جمله‌ها به سایت فرستاده نمی‌شود")
hits = search.retrieve("قراردات", "bm25", 5, expand=False, sources=["telegram:777"])
ok(hits and hits[0]["payload"]["extra"]["msg_id"] == 10, "غلط املایی پرسش با k-gram + فاصلهٔ ویرایشی اصلاح شد")
stages = []
search.retrieve("قراردات امضا", "hybrid", 5, expand=False, on_stage=stages.append)
ok(any("k-gram" in x for x in stages), "مرحلهٔ اصلاح املایی در متن زنده گزارش شد")
f_day = {"date_from": 1763411400, "date_to": 1763497799}           # 1404/08/27 به وقت تهران
hits = search.retrieve("جلسه قرارداد کتاب", "hybrid", 5, expand=False, filters=f_day)
ok(hits and all(x["payload"]["extra"]["msg_id"] == 12 for x in hits), "فیلتر تاریخ: فقط ویس‌های همان روز")
hits = search.retrieve("جلسه کتاب", "hybrid", 5, expand=False, filters={"sender": "Poory"})
ok(hits and all(x["payload"]["extra"]["sender"] == "Poory" for x in hits), "فیلتر فرستنده")
evs = list(search.answer_stream("جلسه با مشتری کی است؟", expand=False, sources=["telegram:777"]))
ctx_ok = any(e["type"] == "sources" and e["sources"][0].get("voice") for e in evs)
ok(ctx_ok, "پاسخ زنده: منبع ویس با فرستنده و زمان")
ok(search._ctx_header(1, h).startswith("[1] (voice message | private chat \"") and "| from: Ali | date: 1404/08/26" in search._ctx_header(1, h),
   "متن ارسالی به LLM: نام و نوع چت، فرستنده، تاریخ و ثانیهٔ ویس")
_fc3 = llm.chat; llm.chat = lambda *a, **k: "NOT_FOUND"
_prov = config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
_a = search.answer("قیمت دلار؟", expand=False, sources=["telegram:777"])
ok(_a["answer"] == config.VOICE_NOT_FOUND_TEXT, "«در ویس‌ها صحبت نشده» برای پرسش بی‌ربط")
llm.chat = _fc3; config.LLM_PROVIDER = _prov

from fastapi.testclient import TestClient
import api
cl = TestClient(api.app)
ok(cl.get("/api/voice", params={"source": "telegram:777", "msg": 10}).status_code == 200, "API: پخش ویس ثبت‌شده")
ok(cl.get("/api/voice", params={"source": "telegram:777", "msg": 99}).status_code == 404, "API: ویس ناشناخته => 404 (هر فایلی سرو نمی‌شود)")
ok(cl.get("/api/senders", params={"source": "telegram:777"}).json() == ["Ali", "Poory"], "API: فهرست فرستنده‌ها")
ok(cl.post("/api/ingest_chat", json={"path": "/nope"}).status_code == 400, "API: مسیر اشتباه همان لحظه خطا می‌دهد")
r = cl.post("/api/ask", json={"question": "کتاب بازیابی اطلاعات", "expand": False, "date_from": "2025-11-18", "date_to": "2025-11-18"}).json()
ok(r["sources"] and all(x["voice"]["gregorian"] == "2025-11-18" for x in r["sources"]), "API: فیلتر تاریخ میلادی به وقت ایران")
full = _pl.Path(config.DATA_DIR) / "FullExport"; full.mkdir()
(full / "result.json").write_text(json.dumps({"chats": {"list": [{"name": "Sara", "id": 5, "messages": []}]}}), encoding="utf-8")
try:
    chat_voices.read_export(full); ok(False, "")
except ValueError as e:
    ok("Sara" in str(e), "خروجی کامل حساب: نام چت‌ها برای انتخاب نشان داده می‌شود")
ok(chat_voices.read_export(full, "sara")[0]["id"] == 5, "انتخاب چت با نام")
pipeline.delete_media("telegram:777")
ok(not chat_voices.record_path("telegram:777").exists() and (exp / "voice_messages" / "audio_1.ogg").exists(),
   "حذف چت: رونوشت‌ها پاک شد، فایل‌های ویس تلگرام دست‌نخورده ماند")
chat_voices.transcriber.transcribe = _tr_old

# ---------- عکس و جدولِ صفحهٔ وب، فایل عکس و PDF (doc_visuals) ----------
import doc_visuals, pymupdf
_img_json = json.dumps({"has_content": True, "kind": "chart", "title": "نمودار فروش", "scene_description": "نمودار میله‌ای",
    "description": "فروش سال ۱۴۰۲ برابر ۷۵۰ واحد است", "ocr_text": "Sales 2023: 750", "table_markdown": "", "key_facts": ["فروش ۱۴۰۲ = ۷۵۰"]})
_fc_doc = llm.chat
def _doc_chat(user, *a, **k):
    if "Analyze this image" in user:
        _doc_chat.n += 1
        return _img_json
    return fake_chat(user, *a, **k)
_doc_chat.n = 0
llm.chat = _doc_chat
_prov_doc = config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
ok("Analyze this video frame" not in doc_visuals.IMAGE_PROMPT and '"table_markdown"' in doc_visuals.IMAGE_PROMPT, "پرامپت عکس از پرامپت فریم ساخته شد")

def _png(w=400, h=300, txt="CHART"):
    im = np.full((h, w, 3), 255, np.uint8); cv2.putText(im, txt, (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    return cv2.imencode(".png", im)[1].tobytes()

page_html = """<html><title>گزارش سالانه</title><body>
<table><tr><td><table><caption>درآمد شرکت</caption><tr><th>سال</th><th>درآمد</th></tr>
<tr><td>1401</td><td>500</td></tr><tr><td>1402</td><td>820 | میلیون</td></tr></table></td></tr></table>
<table><tr><td>فقط یک سطر</td><td>x</td></tr></table>
<img src="/img/logo.png"><img src="/i/a.svg"><img src="data:image/png;base64,AAA"><img src="/i/tiny.jpg" width="32">
<img class="share-icon" src="/i/s.jpg"><figure><img src="/i/chart.jpg" alt="نمودار فروش"><figcaption>فروش سالانه</figcaption></figure>
<a href="/files/report.pdf">گزارش</a><a href="/x.html">x</a></body></html>"""
tabs = doc_visuals.html_tables(page_html)
ok(len(tabs) == 1 and tabs[0]["title"] == "درآمد شرکت" and "| 1402 | 820 \\| میلیون |" in tabs[0]["table_markdown"],
   "جدول HTML: جدول چیدمان و تک‌سطری رد شد، جدول داده با عنوان caption به Markdown")
ims = doc_visuals.page_images(page_html, "https://co.ir/report")
ok([i["url"] for i in ims] == ["https://co.ir/i/chart.jpg"] and "فروش سالانه" in ims[0]["alt"],
   "عکس صفحه: لوگو، svg، data:، آیکون و عکس کوچک رد شد؛ زیرنویس figure نگه داشته شد")
ok(doc_visuals.pdf_links(page_html, "https://co.ir/report") == ["https://co.ir/files/report.pdf"], "لینک PDF صفحه پیدا شد")
ok(doc_visuals.is_document("D:/a/b.PDF") and doc_visuals.is_document("https://x.com/p.jpg?s=1") and not doc_visuals.is_document("https://x.com/v.mp4"),
   "تشخیص فایل عکس/PDF از صدا/ویدیو")
ok(doc_visuals.save_image(_png(100, 80), _pl.Path(config.DATA_DIR) / "s.jpg") is None, "عکس خیلی کوچک (آیکون) نادیده گرفته شد")

# PDF مصنوعی: صفحهٔ ۱ متن + جدول خط‌دار، صفحهٔ ۲ عکس داخل متن، صفحهٔ ۳ اسکن (فقط عکس)
pdfp = _pl.Path(config.DATA_DIR) / "uploads" / "1a2b3c4d_report.pdf"; pdfp.parent.mkdir(exist_ok=True)
doc = pymupdf.open()
pg = doc.new_page(); pg.insert_text((50, 60), "Annual report. Revenue grew strongly in 2023 compared to 2022.", fontsize=11)
for r_ in range(4):
    for c_ in range(3):
        rect = pymupdf.Rect(50 + c_ * 120, 100 + r_ * 25, 170 + c_ * 120, 125 + r_ * 25); pg.draw_rect(rect, color=(0, 0, 0), width=1)
        pg.insert_text((rect.x0 + 5, rect.y0 + 17), [["Year", "Revenue", "Profit"], ["2021", "400", "40"], ["2022", "500", "55"], ["2023", "820", "97"]][r_][c_], fontsize=10)
pg = doc.new_page(); pg.insert_text((50, 60), "Figure 1 shows the sales chart for the last three years in detail.", fontsize=11)
pg.insert_image(pymupdf.Rect(50, 100, 450, 400), stream=_png())
pg = doc.new_page(); pg.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=_png(600, 800, "SCAN"))
doc.save(pdfp); doc.close()
import pipeline
_doc_chat.n = 0
n_doc = pipeline.process_media(str(pdfp))
lib = {x["source"]: x for x in pipeline.list_library()}
ent = lib.get(str(pdfp), {})
ok(n_doc > 0 and ent.get("type") == "document" and ent.get("title") == "report", f"PDF به مسیر سند رفت (نه Whisper): {ent}")
ok(_doc_chat.n == 2, f"عکس داخل صفحه و صفحهٔ اسکن‌شده به مدل تصویری رفتند: {_doc_chat.n}")
pts = [p_.payload for p_ in indexer.client().store[config.COLLECTION].values() if p_.payload["source_url"] == str(pdfp)]
tab = [x for x in pts if x["visual_kind"] == "table"]
ok(tab and "| 2023 | 820 | 97 |" in tab[0]["text"] and tab[0]["extra"]["page"] == 1, "جدول PDF با شمارهٔ صفحه به Markdown")
ok({x["extra"]["page"] for x in pts if x["kind"] == "text"} == {1, 2}, "متن صفحه‌های PDF با شمارهٔ صفحه")
ok(any(x["kind"] == "visual" and x["extra"]["page"] == 3 and x["frame_path"] for x in pts), "صفحهٔ اسکن‌شده تحلیل و عکسش ذخیره شد")
ok(pipeline.process_media(str(pdfp)) == 0, "PDF تکراری دوباره پردازش نمی‌شود")
r = search.answer("Profit in 2023 table", expand=False, sources=[str(pdfp)])
s0 = next((x for x in r["sources"] if x["visual_kind"] == "table"), {})
ok(s0 and s0["place"] == "صفحهٔ 1" and s0["link"].endswith("#page=1") and s0["time"] == "",
   f"منبع جدول PDF: شمارهٔ صفحه و لینک #page به‌جای زمان ({s0['place']})")
h_ = [h for h in search.retrieve("Profit in 2023 table", "hybrid", 5, expand=False, sources=[str(pdfp)]) if h["payload"]["visual_kind"] == "table"][0]
ok("page 1" in search._ctx_header(1, h_["payload"]) and "00:00" not in search._ctx_header(1, h_["payload"]), "متن ارسالی به LLM: شمارهٔ صفحه، نه زمان")
ok(cnt(search.retrieve("در جدول سود چند است", "hybrid", 5, False)) <= config.SCENE_CAP, "پرسش «جدول»: جدول‌ها محدود نمی‌شوند ولی توصیف صحنه سقف دارد")

# فایل عکس از راه API (آپلود) + نمایش عکس ذخیره‌شده
import api
from fastapi.testclient import TestClient
cl = TestClient(api.app)
up = cl.post("/api/upload", params={"filename": "chart.png"}, content=_png()).json()["path"]
_doc_chat.n = 0
ok(pipeline.process_media(up) == 1 and _doc_chat.n == 1, "فایل عکس آپلودی با مدل تصویری ایندکس شد")
r = cl.post("/api/ask", json={"question": "فروش ۱۴۰۲ در نمودار", "expand": False, "sources": [up]}).json()
s0 = next((x for x in r["sources"] if x["kind"] == "visual"), {})
ok(s0 and s0["place"] == "فایل" and cl.get("/api/frame", params={"path": s0["frame_path"]}).status_code == 200,
   "API: منبع عکس با تصویر ذخیره‌شده")
pipeline.delete_media(up)
ok(not _pl.Path(up).exists() and not any(p_.payload["source_url"] == up for p_ in indexer.client().store[config.COLLECTION].values()),
   "حذف عکس: بردارها و فایل آپلودی پاک شد")

# خزش سایت: جدول و عکس صفحه + PDF لینک‌شده
from crawler import Page
_crawl, _fetch = pipeline.crawl, doc_visuals.fetch_bytes
pipeline.crawl = lambda seeds, **k: iter([Page("https://co.ir/report", page_html)])
doc_visuals.fetch_bytes = lambda url, max_mb=30: pdfp.read_bytes() if url.endswith(".pdf") else _png()
_doc_chat.n = 0
tot = pipeline.ingest_site(["https://co.ir/report"])
lib = {x["source"]: x for x in pipeline.list_library()}
ok("https://co.ir/report" in lib and lib["https://co.ir/report"]["visual_chunks"] == 2 and "https://co.ir/files/report.pdf" in lib,
   f"خزش: جدول + عکس صفحه و PDF لینک‌شده ایندکس شدند ({tot} قطعه)")
r = search.answer("درآمد سال 1402 چقدر بود", expand=False, sources=["https://co.ir/report"])
s0 = next((x for x in r["sources"] if x["visual_kind"] == "table"), {})
ok(s0 and s0["link"] == "https://co.ir/report" and s0["place"] == "صفحهٔ وب", "منبع جدول وب: لینک همان صفحه")
img_src = [x for x in r["sources"] if x.get("image_url")]
ok(img_src and img_src[0]["image_url"] == "https://co.ir/i/chart.jpg", "منبع عکس وب: نشانی خود عکس هم برگردانده شد")
ok(pipeline.ingest_site(["https://co.ir/report"]) == 0, "خزش دوباره: صفحه و PDF تکراری پردازش نمی‌شوند")
_pv = config.PAGE_VISUALS; config.PAGE_VISUALS = False
pipeline.delete_media("https://co.ir/report")
ok(pipeline.ingest_site(["https://co.ir/report"]) == 0 and "https://co.ir/report" not in {x["source"] for x in pipeline.list_library()},
   "PAGE_VISUALS=0: عکس و جدول صفحه خاموش")
config.PAGE_VISUALS = _pv
pipeline.crawl, doc_visuals.fetch_bytes = _crawl, _fetch

# بدون LLM: OCR محلی به‌جای مدل تصویری
_prov, _ocr = config.LLM_PROVIDER, visual_analyzer.ocr_frame
config.LLM_PROVIDER = "none"
visual_analyzer.ocr_frame = lambda p: {"has_content": True, "kind": "slide", "title": "t", "description": "", "ocr_text": "Sales 750", "table_markdown": "", "key_facts": []}
_doc_chat.n = 0
r_ = doc_visuals.analyze_image(_pl.Path(config.DATA_DIR) / "x.jpg")
ok(r_["kind"] == "image" and r_["ocr_text"] == "Sales 750" and _doc_chat.n == 0, "LLM_PROVIDER=none: عکس با OCR محلی")
config.LLM_PROVIDER, visual_analyzer.ocr_frame = _prov, _ocr
llm.chat = _fc_doc; config.LLM_PROVIDER = _prov_doc

# ---- embedding با Ollama و Reranker خاموش (فقط مدل‌های محلی Ollama) ----
import requests as _rq
_emb_calls = []
class _ER:
    status_code = 200; text = ""
    def __init__(s, b): s.b = b
    def raise_for_status(s): pass
    def json(s): return {"embeddings": [list(_vec(t) * 3) for t in s.b["input"]]}
_post0 = _rq.post
_rq.post = lambda url, json=None, timeout=None, **k: (_emb_calls.append((url, json)), _ER(json))[1]
_ep = config.EMBED_PROVIDER; config.EMBED_PROVIDER = "ollama"
ev = indexer.embed(["الف ب"] * 20)
ok(len(_emb_calls) == 2 and _emb_calls[0][0].endswith("/api/embed") and _emb_calls[0][1]["model"] == config.OLLAMA_EMBED_MODEL
   and abs(float(np.linalg.norm(ev[0])) - 1) < 1e-5, "EMBED_PROVIDER=ollama: بردار از /api/embed، دسته‌ای و نرمال‌شده")
class _E404:
    status_code = 404; text = 'model "bge-m3" not found'
_rq.post = lambda *a, **k: _E404()
try:
    indexer.embed(["x"]); ok(False, "خطای مدل نصب‌نشده")
except RuntimeError as e:
    ok("ollama pull" in str(e), "مدل embedding نصب نیست => راهنمای ollama pull")
_rq.post = _post0; config.EMBED_PROVIDER = _ep
config.EMBED_PROVIDER = "openai"
try:
    indexer.embed(["x"]); ok(False, "EMBED_PROVIDER نامعتبر")
except RuntimeError:
    ok(True, "EMBED_PROVIDER غیر از hf/ollama رد می‌شود")
config.EMBED_PROVIDER = _ep
_re, search._reranker = config.RERANK_ENABLED, None
config.RERANK_ENABLED = False
_q = indexer.client().store[config.COLLECTION]; _q = next(iter(_q.values())).payload["text"]
hits = search.retrieve(_q[:60], "hybrid_rerank", 5, expand=False)
ok(hits and search._reranker is None and all(0 <= h["score"] <= 1 for h in hits)
   and hits == sorted(hits, key=lambda h: -h["score"]) and hits[0]["score"] > 0.3, "RERANK_MODEL=none: امتیاز ربط = شباهت کسینوسی (بدون CrossEncoder)")
config.RERANK_ENABLED = _re

# ---- مدل جدا برای هر مرحله، دسته‌بندی پویا و متن تمیز ----
# دسته‌بندی از روی افت امتیاز
_h = lambda xs: [{"score": x} for x in xs]
hs = _h([0.98, 0.95, 0.93, 0.6, 0.55, 0.4, 0.25, 0.15, 0.08])
n = search.assign_tiers(hs, rel=0.2)
ok(n == 3 and [h["tier"] for h in hs] == ["high"] * 3 + ["mid"] * 4 + ["low", None], "دسته‌بندی: افت ناگهانی 0.93→0.6 مرز «کاملاً مرتبط»")
hs = _h([0.9, 0.88, 0.85, 0.83, 0.8, 0.79, 0.7, 0.65])
search.assign_tiers(hs, rel=0.2)
ok([h["tier"] for h in hs].count("high") == 6, "دسته‌بندی بدون افت ناگهانی: هر چه تا TIER_GAP زیر نفر اول")
hs = _h([0.12, 0.11, 0.02])
ok(search.assign_tiers(hs, rel=0.2) == 0 and [h["tier"] for h in hs] == ["low", "low", None], "هیچ نتیجهٔ مرتبط: فقط «شاید مرتبط»")
hs = _h([0.95 - i * 0.002 for i in range(26)] + [0.3])
search.assign_tiers(hs, rel=0.2)
ok(sum(h["tier"] == "high" for h in hs) == 26, "۲۶ نتیجهٔ هم‌سطح همه «کاملاً مرتبط» (سیستم خودش تعداد را تعیین می‌کند)")

# retrieve خودکار و با عدد ثابت
st_ = {}
r = search.retrieve("دقت GPT در جدول", "hybrid_rerank", None, expand=False, stats=st_)
ok(r and all(h["tier"] in ("high", "mid", "low") for h in r) and st_["found"] >= len(r) and st_["auto"]
   and sum(st_["tiers"].values()) == len(r) and r[0]["tier"] == "high", f"تعداد خودکار: {len(r)} نتیجه، دسته‌ها {st_['tiers']}")
r2 = search.retrieve("دقت GPT در جدول", "hybrid_rerank", 2, expand=False)
ok(len(r2) == 2 and all(h["tier"] for h in r2), "تعداد نتایج به انتخاب کاربر (k=2)")
_mx = config.MAX_RESULTS; config.MAX_RESULTS = 1
ok(len(search.retrieve("دقت GPT در جدول", "hybrid_rerank", None, expand=False)) == 1, "سقف MAX_RESULTS در حالت خودکار")
config.MAX_RESULTS = _mx

# مدل هر مرحله به llm داده می‌شود
_prov_m = config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
_seen, _fc_m, _chat_orig = [], fake_chat, llm.chat
def _rec_chat(user, system="", images=None, max_tokens=0, model=None):
    _seen.append(("expand" if "help search Persian/English" in user else "fix" if "speech recognition" in user else "other", model))
    return _fc_m(user, system, images, max_tokens, model)
llm.chat = _rec_chat
_seen_stream = []
_cs0 = llm.chat_stream
llm.chat_stream = lambda *a, model=None, temperature=None, **k: (_seen_stream.append(model), iter(re.findall(r"\S+\s*", _fc_m(*a, **k))))[1]
config.QUERY_MODEL, config.ANSWER_MODEL, config.FIX_MODEL = "q-small", "a-big", "fix-m"
res = search.answer("دقت GPT در جدول ویدیو چقدر است؟", expand=True, clean=True)
ok(("expand", "q-small") in _seen and _seen_stream == ["a-big"] and ("fix", "fix-m") in _seen,
   f"گسترش پرسش با QUERY_MODEL، پاسخ با ANSWER_MODEL، اصلاح متن با FIX_MODEL {_seen} {_seen_stream} {[o[chr(107)+chr(105)+chr(110)+chr(100)] for o in res[chr(115)+'ources']]}")
ok(res["summary"].get("found") and all(o.get("tier") for o in res["sources"]), "پاسخ شامل آمار جستجو و دستهٔ هر منبع")
llm.chat_stream = _cs0

# متن تمیز: فقط نمایش؛ رونوشت در بانک دست نمی‌خورد
indexer.add_chunks(indexer.chunk_transcript([{"start": i * 5, "end": i * 5 + 5, "text": f"جمله شماره {i} درباره بازیابی اطلاعات"} for i in range(6)],
                                           "https://t.ir/clean.mp4", "تمیز", "fa"))
spk = [h for h in indexer.client().store[config.COLLECTION].values() if h.payload["source_url"] == "https://t.ir/clean.mp4"]
raw_before = {p.id: p.payload["text"] for p in spk}
_fix_calls = []
def _fix_chat(user, system="", images=None, max_tokens=0, model=None):
    if "speech recognition" in user:
        _fix_calls.append(1)
        data = json.loads(user.split("Segments: ", 1)[1])
        return json.dumps([t.replace("جمله", "جملهٔ") for t in data], ensure_ascii=False)
    return _fc_m(user, system, images, max_tokens, model)
llm.chat = _fix_chat
search._clean_cache = {}
evs = list(search.answer_stream("جمله شماره 3 بازیابی اطلاعات", expand=False, clean=True, k=5, sources=["https://t.ir/clean.mp4"]))
cl = [e for e in evs if e["type"] == "clean"]
srcs = next(e for e in evs if e["type"] == "sources")["sources"]
ok(spk and cl and all("جملهٔ" in t for t in cl[0]["items"].values()) and all("جملهٔ" not in o["snippet"] for o in srcs),
   "متن اصلاح‌شده جدا فرستاده می‌شود و متن اصلی منبع (برای دکمهٔ «متن اصلی») می‌ماند")
ok(evs.index(cl[0]) > max(i for i, e in enumerate(evs) if e["type"] == "token"), "اصلاح متن بعد از نوشتن پاسخ (پاسخ معطل نمی‌ماند)")
ok({p.id: p.payload["text"] for p in spk} == raw_before, "رونوشت ذخیره‌شده در بانک برداری تغییر نکرد")
n_calls = len(_fix_calls)
list(search.answer_stream("جمله شماره 3 بازیابی اطلاعات", expand=False, clean=True, k=5, sources=["https://t.ir/clean.mp4"]))
ok(len(_fix_calls) == n_calls, "اصلاح هر متن یک‌بار انجام و ذخیره می‌شود (دفعهٔ بعد بدون LLM)")
ok(not any(e["type"] == "clean" for e in search.answer_stream("جمله شماره 4", expand=False, clean=False, k=5, sources=["https://t.ir/clean.mp4"])), "clean=false: بدون اصلاح")
llm.chat = lambda *a, **k: "[" + ", ".join(['"x"'] * 8) + "]"                 # اصلاح مشکوک (خیلی کوتاه) رد می‌شود
search._clean_cache = {}
ok(search.clean_texts(["این یک متن نسبتاً بلند برای آزمایش است"]) == ["این یک متن نسبتاً بلند برای آزمایش است"], "اصلاح مشکوک رد شد")
def _boom(*a, **k): raise ConnectionError("down")
llm.chat = _boom; search._clean_cache = {}
ok(search.clean_texts(["متن الف"]) == ["متن الف"] and not search._clean_cache, "Ollama خاموش: متن اصلی، بدون ذخیرهٔ نتیجهٔ خراب")
llm.chat = _chat_orig

# جایگزین خودکار مدل نصب‌نشده و بارگذاری ترتیبی (LOW_RAM)
_im = llm.installed_models
llm.installed_models = lambda refresh=False: {"gemma3:4b": 3.3e9, "qwen2.5vl:7b": 6e9, "bge-m3:latest": 1.2e9, "qwen2.5:3b": 1.9e9}
_lm = config.LLM_MODEL; config.LLM_MODEL = "gemma3:4b"
ok(llm.resolve("qwen2.5:3b") == "qwen2.5:3b", "مدل نصب‌شده همان استفاده می‌شود")
ok(llm.resolve("qwen2.5:7b") == "gemma3:4b", "مدل نصب‌نشده => LLM_MODEL")
ok(llm.resolve("bge-m3") == "bge-m3:latest", "نام بدون :latest پیدا می‌شود")
config.LLM_MODEL = "nope:1b"
ok(llm.resolve("missing") in ("gemma3:4b", "qwen2.5vl:7b", "qwen2.5:3b"), "حتی LLM_MODEL نصب نیست => اولین مدل متنی (نه embedding)")
config.LLM_MODEL = "gemma3:4b"
_un = []
_ul = llm.unload; llm.unload = lambda m: _un.append(m)
_lr = config.LOW_RAM
config.LOW_RAM = "auto"; llm._last["model"] = None
for m in ["qwen2.5:3b", "gemma3:4b", "qwen2.5vl:7b", "gemma3:4b"]:
    llm._swap(m)
ok(_un == ["gemma3:4b", "qwen2.5vl:7b"], f"LOW_RAM=auto: فقط هنگام ورود/خروج مدل بزرگ، مدل قبلی خارج شد ({_un})")
_un.clear(); config.LOW_RAM = "1"; llm._last["model"] = None
for m in ["qwen2.5:3b", "gemma3:4b", "gemma3:4b"]:
    llm._swap(m)
ok(_un == ["qwen2.5:3b"], "LOW_RAM=1: با هر عوض‌شدن مدل، قبلی خارج می‌شود")
_un.clear(); config.LOW_RAM = "0"; llm._last["model"] = None
for m in ["qwen2.5:3b", "qwen2.5vl:7b"]:
    llm._swap(m)
ok(_un == [], "LOW_RAM=0: بدون خارج کردن دستی")
config.LOW_RAM = _lr; llm.unload = _ul; llm._last["model"] = None
from fastapi.testclient import TestClient as _TC
import api as _api
mj = _TC(_api.app).get("/api/models").json()
ok(mj["ollama"] and {x["stage"] for x in mj["stages"]} >= {"link", "query", "answer", "fix", "vision", "embed", "rerank", "whisper"},
   "/api/models: مدل همهٔ مراحل")
config.LLM_MODEL = _lm; llm.installed_models = _im; config.LLM_PROVIDER = _prov_m
config.WHISPER_MODEL  # noqa

# ---- ویس: کیفیت رونویسی، اصلاح املا، نوع چت، حذف کامل، پاکسازی، اکسپورت مستقیم تلگرام ----
import transcriber as _trm, types as _ty
_fw_calls = {}
class _FWModel:
    def __init__(s, name, **k): _fw_calls["name"] = name
    def transcribe(s, audio, **kw):
        _fw_calls["kw"] = kw
        segs = [_ty.SimpleNamespace(start=0.0, end=3.0, text=" سلام خوبی "), _ty.SimpleNamespace(start=3.0, end=4.0, text=kw.get("initial_prompt") or "x")]
        return iter(segs), _ty.SimpleNamespace(duration=4.0, language="fa")
_fwmod = _ty.ModuleType("faster_whisper"); _fwmod.WhisperModel = _FWModel
class _BIP:
    def __init__(s, model): s.m = model; _fw_calls["batched"] = True
    def transcribe(s, audio, batch_size=0, **kw): return s.m.transcribe(audio, **kw)
_fwmod.BatchedInferencePipeline = _BIP
sys.modules["faster_whisper"] = _fwmod
_la = _trm._load_audio; _trm._load_audio = lambda p: np.zeros(16000, np.float32)
_trm.release()
_vwm, _wm = config.VOICE_WHISPER_MODEL, config.WHISPER_MODEL
ok(_vwm == _wm == "taraneh-medium", "پیش‌فرض رونویسی ویدیو و ویس: مدل فارسی ترانه (taraneh-medium)")
config.VOICE_WHISPER_MODEL, config.WHISPER_MODEL = "large-v3-turbo", "small"     # مسیر Whisper معمولی
segs_v, lang_v = _trm.transcribe(_pl.Path("x.ogg"), voice=True)
ok("batched" not in _fw_calls, "ویس: بدون حالت دسته‌ای")
ok(_fw_calls["name"] == config.VOICE_WHISPER_MODEL == "large-v3-turbo" and _fw_calls["kw"]["language"] == "fa"
   and _fw_calls["kw"]["beam_size"] == 5 and "فارسی" in _fw_calls["kw"]["initial_prompt"], "ویس: large-v3-turbo، زبان فارسی ثابت، beam=5، راهنمای فارسی")
ok([x["text"] for x in segs_v] == ["سلام خوبی"], "متن راهنما که روی سکوت تکرار شود حذف می‌شود (ولی «سلام» کوتاه نه)")
_trm.transcribe(_pl.Path("x.mp4"))
ok(_fw_calls["name"] == config.WHISPER_MODEL, "ویدیو همان WHISPER_MODEL خودش را دارد")
_trm.release(); ok(not _trm._models, "آزاد کردن Whisper از رم")

# ---- مدل فارسی ترانه (پوشهٔ موقت؛ مدل واقعی models/taraneh دست نمی‌خورد) ----
config.VOICE_WHISPER_MODEL, config.WHISPER_MODEL = _vwm, _wm
_tdir_real = config.TARANEH_DIR; config.TARANEH_DIR = _pl.Path(config.DATA_DIR) / "taraneh_test"
ok(_tdir_real == config.HERE / "models" / "taraneh" and config.whisper_repo("taraneh-medium") == str((config.TARANEH_DIR / "taraneh-medium").resolve()) and config.is_taraneh("taraneh-base")
   and not config.is_taraneh("large-v3-turbo"), "ترانه از پوشهٔ محلی models/taraneh بارگذاری می‌شود")
ok(not config.CLEAN_TEXT and not config.TRANSCRIPT_FIX and not config.VOICE_FIX, "اصلاح املایی کند با LLM پیش‌فرض خاموش است")
# ۱) ترانه هنوز ساخته نشده => برگشت به مدلی که روی دیسک هست + هشدار با دستور ساخت
_wc = _trm.whisper_cached
_trm.whisper_cached = lambda n: n == "large-v3-turbo"
_trm._failed.clear(); _trm.warnings.clear(); _trm.release(); _fw_calls.clear()
_trm.transcribe(_pl.Path("x.ogg"), voice=True)
ok(_fw_calls["name"] == "large-v3-turbo" and any("convert_taraneh.py medium" in w for w in _trm.warnings),
   "ترانه ساخته نشده => رونویسی با large-v3-turbo روی دیسک و هشدار «python convert_taraneh.py medium»")
_trm.whisper_cached = _wc; _trm._failed.clear(); _trm.warnings.clear(); _trm.release()
# ۲) ترانه ساخته شده => حالت دسته‌ای با VAD، فارسی، بدون توکن زمان، تکهٔ ۲۰ ثانیه‌ای (ویدیو و ویس)
_td = config.taraneh_dir("taraneh-medium"); _td.mkdir(parents=True, exist_ok=True); (_td / "model.bin").write_bytes(b"0")
_bk = {}
class _BIP2:
    def __init__(s, model): s.m = model
    def transcribe(s, audio, **kw):
        _bk.update(kw); _bk["n"] = _bk.get("n", 0) + 1
        segs = [_ty.SimpleNamespace(start=0.5, end=18.0, text=" سلام به همه "), _ty.SimpleNamespace(start=19.0, end=38.0, text="  "),
                _ty.SimpleNamespace(start=40.0, end=60.0, text="جلسهٔ بعد شنبه است")]
        return iter(segs), _ty.SimpleNamespace(duration=60.0, language="fa")
_fwmod.BatchedInferencePipeline = _BIP2; _fw_calls.clear()
_live = []
segs_t, lang_t = _trm.transcribe(_pl.Path("x.mp4"), on_segment=lambda s, p: _live.append(p))
ok(_fw_calls["name"] == str(_td) and _bk["language"] == "fa" and _bk["without_timestamps"] is True and _bk["chunk_length"] == 20
   and _bk["vad_filter"] and _bk["batch_size"] == config.TARANEH_BATCH and not _bk.get("initial_prompt"),
   "ترانه: پوشهٔ محلی، فارسی، بدون توکن زمان، VAD با تکهٔ حداکثر ۲۰ ثانیه، دسته‌ای")
ok([x["text"] for x in segs_t] == ["سلام به همه", "جلسهٔ بعد شنبه است"] and segs_t[1]["start"] == 40.0 and lang_t == "fa" and _live == [30, 100],
   "ترانه: زمان هر قطعه از تکه‌های VAD، قطعهٔ خالی حذف، پیشرفت زنده")
_trm.transcribe(_pl.Path("x.ogg"), voice=True)
ok(_bk["n"] == 2 and _bk["vad_parameters"]["min_silence_duration_ms"] == 700, "ویس هم با ترانه (سکوت کوتاه بین جمله‌ها کلمه را نمی‌بُرد)")
import shutil as _shx; _shx.rmtree(config.TARANEH_DIR, ignore_errors=True); config.TARANEH_DIR = _tdir_real
# ۳) دستگاه: auto => GPU اگر CUDA باشد (int8_float16)، وگرنه CPU (int8)
_ct2 = _ty.ModuleType("ctranslate2"); _old_ct2 = sys.modules.get("ctranslate2"); sys.modules["ctranslate2"] = _ct2
_dv = config.WHISPER_DEVICE; config.WHISPER_DEVICE = "auto"
_ct2.get_cuda_device_count = lambda: 1
ok(_trm.device_compute() == ("cuda", "int8_float16"), "auto + کارت NVIDIA => cuda با int8_float16 (کم‌حافظه برای MX450)")
_ct2.get_cuda_device_count = lambda: 0
ok(_trm.device_compute() == ("cpu", "int8") and _trm.device_compute(force_cpu=True) == ("cpu", "int8"), "auto بدون CUDA => cpu با int8")
ok(_trm._is_gpu_error(RuntimeError("CUDA failed with error out of memory")), "کمبود حافظهٔ گرافیک => برگشت به CPU")
config.WHISPER_DEVICE = _dv
if _old_ct2 is not None: sys.modules["ctranslate2"] = _old_ct2
else: del sys.modules["ctranslate2"]
_fwmod.BatchedInferencePipeline = _BIP; _trm.release()
config.VOICE_WHISPER_MODEL, config.WHISPER_MODEL = "large-v3-turbo", "small"
_trm._load_audio = _la; del sys.modules["faster_whisper"]

_prov_v = config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
_chat_v = llm.chat
def _fix_v(user, system="", images=None, max_tokens=0, model=None):
    data = json.loads(user.split("Segments: ", 1)[1])
    return json.dumps([t.replace("جلسه", "جلسهٔ") for t in data], ensure_ascii=False)
llm.chat = _fix_v
grp = _pl.Path(config.DATA_DIR) / "GroupExport"; (grp / "voice_messages").mkdir(parents=True)
(grp / "voice_messages" / "a.ogg").write_bytes(b"OggS" * 100)
(grp / "result.json").write_text(json.dumps({"name": "گروه درس", "type": "private_supergroup", "id": 4242, "messages": [
    {"id": 1, "type": "message", "date_unixtime": "1763357400", "from": "Sara", "from_id": "user9", "file": "voice_messages/a.ogg",
     "media_type": "voice_message", "duration_seconds": 5, "text": ""}]}, ensure_ascii=False), encoding="utf-8")
_tro = chat_voices.transcriber.transcribe; _seen_voice = []
chat_voices.transcriber.transcribe = lambda p, **k: (_seen_voice.append(k.get("voice")), ([{"start": 0, "end": 5, "text": "جلسه فردا لغو شد"}], "fa"))[1]
rg = chat_voices.ingest_chat(str(grp), fix=True)
recg = chat_voices.load_record("telegram:4242")
seg0 = recg["voices"]["1"]["segments"][0]
ok(_seen_voice == [True] and seg0["text"] == "جلسهٔ فردا لغو شد" and seg0["raw"] == "جلسه فردا لغو شد", "کارت تلگرام: رفع غلط املایی، متن خام هم نگه داشته شد")
gp = [p.payload for p in indexer.client().store[config.COLLECTION].values() if p.payload["source_url"] == "telegram:4242"]
ok(rg["type"] == "group" and gp and gp[0]["extra"]["chat_type"] == "group" and gp[0]["title"].startswith("گروه «گروه درس»"),
   "نوع چت (گروه) و نامش در هر نتیجه")
man = json.loads((config.CHATS_DIR / "_index.json").read_text(encoding="utf-8"))
ok(any(m["source"] == "telegram:4242" and m["type_fa"] == "گروه" and m["voices"] == 1 for m in man), "فایل فهرست: هر داده مال کدام پیوی/گروه/کانال")
ok(chat_voices.ingest_chat(str(grp))["new"] == 0 and chat_voices.ingest_chat(str(grp), redo=True)["new"] == 1, "رونویسی دوبارهٔ ویس‌های قبلی (redo)")
ok(len([p for p in indexer.client().store[config.COLLECTION].values() if p.payload["source_url"] == "telegram:4242"]) == len(gp),
   "redo: بردارهای قدیمی حذف شد (تکراری نماند)")
chat_voices.transcriber.transcribe = _tro; llm.chat = _chat_v; config.LLM_PROVIDER = _prov_v

# حذف کامل
import sqlite3 as _sq
_sqf = config.QDRANT_PATH / "collection" / "x" / "storage.sqlite"; _sqf.parent.mkdir(parents=True, exist_ok=True)
_con = _sq.connect(str(_sqf)); _con.execute("create table t(b blob)"); _con.executemany("insert into t values(?)", [(b"x" * 5000,)] * 400); _con.commit()
_con.execute("delete from t"); _con.commit(); _con.close()
_big = _sqf.stat().st_size
r_del = pipeline.delete_media("telegram:4242", delete_export=True)
ok(not (grp / "voice_messages" / "a.ogg").exists() and (grp / "result.json").exists() and not chat_voices.record_path("telegram:4242").exists(),
   "حذف چت با «فایل‌های Export هم پاک شود»: فقط فایل‌های ویس ثبت‌شده پاک شد")
ok(_sqf.stat().st_size < _big / 4 and r_del["freed_mb"] >= 1.5, f"بانک برداری فشرده شد و فضا واقعاً آزاد شد ({r_del['freed_mb']} MB)")
appx = config.EXPORTS_DIR / "999"; (appx / "voice_messages").mkdir(parents=True)
(appx / "voice_messages" / "1.ogg").write_bytes(b"OggS" * 50)
(appx / "result.json").write_text(json.dumps({"name": "کانال خبر", "type": "public_channel", "id": 999, "messages": [
    {"id": 1, "type": "message", "date_unixtime": "1763357400", "from": "کانال خبر", "file": "voice_messages/1.ogg",
     "media_type": "voice_message", "duration_seconds": 3}]}, ensure_ascii=False), encoding="utf-8")
chat_voices.transcriber.transcribe = lambda p, **k: ([{"start": 0, "end": 3, "text": "خبر فوری"}], "fa")
ok(chat_voices.ingest_chat(str(appx))["type"] == "channel", "کانال تشخیص داده شد")
chat_voices.transcriber.transcribe = _tro
pipeline.delete_media("telegram:999")
ok(not appx.exists(), "ویس‌هایی که خود برنامه از تلگرام گرفته با حذف چت پاک شدند")

# پاکسازی فایل‌های بی‌صاحب
(config.MEDIA_DIR / "half.mp4.part").write_bytes(b"0" * 1000)
(config.DATA_DIR / "uploads" / "orphan.mp3").write_bytes(b"0" * 1000)
(config.FRAMES_DIR / "deadbeef0000").mkdir(exist_ok=True); (config.FRAMES_DIR / "deadbeef0000" / "f.jpg").write_bytes(b"0")
(config.EXPORTS_DIR / "busy").mkdir(); (config.EXPORTS_DIR / "busy" / ".exporting").touch()
from fastapi.testclient import TestClient as _TC2
import api as _api2
_c2 = _TC2(_api2.app)
rc = _c2.post("/api/cleanup").json()
ok(rc["files"] >= 3 and not (config.MEDIA_DIR / "half.mp4.part").exists() and not (config.DATA_DIR / "uploads" / "orphan.mp3").exists()
   and not (config.FRAMES_DIR / "deadbeef0000").exists() and (config.EXPORTS_DIR / "busy").exists(), "پاکسازی: دانلود نیمه‌کاره، آپلود و فریم بی‌صاحب پاک؛ اکسپورت در حال انجام دست‌نخورده")
ok("total" in _c2.get("/api/storage").json(), "API: حجم داده‌ها")
ok(_c2.get("/api/chats").status_code == 200, "API: فهرست چت‌ها")


# ---- دانلود ناموفق مدل Whisper: گزارش درست، تلاش دوباره، برگشت به مدل کوچک‌تر ----
fx = _pl.Path(config.DATA_DIR) / "FailExport"; (fx / "voice_messages").mkdir(parents=True)
for i in (1, 2): (fx / "voice_messages" / f"{i}.ogg").write_bytes(b"OggS")
(fx / "result.json").write_text(json.dumps({"name": "Melika", "type": "personal_chat", "id": 8080, "messages": [
    {"id": i, "type": "message", "date_unixtime": "1763357400", "from": "mobina", "file": f"voice_messages/{i}.ogg",
     "media_type": "voice_message", "duration_seconds": 5} for i in (1, 2)]}), encoding="utf-8")
def _boom_tr(p, **k): raise RuntimeError("مدل Whisper «large-v3-turbo» از HuggingFace دانلود نشد")
chat_voices.transcriber.transcribe = _boom_tr
_lg = []
rf = chat_voices.ingest_chat(str(fx), progress=lambda st, t=None, p=None: t and _lg.append(t))
ok(rf["new"] == 0 and rf["failed"] == 2 and not chat_voices.load_record("telegram:8080")["voices"]
   and not any(x.startswith("✅") for x in _lg) and any(x.startswith("❌") for x in _lg)
   and sum("همان خطای بالا" in x for x in _lg) == 1, "رونویسی ناموفق: ❌ به‌جای ✅، خطای تکراری یک‌بار، ویس‌ها ثبت نشدند")
import api as _api3
_api3.jobs["t1"] = {"id": "t1", "source": "x", "status": "running", "stage": "", "chunks": 0, "t": 0, "pct": None, "log": []}
_api3._run_chat("t1", str(fx), "")
ok(_api3.jobs["t1"]["status"] == "error" and "رونویسی نشد" in _api3.jobs["t1"]["stage"], "سایت: کار ناموفق «خطا» نشان داده می‌شود")
del _api3.jobs["t1"]
chat_voices.transcriber.transcribe = lambda p, **k: ([{"start": 0, "end": 3, "text": "سلام"}], "fa")
ok(chat_voices.ingest_chat(str(fx))["new"] == 2, "اجرای دوباره: ویس‌های ناموفق این بار پردازش شدند")
chat_voices.transcriber.transcribe = _tro
pipeline.delete_media("telegram:8080")

_fw2 = {"loaded": []}
class _FW2:
    def __init__(s, name, local_files_only=False, **k):
        if name == "large-v3-turbo":
            raise OSError("The cached snapshot for 'mobiuslabsgmbh/faster-whisper-large-v3-turbo' is incomplete: model.bin. "
                          "The Hub could not be reached (ConnectError: SSL: UNEXPECTED_EOF_WHILE_READING)")
        _fw2["loaded"].append((name, local_files_only, os.environ.get("HTTPS_PROXY")))
    def transcribe(s, audio, **kw):
        return iter([_ty.SimpleNamespace(start=0.0, end=2.0, text="سلام")]), _ty.SimpleNamespace(duration=2.0, language="fa")
_fwm2 = _ty.ModuleType("faster_whisper"); _fwm2.WhisperModel = _FW2; sys.modules["faster_whisper"] = _fwm2
_la2, _wc = _trm._load_audio, _trm.whisper_cached
_trm._load_audio = lambda p: np.zeros(16000, np.float32)
_trm.whisper_cached = lambda n: n == "small"
_trm.release(); _trm._failed.clear(); _trm.warnings.clear()
config.HF_PROXY, _hp = "http://127.0.0.1:10808", config.HF_PROXY
_hp_env = os.environ.get("HTTPS_PROXY")
sv, _ = _trm.transcribe(_pl.Path("v.ogg"), voice=True)
ok(sv and _fw2["loaded"][-1][:2] == ("small", True) and any("download_models.py" in w for w in _trm.warnings) and any("⬇️" in w for w in _trm.warnings),
   "large-v3-turbo دانلود نشد => مدل small که قبلاً دانلود شده، با هشدار و راهنمای دانلود")
ok(_fw2["loaded"][-1][2] == "http://127.0.0.1:10808" and os.environ.get("HTTPS_PROXY") == _hp_env, "HF_PROXY فقط هنگام بارگذاری مدل فعال است")
n_load = len(_fw2["loaded"])
_trm.transcribe(_pl.Path("v.ogg"), voice=True)
ok(len(_fw2["loaded"]) == n_load, "دانلود ناموفق برای هر ویس دوباره امتحان نمی‌شود (۱۵ دقیقه)")
_trm.whisper_cached = lambda n: False; _trm.release(); _trm._failed.clear()
try:
    _trm.transcribe(_pl.Path("v.ogg"), voice=True); ok(False, "")
except RuntimeError as e:
    ok("download_models.py" in str(e), "هیچ مدلی روی دیسک نیست => پیام روشن با راه دانلود")
ok(os.environ.get("HF_HUB_DISABLE_XET") == "1" and "localhost" in os.environ.get("NO_PROXY", ""), "Xet خاموش؛ Ollama محلی از پروکسی رد نمی‌شود")
config.HF_PROXY = _hp; _trm._load_audio, _trm.whisper_cached = _la2, _wc; _trm.release(); _trm._failed.clear()
del sys.modules["faster_whisper"]

# ---- پوشهٔ ثابت مدل‌ها و حالت آفلاین ----
_hc = config.HF_HUB_CACHE
config.HF_HUB_CACHE = _pl.Path(config.DATA_DIR) / "hfc"
snap = config.HF_HUB_CACHE / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots" / "abc"; snap.mkdir(parents=True)
(snap / "config.json").write_text("{}")
ok(not config.hf_cached("mobiuslabsgmbh/faster-whisper-large-v3-turbo"), "دانلود ناقص (بدون model.bin) روی دیسک حساب نمی‌شود")
(snap / "model.bin").write_bytes(b"0")
ok(config.hf_cached(config.whisper_repo("large-v3-turbo")) and _trm.whisper_cached("large-v3-turbo"), "مدل کامل روی دیسک پیدا شد")
_fw3 = []
class _FW3:
    def __init__(s, name, **k): _fw3.append(k.get("local_files_only"))
_fwm3 = _ty.ModuleType("faster_whisper"); _fwm3.WhisperModel = _FW3; sys.modules["faster_whisper"] = _fwm3
_trm.warnings.clear(); _trm._load("large-v3-turbo", "cpu", "int8")
ok(_fw3 == [True] and not _trm.warnings, "مدل روی دیسک: بدون اینترنت بارگذاری می‌شود (local_files_only) و چیزی دانلود نمی‌شود")
_trm._load("medium", "cpu", "int8")
ok(_fw3[-1] is None and any("medium" in w and "⬇️" in w for w in _trm.warnings), "مدل نبود: اعلام می‌شود کدام مدل دانلود می‌شود")
del sys.modules["faster_whisper"]
_ld = []
class _ST:
    def __init__(s, repo, **k): _ld.append((repo, k.get("local_files_only")))
st_snap = config.HF_HUB_CACHE / "models--BAAI--bge-m3" / "snapshots" / "x"; st_snap.mkdir(parents=True); (st_snap / "pytorch_model.bin").write_bytes(b"0")
indexer.config_load(_ST, "BAAI/bge-m3", "x"); indexer.config_load(_ST, "BAAI/bge-reranker-v2-m3", "y")
ok(_ld == [("BAAI/bge-m3", True), ("BAAI/bge-reranker-v2-m3", None)], "embedding/reranker روی دیسک: آفلاین؛ نبود: دانلود")
ok({r for _, r in config.needed_hf_models()} >= {config.whisper_repo(config.VOICE_WHISPER_MODEL), config.whisper_repo(config.WHISPER_MODEL)},
   "فهرست همهٔ مدل‌های لازم برای download_models.py")
config.HF_HUB_CACHE = _hc

# ---- پیش‌فرض‌ها بدون HuggingFace و پیدا کردن Whisper در HF_CACHE_DIR ----
import subprocess as _sp
_root = _pl.Path(config.DATA_DIR) / "hfroot"
def _cfg(env, code):
    e = {k: v for k, v in os.environ.items() if k not in ("EMBED_PROVIDER", "RERANK_MODEL", "MIN_RELEVANCE", "TIER_GAP", "HF_HUB_OFFLINE",
                                                          "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_OFFLINE")}
    e.update(env)
    return _sp.run([sys.executable, "-c", "import config, os; " + code], cwd=str(_pl.Path(config.DATA_DIR)), env={**e, "PYTHONPATH": os.path.dirname(os.path.abspath(config.__file__))},
                   capture_output=True, text=True, encoding="utf-8").stdout.strip()
out = _cfg({"HF_CACHE_DIR": ""}, "print(config.EMBED_PROVIDER, config.RERANK_ENABLED, config.MIN_RELEVANCE, config.TIER_GAP, [r for _, r in config.needed_hf_models()])")
ok(out.startswith("ollama False 0.45 0.05") and "bge" not in out, f"پیش‌فرض: بردار با Ollama، بدون Reranker، فقط Whisper از HuggingFace ({out})")
for layout in ("hub", ""):
    d = _root / layout / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots" / "c"
    d.mkdir(parents=True, exist_ok=True); (d / "model.bin").write_bytes(b"0")
    small = _root / layout / "models--Systran--faster-whisper-small" / "snapshots" / "c"; small.mkdir(parents=True, exist_ok=True)
    target = _root if layout == "hub" else _root / ""
    out = _cfg({"HF_CACHE_DIR": str(_root), "VOICE_WHISPER_MODEL": "large-v3-turbo"},
               "print(config.hf_cached(config.whisper_repo('large-v3-turbo')), os.environ.get('HF_HUB_OFFLINE'), os.environ['HF_HUB_CACHE'])")
    ok(out.startswith("True 1"), f"Whisper در HF_CACHE_DIR پیدا شد و برنامه آفلاین است (چیدمان {'hub/' if layout else 'مستقیم'}): {out}")
    import shutil as _sh; _sh.rmtree(_root)
_tdir = _root / "tar"; (_tdir / "taraneh-medium").mkdir(parents=True); (_tdir / "taraneh-medium" / "model.bin").write_bytes(b"0")
out = _cfg({"HF_CACHE_DIR": str(_root / "empty"), "TARANEH_DIR": str(_tdir)}, "print(os.environ.get('HF_HUB_OFFLINE'))")
ok(out == "1", "مدل ترانه ساخته شده => برنامه بدون هیچ اتصالی به HuggingFace (بدون VPN) کار می‌کند")
_sh.rmtree(_tdir)
out = _cfg({"HF_CACHE_DIR": str(_root / "empty"), "TARANEH_DIR": str(_root / "no_taraneh")}, "print(os.environ.get('HF_HUB_OFFLINE'))")
ok(out == "None", "مدل روی دیسک نیست => آفلاین نمی‌شود")

# ---- ادامهٔ رونویسی بعد از قطع، Ollama خاموش، دکمهٔ توقف، خروجی Word ----
import pipeline as _pp, llm as _llm, transcriber as _trm, indexer as _ix, chat_voices as _cv, zipfile as _zf, io as _io
from xml.dom import minidom as _md
# transcribe(start_at): فقط باقی صدا رونویسی می‌شود و زمان‌ها نسبت به ابتدای فایل است
_sv = (_trm._load_audio, _trm._whisper, config.WHISPER_MODEL, config.WHISPER_BATCH)
_seen = {}
class _FM:
    def transcribe(self, audio, **kw):
        _seen["len"] = len(audio) / 16000
        segs = [types.SimpleNamespace(start=0.0, end=4.0, text=" الف "), types.SimpleNamespace(start=5.0, end=9.0, text="ب")]
        return iter(segs), types.SimpleNamespace(duration=len(audio) / 16000, language="fa")
_trm._load_audio = lambda p: np.zeros(16000 * 60, np.float32)
_trm._whisper = lambda force_cpu=False, name=None: _FM()
config.WHISPER_MODEL, config.WHISPER_BATCH = "small", 0
_pc = []
sg, _ = _trm.transcribe(_pl.Path("x.mp4"), on_segment=lambda s, pct: _pc.append(pct), start_at=40)
ok(abs(_seen["len"] - 20) < 0.01 and sg[0]["start"] == 40 and sg[1]["end"] == 49 and _pc[-1] == int(100 * 49 / 60),
   f"ادامهٔ رونویسی از ثانیهٔ ۴۰: فقط ۲۰ ثانیهٔ باقی رونویسی شد و زمان‌ها درست است ({sg}, {_pc})")
_trm._load_audio, _trm._whisper, config.WHISPER_MODEL, config.WHISPER_BATCH = _sv

# فایل بلند: توقف وسط رونویسی و ادامه از همان‌جا
_long = _pl.Path(config.DATA_DIR) / "long_lecture.mp4"; _long.write_bytes(b"0")
_SEG = [{"start": 10.0 * i, "end": 10.0 * i + 9, "text": f"جملهٔ شمارهٔ {i}"} for i in range(6)]
_calls = []
def _fake_tr(path, on_segment=None, start_at=0.0, **k):
    _calls.append(start_at)
    out = []
    for s_ in _SEG:
        if s_["start"] >= start_at:
            out.append(dict(s_))
            on_segment and on_segment(dict(s_), int(100 * s_["end"] / 60))
    return out, "fa"
_svp = (_pp.transcriber.download, _pp.transcriber.transcribe, _pp._audio_seconds, _ix.add_chunks, _llm.ollama_up, config.EMBED_PROVIDER)
_pp.transcriber.download = lambda u, **k: (_pl.Path(u), {"title": _pl.Path(u).stem, "local": True})
_pp.transcriber.transcribe = _fake_tr
_pp._audio_seconds = lambda p: 60.0
_got = []
_ix.add_chunks = lambda ch: _got.extend(ch)
def _stopper(stage, text=None, pct=None):
    if text and text.startswith("[00:20]"):
        raise _pp.Stopped("x")
try:
    _pp.process_media(str(_long), with_visual=False, progress=_stopper); ok(False, "باید متوقف می‌شد")
except _pp.Stopped:
    pass
_part = _pp.load_partial(str(_long))
_li = {x["source"]: x for x in _pp.list_library()}
ok(len(_part["segments"]) == 3 and _part["done_until"] == 29 and _li[str(_long)]["status"] == "partial" and _li[str(_long)]["pct"] == 48,
   f"توقف: متن تا همان لحظه ذخیره شد و در کتابخانه «نیمه‌کاره ۴۸٪» است ({_li.get(str(_long))})")
_lg2 = []
n = _pp.process_media(str(_long), with_visual=False, progress=lambda st, t=None, p=None: t and _lg2.append(t))
_tj = json.loads((config.TRANSCRIPT_DIR / f"{_pp.media_key(str(_long))}.json").read_text(encoding="utf-8"))
ok(_calls[-1] == 29 and [x["start"] for x in _tj["segments"]] == [0, 10, 20, 30, 40, 50] and n == len(_got) > 0
   and not _pp._partial_path(_pp.media_key(str(_long))).exists() and any("ادامه از 00:29" in x for x in _lg2),
   f"اجرای دوباره: رونویسی از ثانیهٔ ۲۹ ادامه یافت، بدون تکرار و بدون جاافتادگی ({_calls})")
ok({x["source"]: x for x in _pp.list_library()}[str(_long)]["status"] == "done", "بعد از پایان: در کتابخانه کامل")

# Ollama خاموش: رونویسی انجام و ذخیره می‌شود، ایندکس بعداً بدون رونویسی دوباره
config.EMBED_PROVIDER = "ollama"; _llm.ollama_up = lambda: False
_got.clear(); _calls.clear()
_v2 = _pl.Path(config.DATA_DIR) / "voice_note.mp3"; _v2.write_bytes(b"0")
try:
    _pp.process_media(str(_v2), with_visual=True); ok(False, "باید PendingIndex بدهد")
except _pp.PendingIndex as e:
    ok("Ollama" in str(e) and "ادامه" in str(e) and not _got and len(_calls) == 1, "Ollama خاموش: رونویسی کامل شد، پیام روشن فارسی، چیزی ایندکس نشد")
_li = {x["source"]: x for x in _pp.list_library()}
ok(_li[str(_v2)]["status"] == "pending_index", "در کتابخانه: «منتظر ایندکس»")
_llm.ollama_up = lambda: True
_pp.process_media(str(_v2), with_visual=False)
ok(len(_calls) == 1 and _got and not _pp._db()[str(_v2)].get("pending_index"), "Ollama روشن شد: فقط ایندکس، بدون رونویسی دوباره")
# Ollama وسط کار قطع شد (خطای اتصال هنگام ساخت بردار)
_v3 = _pl.Path(config.DATA_DIR) / "voice3.mp3"; _v3.write_bytes(b"0")
def _emb_down(ch): raise ConnectionError("Ollama در http://localhost:11434 در دسترس نیست")
_ix.add_chunks = _emb_down
try:
    _pp.process_media(str(_v3), with_visual=False); ok(False, "")
except _pp.PendingIndex:
    ok(_pp._db()[str(_v3)]["pending_index"], "قطع Ollama هنگام ایندکس: رونوشت ذخیره ماند")
_ix.add_chunks = lambda ch: _got.extend(ch)

# چت تلگرام با Ollama خاموش
cx = _pl.Path(config.DATA_DIR) / "OffExport"; (cx / "voice_messages").mkdir(parents=True)
for i in (1, 2, 3): (cx / "voice_messages" / f"{i}.ogg").write_bytes(b"OggS")
(cx / "result.json").write_text(json.dumps({"name": "Neda", "type": "personal_chat", "id": 9191, "messages": [
    {"id": i, "type": "message", "date_unixtime": str(1763357400 + i * 60), "from": "Neda", "file": f"voice_messages/{i}.ogg",
     "media_type": "voice_message", "duration_seconds": 5} for i in (1, 2, 3)]}), encoding="utf-8")
_ctr = []
_cvo = _cv.transcriber.transcribe
_cv.transcriber.transcribe = lambda p, **k: (_ctr.append(p.name) or [{"start": 0, "end": 3, "text": f"ویس {p.stem} دربارهٔ امتحان"}], "fa")
_llm.ollama_up = lambda: False; _got.clear()
rc = _cv.ingest_chat(str(cx))
_rec = _cv.load_record("telegram:9191")
ok(rc["waiting"] == 3 and rc["new"] == 0 and not _got and all(v.get("indexed") is False for v in _rec["voices"].values()),
   f"چت با Ollama خاموش: ۳ ویس رونویسی و ذخیره شد، ایندکس نشد ({rc})")
ok({x["source"]: x for x in _pp.list_library()}["telegram:9191"]["status"] == "pending_index", "چت در کتابخانه: منتظر ایندکس")
_llm.ollama_up = lambda: True
rc = _cv.ingest_chat(str(cx))
ok(len(_ctr) == 3 and len(_got) == 3 and rc["waiting"] == 0 and not any("indexed" in v for v in _cv.load_record("telegram:9191")["voices"].values()),
   "Ollama روشن شد: ویس‌ها بدون رونویسی دوباره ایندکس شدند")
# توقف چت وسط کار: ویس‌های ذخیره‌شده می‌مانند و کتابخانه به‌روز است
for i in (4, 5, 6): (cx / "voice_messages" / f"{i}.ogg").write_bytes(b"OggS")
_m = json.loads((cx / "result.json").read_text(encoding="utf-8"))
_m["messages"] += [{"id": i, "type": "message", "date_unixtime": str(1763357400 + i * 60), "from": "Neda", "file": f"voice_messages/{i}.ogg",
                    "media_type": "voice_message", "duration_seconds": 5} for i in (4, 5, 6)]
(cx / "result.json").write_text(json.dumps(_m), encoding="utf-8")
def _stop2(st, t=None, p=None):
    if t and t.startswith("🎙 ویس 2/"):
        raise _pp.Stopped("x")
rc = _cv.ingest_chat(str(cx), progress=_stop2)
ok(rc["stopped"] and len(_cv.load_record("telegram:9191")["voices"]) == 4 and _pp._db()["telegram:9191"]["voices"] == 4,
   "توقف چت: ویس اول ذخیره شد و کتابخانه به‌روز است")
ok(_cv.ingest_chat(str(cx))["new"] == 2, "اجرای دوباره: از ویس بعدی ادامه یافت")

# API: آپلود دوبارهٔ همان فایل = همان مسیر (پس ادامه پیدا می‌کند)، دکمهٔ توقف، ادامه
from fastapi.testclient import TestClient as _TC
import api as _api4
_c4 = _TC(_api4.app)
_u1 = _c4.post("/api/upload", params={"filename": "class.mp3"}, content=b"ABCDEF" * 1000).json()["path"]
_u2 = _c4.post("/api/upload", params={"filename": "class.mp3"}, content=b"ABCDEF" * 1000).json()["path"]
_u3 = _c4.post("/api/upload", params={"filename": "class.mp3"}, content=b"other").json()["path"]
ok(_u1 == _u2 != _u3 and len(list((config.DATA_DIR / "uploads").glob("*class.mp3"))) >= 2
   and not list((config.DATA_DIR / "uploads").glob(".*.part")), "آپلود دوبارهٔ همان فایل همان مسیر را می‌دهد (فایل تکراری نمی‌ماند)")
_api4.jobs["s1"] = {"id": "s1", "source": "x", "status": "running", "stage": "", "chunks": 0, "t": 0, "pct": None, "log": []}
ok(_c4.post("/api/stop/s1").status_code == 200 and _api4.jobs["s1"]["cancel"] is True, "API: درخواست توقف ثبت شد")
_pg = _api4._progress(_api4.jobs["s1"])
try:
    _pg("x", "y"); ok(False, "")
except _pp.Stopped:
    _pg("پایان", "z")
    ok(_api4.jobs["s1"]["log"] == ["z"], "توقف فقط یک‌بار اعمال می‌شود (پیام پایان کار هنوز ثبت می‌شود)")
del _api4.jobs["s1"]
ok(_c4.post("/api/stop/nope").status_code == 404, "API: توقف کار ناموجود => 404")

# خروجی Word
import docx_export
def _docx_text(b):
    z = _zf.ZipFile(_io.BytesIO(b))
    ok(z.testzip() is None and {"[Content_Types].xml", "word/document.xml", "word/styles.xml"} <= set(z.namelist()), "docx: ساختار فایل درست است")
    x = z.read("word/document.xml").decode("utf-8")
    _md.parseString(x); _md.parseString(z.read("word/styles.xml"))
    return x
_b, _nm = docx_export.export([str(_long), "telegram:9191"], times=True)
_x = _docx_text(_b)
ok("long_lecture" in _x and "«Neda»" in _x and "[00:20]" in _x and "جملهٔ شمارهٔ 5" in _x and "ویس 1 دربارهٔ امتحان" in _x
   and _x.count('w:val="Heading1"') == 2 and _x.count('w:val="Heading2"') == 6 and "<w:bidi/>" in _x and _nm.endswith(".docx"),
   "خروجی Word: عنوان هر فایل، زیرعنوان هر ویس، زمان جمله‌ها، راست‌به‌چپ")
_b, _nm = docx_export.export([str(_long)], times=False)
_x = _docx_text(_b)
ok("[00:" not in _x and "جملهٔ شمارهٔ 0 جملهٔ شمارهٔ 1" in _x and _nm == "long lecture.docx", f"خروجی Word بدون زمان: جمله‌ها پاراگراف شدند ({_nm})")
(config.TRANSCRIPT_DIR / "bad.json").write_text("{}", encoding="utf-8")
_r = _c4.post("/api/export_docx", json={"sources": None, "times": True})
ok(_r.status_code == 200 and _r.content[:2] == b"PK" and "filename*=UTF-8''" in _r.headers["content-disposition"], "API: خروجی Word همهٔ کتابخانه")
ok(_c4.post("/api/export_docx", json={"sources": ["nope"]}).status_code == 400, "API: خروجی بدون محتوای انتخاب‌شده => 400")
_docx_text(docx_export.build([{"source": "x\x01<&>", "title": "عنوان <ناجور> & \x07"}]))
ok(True, "docx: نویسه‌های خاص و کنترلی فایل را خراب نمی‌کنند")
_cv.transcriber.transcribe = _cvo
(_pp.transcriber.download, _pp.transcriber.transcribe, _pp._audio_seconds, _ix.add_chunks, _llm.ollama_up, config.EMBED_PROVIDER) = _svp

# ---------- رفع ایرادهای جستجو (۱۴۰۵/۰۹/۱۸): رتبه، زبان پاسخ، جملهٔ بریده، واژهٔ انگلیسی ----------
ok(search.answer_lang("کفش دوزک به انگلیسی چی میشه؟").startswith("Persian") and search.answer_lang("where is the avocado?") == "English",
   "زبان پاسخ از روی پرسش (فارسی => فارسی، حتی اگر بخش‌ها انگلیسی باشند)")
ok("{lang}" in search.ANSWER_USER and "لیدی باگ" in search.ANSWER_USER, "پرامپت پاسخ: زبان صریح + واژهٔ انگلیسی با حروف فارسی")
_ctxfa = "معلم میگه این لیدی باگ هست یعنی کفش دوزک و این هم سیب هست بچه ها تکرار کنید لیدی باگ لیدی باگ"
ok(search._grounded("کفش دوزک به انگلیسی Ladybug گفته می‌شود و معلم آن را تکرار می‌کند [1]", _ctxfa),
   "واژهٔ انگلیسی (Ladybug) در پاسخ به ویدیوی فارسی، پاسخ را «از بیرون» نمی‌کند")
ok(not search._grounded("پایتخت فرانسه پاریس است و برج ایفل در آنجا قرار دارد و جمعیت زیادی دارد", _ctxfa), "پاسخ از دانش بیرونی هنوز رد می‌شود")
# قطعه‌های همسایه
_nb_src = "https://co.ir/neighbors.mp4"
_segs_nb = [{"start": i * 10.0, "end": i * 10.0 + 9, "text": f"جملهٔ {i} دربارهٔ موضوع {'کفش دوزک' if i == 5 else 'دیگر'} ادامه دارد"} for i in range(12)]
indexer.add_chunks(indexer.chunk_transcript(_segs_nb, _nb_src, "neighbors", "fa", max_chars=120, overlap=1))
search._bm25["n"] = -1
_nbs = sorted((d["payload"] for d in search._all_docs()["docs"] if d["payload"]["source_url"] == _nb_src), key=lambda x: x["start"])
_mid = _nbs[len(_nbs) // 2]
_full = search._with_context(_mid)
_nums = re.findall(r"جملهٔ (\d+) ", _full)
_sp = lambda t: re.sub(r"\s+", " ", t).strip()
ok(_sp(_mid["text"]) in _sp(_full) and _nums[0] < "6" and "11" in _nums and "کفش دوزک" in _full and len(_nums) == len(set(_nums)),
   "به LLM قطعهٔ قبل و بعد هم داده می‌شود (بدون تکرار هم‌پوشانی)")
_sv_nb = config.ANSWER_NEIGHBORS; config.ANSWER_NEIGHBORS = 0
ok(search._with_context(_mid) == _mid["text"], "ANSWER_NEIGHBORS=0: فقط خود قطعه")
config.ANSWER_NEIGHBORS = _sv_nb
ok(search._trim_overlap("الف ب جملهٔ مشترک طولانی اینجا", "جملهٔ مشترک طولانی اینجا و ادامه") == " و ادامه", "حذف بخش تکراری بین دو قطعه")
# امتیاز بدون Reranker: کسینوسی + پاداش BM25؛ پاسخ فرضی LLM در امتیاز نیست
_re2, search._reranker = config.RERANK_ENABLED, None
config.RERANK_ENABLED = False
_hh = [{"id": "a", "payload": {}}, {"id": "b", "payload": {}}]
_o = search._rerank("q", [dict(x) for x in _hh], {"a": 0.50, "b": 0.48}, {"b": 1.0})
ok(_o[0]["id"] == "b" and abs(_o[0]["score"] - (0.48 + config.LEX_BONUS)) < 1e-6, "تطبیق واژه (BM25) رتبه را بالا می‌برد")
_fc_h = llm.chat
llm.chat = lambda user, *a, **k: '{"rewritten":"زز","translation":"qq","hypothetical_answer":"جملهٔ 7 دربارهٔ موضوع دیگر ادامه دارد"}' if "Produce JSON" in user else _fc_h(user, *a, **k)
_hx = search.retrieve("نامربوط کاملاً عجیب", "hybrid_rerank", 5, expand=True, sources=[_nb_src])
ok(all(h["score"] < 0.9 for h in _hx), f"سندی که فقط شبیه «پاسخ فرضی» LLM است امتیاز کامل نمی‌گیرد ({_hx[0]['score']:.2f})")
llm.chat = _fc_h
config.RERANK_ENABLED = _re2

# واژهٔ انگلیسی که در رونوشت با حروف فارسی آمده (آیس کریم) و پرسش با معادل فارسی (بستنی)
ok(textutils.tokenize("آیس کریم") == textutils.tokenize("ایس کریم"), "نرمال‌سازی: آ = ا")
ok(not search._grounded("ایس کریم [1]", "بچه ها امروز رنگ ها رو یاد میگیریم قرمز آبی سبز"),
   "پاسخ کوتاهی که در متن ویدیو نیست رد می‌شود (قبلاً هر پاسخ زیر ۴ کلمه پذیرفته می‌شد)")
ok(search._grounded("ایس کریم [1]", "بریم با هم روی تصاویر تمرین کنیم آیس کریم آیس کریم"), "پاسخ کوتاه موجود در متن پذیرفته می‌شود")
ok(search._grounded("Ice cream [1]", "بریم با هم روی تصاویر تمرین کنیم آیس کریم"), "پاسخ انگلیسی کوتاه برای متن فارسی رد نمی‌شود")
_ic_src = "https://co.ir/vocab.mp4"
indexer.add_chunks(indexer.chunk_transcript([{"start": 0.0, "end": 9.0, "text": "سلام بچه ها امروز حروف الفبا رو یاد میگیریم"},
    {"start": 10.0, "end": 19.0, "text": "بریم با هم روی تصاویر تمرین کنیم آیس کریم آیس کریم"},
    {"start": 20.0, "end": 29.0, "text": "این هم اپل هست اپل یعنی سیب"}], _ic_src, "vocab", "fa", max_chars=40, overlap=0))
search._bm25["n"] = -1
_fc_i = llm.chat
llm.chat = lambda user, *a, **k: ('{"rewritten":"بستنی در زبان انگلیسی چه می‌شود","translation":"What is ice cream in English",'
    '"persian_spelling":"آیس کریم","hypothetical_answer":"بستنی به انگلیسی آیس کریم است"}') if "Produce JSON" in user else _fc_i(user, *a, **k)
ok("persian_spelling" in search.EXPAND_PROMPT and "آیس کریم" in search.expand_query("بستنی انگلیسی چی میشه"), "گسترش پرسش: واژهٔ انگلیسی با حروف فارسی")
_re3, config.RERANK_ENABLED, search._reranker = config.RERANK_ENABLED, False, None
_hi = search.retrieve("بستنی انگلیسی چی میشه", "hybrid_rerank", 3, expand=True, sources=[_ic_src])
config.RERANK_ENABLED = _re3
ok(_hi and "آیس کریم" in _hi[0]["payload"]["text"], f"«بستنی انگلیسی چی میشه» => بخش «آیس کریم» رتبهٔ ۱ ({_hi[0]['payload']['text'][:30] if _hi else ''})")
llm.chat = _fc_i
_so = search._sources([{"id": "x", "score": 0.5, "payload": _mid}], "q")[0]
ok(len(_so["full"]) > len(_mid["text"]) >= len(_so["snippet"]) and "کفش دوزک" in _so["full"], "دکمهٔ «بیشتر»: کل قطعه + قبل و بعد (نه همان ۳۰۰ نویسه)")

# ---------- v4: واژه‌های انگلیسیِ فارسی‌نوشته در ایندکس + qwen3-embedding با بانک جدا ----------
import vocab
_sv_v = (config.LLM_PROVIDER, llm.chat, config.VOCAB_ALIASES)
config.LLM_PROVIDER, config.VOCAB_ALIASES = "ollama", True
_vcalls = []
def _vocab_chat(user, *a, **k):
    if "English words/phrases written in Persian letters" in user:
        _vcalls.append(user)
        return ('{"1": [["آیس کریم", "ice cream", "بستنی"], ["سوپرمن", "superman", ""], ["ماشین", "ماشین", "car"]],'
                ' "2": [["اپل", "apple", "سیب"]], "3": []}')
    return fake_chat(user, *a, **k)
llm.chat = _vocab_chat
_al = vocab.find_aliases(["بریم با هم تمرین کنیم آیس کریم آیس کریم", "این هم اپل هست", "سلام بچه ها"])
ok(_al == [[["آیس کریم", "ice cream", "بستنی"]], [["اپل", "apple", "سیب"]], []],
   f"واژه‌ها: فقط واژهٔ فارسی‌نوشتهٔ موجود در متن با شکل انگلیسی لاتین (ساختگی و نامعتبر حذف شد) {_al}")
ok(vocab.index_text("متن", {"aliases": _al[0]}).endswith("آیس کریم = ice cream = بستنی") and vocab.index_text("متن", {}) == "متن",
   "خط واژه‌ها فقط به متن ایندکس اضافه می‌شود")
_vsrc = "https://co.ir/abc_vocab.mp4"
_vch = indexer.chunk_transcript([{"start": 0.0, "end": 9.0, "text": "بریم با هم تمرین کنیم آیس کریم آیس کریم"},
                                 {"start": 10.0, "end": 19.0, "text": "این هم اپل هست"}, {"start": 20.0, "end": 29.0, "text": "سلام بچه ها"}],
                                _vsrc, "abc", "fa", max_chars=10, overlap=0)
indexer.add_chunks(_vch)
_vp = [p_.payload for p_ in indexer.client().store[config.COLLECTION].values() if p_.payload["source_url"] == _vsrc]
ok(len(_vp) == 3 and any(x["extra"].get("aliases") == [["آیس کریم", "ice cream", "بستنی"]] for x in _vp)
   and all("ice cream" not in x["text"] for x in _vp), "ایندکس: واژه‌ها در payload، متن اصلی رونوشت دست‌نخورده")
search._bm25["n"] = -1
for _qq in ("ice cream", "بستنی"):
    _hb = search.retrieve(_qq, "bm25", 3, expand=False, sources=[_vsrc])
    ok(_hb and "آیس کریم" in _hb[0]["payload"]["text"], f"جستجوی «{_qq}» => قطعهٔ «آیس کریم»")
_hd = search.retrieve("بستنی", "dense", 3, expand=False, sources=[_vsrc])
ok(_hd and "آیس کریم" in _hd[0]["payload"]["text"], "جستجوی برداری «بستنی» => قطعهٔ «آیس کریم» (واژه‌ها در بردار)")
_n_before = len(_vcalls); indexer.add_chunks(_vch)
ok(len(_vcalls) == _n_before, "قطعه‌ای که واژه‌هایش پیدا شده دوباره به LLM داده نمی‌شود")
_ctxv = f"[1] (speech)\nبریم با هم تمرین کنیم آیس کریم\n({vocab.alias_line({'aliases': _al[0]})})"
ok(search._grounded("Ice cream [1]", _ctxv) and search._grounded("بستنی به انگلیسی ice cream است [1]", _ctxv), "پاسخ «ice cream» از متن ویدیو حساب می‌شود")
config.VOCAB_ALIASES = False; _n_before = len(_vcalls)
indexer.add_chunks(indexer.chunk_transcript([{"start": 0.0, "end": 9.0, "text": "آیس کریم دوباره"}], "https://co.ir/off.mp4", "off", "fa"))
ok(len(_vcalls) == _n_before, "VOCAB_ALIASES=0: بدون درخواست LLM")
config.VOCAB_ALIASES = True
llm.chat = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down"))
_dn = [indexer.Chunk("آیس کریم", "speech", "x")]
ok(vocab.enrich(_dn) == 0 and "aliases" not in _dn[0].extra, "LLM در دسترس نیست => ایندکس ادامه می‌یابد و دفعهٔ بعد دوباره امتحان می‌شود")
ok(not vocab.wanted("voice") and vocab.wanted("visual") and vocab.wanted("speech") and not vocab.wanted("text"),
   "پیش‌فرض: گفتار ویدیو/صوت و تصویرها (نه ویس‌های چت)")
llm.chat = _vocab_chat

# qwen3-embedding: دستور پرسش، بانک جدا، reindex
ok(config.collection_for("ollama:bge-m3") == "media_rag" and config.collection_for("ollama:qwen3-embedding:0.6b") == "media_rag__ollama-qwen3-embedding-0-6b",
   "هر مدل embedding بانک خودش را دارد؛ bge-m3 همان بانک قبلی")
_sv_e = (config.EMBED_MODEL, config.COLLECTION)
_seen_in = []
_orig_enc = indexer.embedder().encode
indexer.embedder().encode = lambda texts, **k: (_seen_in.extend(texts), _orig_enc(texts, **k))[1]
config.EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
indexer.embed_query("بستنی"); indexer.embed(["سند"])
ok(_seen_in[0].startswith("Instruct:") and _seen_in[0].endswith("Query: بستنی") and _seen_in[1] == "سند",
   "qwen3-embedding: پرسش با Instruct/Query، سند بدون پیشوند")
config.EMBED_MODEL = "BAAI/bge-m3"; _seen_in.clear(); indexer.embed_query("بستنی")
ok(_seen_in == ["بستنی"], "bge-m3: بدون پیشوند (مثل قبل)")
config.EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
_old = _sv_e[1]; config.COLLECTION = config.collection_for(config.embed_id())
_nold = len(indexer.client().store[_old])
_msg = indexer.need_reindex()
ok("python reindex.py" in _msg and _old in _msg, "مدل عوض شد و بانکش خالی است => پیام راهنمای reindex")
try:
    search.retrieve("بستنی", "hybrid", 5, expand=False); _rz = False
except RuntimeError as e:
    _rz = "reindex" in str(e)
ok(_rz, "جستجو با بانک خالی مدل جدید خطای روشن می‌دهد، نه «صحبت نشده»")
import reindex as _rx
_nv = len(_vcalls); _rx.main([])
ok(len(indexer.client().store[config.COLLECTION]) == _nold and set(indexer.client().store[config.COLLECTION]) == set(indexer.client().store[_old])
   and indexer.need_reindex() == "", "reindex: همهٔ قطعه‌ها با همان شناسه در بانک مدل جدید")
search._bm25["n"] = -1
ok(search.retrieve("بستنی", "hybrid", 3, expand=False, sources=[_vsrc]), "بعد از reindex جستجو با مدل جدید کار می‌کند")
indexer.delete_source(_vsrc)
ok(not any(p_.payload["source_url"] == _vsrc for n_ in (_old, config.COLLECTION) for p_ in indexer.client().store[n_].values()),
   "حذف یک منبع از بانک همهٔ مدل‌ها")
del indexer.client().store[config.COLLECTION]
config.EMBED_MODEL, config.COLLECTION = _sv_e
indexer.embedder().encode = _orig_enc
search._bm25["n"] = -1
# reindex در همان بانک: ویدیوی قدیمی (بدون واژه) واژه‌دار می‌شود
_oldc = indexer.Chunk("تمرین آیس کریم قدیمی", "speech", "https://co.ir/old_video.mp4", extra={})
config.VOCAB_ALIASES = False; indexer.add_chunks([_oldc]); config.VOCAB_ALIASES = True
llm.chat = lambda user, *a, **k: '{"1": [["آیس کریم", "ice cream", "بستنی"]]}' if "Persian letters" in user else fake_chat(user, *a, **k)
ok(indexer.need_reindex() == "" and indexer.reindex() > 0 and any(p_.payload["extra"].get("aliases") for p_ in indexer.client().store[config.COLLECTION].values()
   if p_.payload["source_url"] == "https://co.ir/old_video.mp4"), "reindex بدون بانک دیگر: واژه‌ها به ویدیوهای قبلی اضافه می‌شود")
(config.LLM_PROVIDER, llm.chat, config.VOCAB_ALIASES) = _sv_v
search._bm25["n"] = -1

# اسکرین‌شات کاربر: گفتار نامربوط ۰.۵۵۳ بالاتر از تصویری که «Ice cream» دارد (۰.۴۶۶)
_re4, config.RERANK_ENABLED, search._reranker = config.RERANK_ENABLED, False, None
_hs = [{"id": "sp", "payload": {"text": "ولی داخل آی یه خط صافه و یه نقطه بالاش خب چه صدایی تولید میکنه", "extra": {}}},
       {"id": "im", "payload": {"text": "Alphabet Learning Chart\nOn-screen text: Ii Ice cream Insect Jj Juice", "extra": {}}}]
_o = search._rerank("بستنی انگلیسی چی میشه", _hs, {"sp": 0.553, "im": 0.466}, {}, ["ice cream", "بستنی", "آیس کریم"])
ok(_o[0]["id"] == "im" and _o[0]["score"] > 0.7, f"قطعه‌ای که خود واژه (Ice cream) را دارد اول می‌آید ({_o[0]['id']} {_o[0]['score']:.2f})")
ok(not search._term_hit(["cream"], {"text": "icecreamy", "extra": {}}) and search._term_hit(["آیس کریم"], {"text": "تمرین ایس کریم", "extra": {}})
   and search._term_hit(["بستنی"], {"text": "x", "extra": {"aliases": [["آیس کریم", "ice cream", "بستنی"]]}}),
   "تطبیق دقیق: با مرز واژه، آ=ا، و خط واژه‌های ایندکس")
config.RERANK_ENABLED = _re4
_fc5 = llm.chat
llm.chat = lambda user, *a, **k: ('{"rewritten":"بستنی به انگلیسی","translation":"ice cream in English","key_terms":["ice cream","بستنی","آیس کریم"],'
                                  '"persian_spelling":"آیس کریم","hypothetical_answer":"x"}') if "Produce JSON" in user else _fc5(user, *a, **k)
search._exp_cache.clear(); search._expand("بستنی انگلیسی چی میشه")
ok(search._last_hypo["terms"][:3] == ["ice cream", "بستنی", "آیس کریم"] and "key_terms" in search.EXPAND_PROMPT, "گسترش پرسش: واژه‌های کلیدی دوزبانه")
llm.chat = _fc5
ok(config._rel("data") == config.HERE / "data" and config._rel(_pl.Path(config.DATA_DIR)) == _pl.Path(config.DATA_DIR),
   "مسیر نسبی از پوشهٔ برنامه حساب می‌شود (اجرا از VS Code یا پوشهٔ دیگر همان بانک را می‌بیند)")

# reindex متوقف شد و دوباره اجرا شد: واژه‌های پیداشده دوباره از LLM پرسیده نمی‌شوند
_sv_r = (config.LLM_PROVIDER, llm.chat, config.VOCAB_ALIASES, config.EMBED_MODEL, config.COLLECTION)
config.LLM_PROVIDER, config.VOCAB_ALIASES = "ollama", True
_rc = []
llm.chat = lambda user, *a, **k: (_rc.append(1), '{"1": [["آیس کریم", "ice cream", "بستنی"]]}')[1] if ("Persian letters" in user and "catch false alarms" not in user) else fake_chat(user, *a, **k)
_src_r = "https://co.ir/resume_reindex.mp4"
config.VOCAB_ALIASES = False
indexer.add_chunks([indexer.Chunk(f"تمرین آیس کریم شمارهٔ {i}", "speech", _src_r, start=float(i)) for i in range(4)])
config.VOCAB_ALIASES = True
config.EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"; config.COLLECTION = config.collection_for(config.embed_id())
_nsp = sum(1 for p_ in indexer.client().store[_sv_r[4]].values() if p_.payload["kind"] == "speech" and "aliases" not in (p_.payload.get("extra") or {}))
indexer.reindex(_sv_r[4], log=lambda *a: None); _first = len(_rc)
indexer.reindex(_sv_r[4], log=lambda *a: None)
ok(_first > 0 and len(_rc) == _first, f"اجرای دوبارهٔ reindex: واژه‌های قبلاً پیداشده دوباره به LLM داده نمی‌شوند ({_first} => {len(_rc)})")
del indexer.client().store[config.COLLECTION]
(config.LLM_PROVIDER, llm.chat, config.VOCAB_ALIASES, config.EMBED_MODEL, config.COLLECTION) = _sv_r
search._bm25["n"] = -1

# فیلتر تلفظی (خروجی واقعی reindex کاربر: مدل کوچک «از = from»، «رنگ = color» را هم انگلیسی حساب کرده بود)
_good = [("آیس کریم", "ice cream"), ("لیدی باگ", "ladybug"), ("ارتیکل", "article"), ("یو ان نمبر", "un number"), ("تیچر", "teacher"), ("لمپ", "lamp")]
_bad = [("از", "from"), ("سفید", "white"), ("دقت کنید", "care"), ("رنگ", "color"), ("جاگذاری", "geography"), ("بستنی", "ice cream"), ("چکار", "check")]
ok(all(vocab.sounds_like(a, b) for a, b in _good) and not any(vocab.sounds_like(a, b) for a, b in _bad),
   "فیلتر تلفظی: فقط واژهٔ انگلیسیِ فارسی‌نوشتهٔ واقعی پذیرفته می‌شود، نه ترجمهٔ واژهٔ فارسی")
ok(vocab.clean([["از", "from", ""], ["آیس کریم", "ice cream", "بستنی"]]) == [["آیس کریم", "ice cream", "بستنی"]]
   and "from" not in vocab.alias_line({"aliases": [["از", "from", ""], ["آیس کریم", "ice cream", "بستنی"]]}),
   "واژه‌های اشتباهِ ذخیره‌شدهٔ قبلی هم موقع جستجو کنار گذاشته می‌شوند")

ok(search.highlight_terms("بستنی انگلیسی چی میشه؟", ["ice cream", "بستنی", "آیس کریم"]) == ["بستنی", "انگلیسی", "ice cream", "آیس کریم"],
   "واژه‌های پررنگ: واژه‌های محتوایی پرسش (بدون «چی/میشه») + واژه‌های کلیدی دوزبانه")
_stx = {}
search.retrieve("دقت GPT در جدول", "hybrid", 3, expand=False, stats=_stx)
ok("gpt" in _stx.get("terms", []) and "در" not in _stx["terms"], "واژه‌های پررنگ همراه آمار جستجو به سایت فرستاده می‌شود")

# «بستنی به انگلیسی چی میشه؟» => پاسخ با حروف لاتین: ice cream (آیس کریم)
_svh = list(search._last_hypo.get("terms") or [])
search._last_hypo["terms"] = ["ice cream", "بستنی", "آیس کریم"]
ok(search.english_forms("بستنی انگلیسی چی میشه", "آیس کریم [1]", []) == "ice cream (آیس کریم) [1]", "پاسخ فارسی‌نوشته => شکل لاتین هم اضافه شد")
ok(search.english_forms("بستنی انگلیسی چی میشه", "ایس کریم [1]", [{"payload": {"extra": {"aliases": [["آیس کریم", "ice cream", "بستنی"]]}}}]).startswith("ice cream (ایس کریم)"),
   "جفت از واژه‌های ذخیره‌شدهٔ همان بخش (آ=ا)")
ok(search.english_forms("بستنی چیه", "آیس کریم [1]", []) == "آیس کریم [1]" and
   search.english_forms("بستنی انگلیسی چی میشه", "به انگلیسی ice cream است [1]", []) == "به انگلیسی ice cream است [1]",
   "پرسش دربارهٔ انگلیسی نیست یا شکل لاتین از قبل هست => دست نمی‌خورد")
search._last_hypo["terms"] = ["from", "از"]
ok(search.english_forms("از به انگلیسی", "از [1]", []) == "از [1]", "جفت بی‌ربط (از = from) با فیلتر تلفظی رد می‌شود")
search._last_hypo["terms"] = _svh
ok("LATIN letters" in search.ANSWER_USER, "پرامپت پاسخ: واژهٔ انگلیسی با حروف لاتین")
_fc6 = llm.chat
llm.chat = lambda user, *a, **k: ('{"rewritten":"بستنی به انگلیسی","translation":"ice cream in English","key_terms":["ice cream","بستنی","آیس کریم"],'
                                  '"persian_spelling":"آیس کریم","hypothetical_answer":"x"}') if "Produce JSON" in user else "آیس کریم [1]"
_cs = llm.chat_stream; llm.chat_stream = lambda *a, temperature=None, **k: iter(["آیس ", "کریم ", "[1]"])
_pv6 = config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
_src_ic = "https://co.ir/vocab_ans.mp4"
indexer.add_chunks([indexer.Chunk("بریم با هم روی تصاویر تمرین کنیم آیس کریم آیس کریم یعنی بستنی", "speech", _src_ic)])
search._bm25["n"] = -1
_ra = search.answer("بستنی انگلیسی چی میشه", sources=[_src_ic])
ok(_ra["answer"].startswith("ice cream (آیس کریم)"), f"پاسخ نهایی در سایت: {_ra['answer']}")
llm.chat, llm.chat_stream = _fc6, _cs
config.LLM_PROVIDER = _pv6

# واژه‌های انگلیسی تصویر با ترجمهٔ فارسی (Ice cream = بستنی) + منوی واژه‌های پرتکرار
_sv7 = (config.LLM_PROVIDER, llm.chat)
config.LLM_PROVIDER = "ollama"
def _vis_chat(user, *a, **k):
    if "describe images or video frames" in user:
        return ('{"1": [["آیس کریم", "Ice cream", "بستنی"], ["لمپ", "Lamp", "چراغ"], ["چارت", "chart", "نمودار"], '
                '["سوپرمن", "Superman", "ابرمرد"], ["اینسکت", "Insect", "Insect"]]}')
    if "English words/phrases written in Persian letters" in user:
        return '{"1": [["آیس کریم", "ice cream", "بستنی"]]}'
    return fake_chat(user, *a, **k)
llm.chat = _vis_chat
_al_v = vocab.find_aliases(["Alphabet Learning Chart\nOn-screen text: Ii Ice cream Insect Jj Juice Lamp"], "en")
ok(_al_v == [[["آیس کریم", "ice cream", "بستنی"], ["لمپ", "lamp", "چراغ"]]],
   f"تصویر: واژهٔ انگلیسی روی صفحه + ترجمهٔ فارسی (واژهٔ کلی chart، واژهٔ نبودهٔ Superman و ترجمهٔ لاتین رد شد) {_al_v}")
_wsrc = "https://co.ir/wordfreq_lesson.mp4"
import pipeline as _pp7
(config.TRANSCRIPT_DIR / f"{_pp7.media_key(_wsrc)}.json").write_text(json.dumps({"segments": [
    {"start": 0, "end": 5, "text": "سلام بچه ها امروز آیس کریم یاد میگیریم"}, {"start": 5, "end": 9, "text": "آیس کریم یعنی بستنی بچه ها"},
    {"start": 9, "end": 12, "text": "بستنی خوشمزه است و آیس کریم رو تکرار کنید"}]}, ensure_ascii=False), encoding="utf-8")
indexer.add_chunks([indexer.Chunk("سلام بچه ها امروز آیس کریم یاد میگیریم آیس کریم یعنی بستنی", "speech", _wsrc),
                    indexer.Chunk("Alphabet Learning Chart\nOn-screen text: Ii Ice cream Insect Lamp", "visual", _wsrc, start=3.0, frame_path="f.jpg")])
_pv = [p_.payload for p_ in indexer.client().store[config.COLLECTION].values() if p_.payload["source_url"] == _wsrc and p_.payload["kind"] == "visual"]
ok(_pv and ["لمپ", "lamp", "چراغ"] in _pv[0]["extra"]["aliases"], "ایندکس تصویر: واژه‌های انگلیسی با ترجمه در payload")
search._bm25["n"] = -1
_hv = search.retrieve("چراغ", "bm25", 3, expand=False, sources=[_wsrc])
ok(_hv and _hv[0]["payload"]["kind"] == "visual", "جستجوی فارسی «چراغ» => تصویری که Lamp دارد")
_so7 = search._sources(_hv[:1], "چراغ")[0]
ok(["لمپ", "lamp", "چراغ"] in _so7["aliases"], "منبع تصویر در سایت: واژه‌ها و ترجمه‌ها هم فرستاده می‌شود")
import wordfreq
_wf = wordfreq.word_freq(_wsrc, 10)
_wd = dict(_wf["words"])
ok(_wd.get("بستنی") == 2 and "ها" not in _wd and "یعنی" not in _wd and _wf["total"] > _wf["content_words"] > 0,
   f"واژه‌های پرتکرار بدون واژه‌های ایست: {_wf['words'][:5]}")
_en = {e["en"]: e for e in _wf["english"]}
ok(_en.get("ice cream", {}).get("speech") == 3 and _en["ice cream"]["visual"] == 1 and _en["ice cream"]["meaning"] == "بستنی"
   and _en.get("lamp", {}).get("visual") == 1, f"واژه‌های انگلیسی ویدیو با ترجمه و تعداد تکرار در گفتار/تصویر: {_wf['english'][:2]}")
_rq = _c4.get("/api/wordfreq", params={"source": _wsrc})
ok(_rq.status_code == 200 and _rq.json()["english"] and _rq.json()["words"], "API: واژه‌های پرتکرار یک محتوا")
(config.LLM_PROVIDER, llm.chat) = _sv7

# v4.6: اشیای فریم (ladybug = کفشدوزک)، پیوند تصویر و گفتار (insect => اینسکت)، فریم‌های بیشتر، --fresh-words
_c46 = indexer.visual_to_chunk({"kind": "scene", "title": "", "scene_description": "یک کفشدوزک روی برگ", "time": 4.0,
                                "objects": [["ladybug", "کفشدوزک"], ["leaf", "برگ"], [""]]}, "u", "t", "fa")
ok("ladybug = کفشدوزک" in _c46.text and "leaf = برگ" in _c46.text, f"قطعهٔ تصویر: اسم انگلیسی و فارسی اشیا {_c46.text!r}")
_x1 = indexer.Chunk("حرف آی مثل اینسکت یعنی حشره و آیس کریم و بستنی", "speech", "src_x")
_x2 = indexer.Chunk("[scene] \nاشیا / Objects: insect = حشره; ladybug = کفشدوزک\nOn-screen text: Insect", "visual", "src_x", start=2.0)
_x3 = indexer.Chunk("اینسکت در منبع دیگر", "speech", "src_y")
_x1.extra["aliases"] = [["آیس کریم", "ice cream", "بستنی"]]
_chg = vocab.cross_link([_x1, _x2, _x3])
ok(_chg == {0} and ["اینسکت", "insect", "حشره"] in _x1.extra["aliases"] and len(_x1.extra["aliases"]) == 2
   and "aliases" not in _x3.extra, f"پیوند تصویر و گفتار: insect تصویر => «اینسکت» گفتار همان ویدیو {_x1.extra}")
ok(not vocab.cross_link([indexer.Chunk("بستنی خوردیم و برگشتیم", "speech", "z"),
                         indexer.Chunk("Objects: insect = حشره; table = میز", "visual", "z")]),
   "پیوند تصویر و گفتار: واژهٔ فارسی معمولی به انگلیسی وصل نمی‌شود")
# باگ e2e (ویدیوی TF-IDF): واژه‌های رایج فارسی به واژه‌های انگلیسی اسکرین‌شات وصل می‌شدند («کنید = wikipedia»)
_badp = [["کنید", "wikipedia", ""], ["متن", "machine", ""], ["هستیم", "system", ""], ["صورت", "short", ""], ["نیست", "most", ""],
         ["ممنونم", "month", ""], ["موبایل", "valuable", ""], ["نمودار", "number", ""], ["بررسی", "appears", ""], ["یه سری", "measure", ""],
         ["کردن", "keyword", "کلمه کلیدی"]]
_goodp = [["آیس کریم", "ice cream", "بستنی"], ["اینسکت", "insect", "حشره"], ["کیورد", "keyword", "کلمه کلیدی"], ["پورتبل", "portable", ""]]
ok(vocab.clean(_badp + _goodp) == _goodp, f"واژه‌های رایج فارسی هرگز انگلیسی حساب نمی‌شوند (حتی واژه‌های ذخیره‌شدهٔ قبلی) {vocab.clean(_badp + _goodp)}")
_sp = indexer.Chunk("سلام بچه ها میتونین متن رو بررسی کنید ما منتظر نظراتتون هستیم و این نمودار رو هم ببینید سیستم ماشین", "speech", "src_t")
_vi = indexer.Chunk("[slide] Wikipedia machine learning system\nOn-screen text: Wikipedia, Machine, System, Number, Short, Most, Month\n"
                    "اشیا / Objects: chart = نمودار; system = سیستم", "visual", "src_t", start=5.0)
vocab.cross_link([_sp, _vi])
_spa = [a[1] for a in (_sp.extra.get("aliases") or [])]
ok(_spa == ["system"], f"پیوند تصویر و گفتار: فقط اشیای تصویر (system = سیستم)، نه هر واژهٔ روی صفحه یا واژهٔ رایج فارسی {_sp.extra}")
import visual_analyzer, more_frames
# سرعت (e2e: ۲۵ فریم ≈ ۶۳ دقیقه): فریم تکراریِ غیرپشت‌سرهم حذف و تعداد فریم متناسب با طول ویدیو
_dd = pathlib.Path(config.DATA_DIR) / "dedup"; _dd.mkdir(exist_ok=True)
_imgs = []
for _i, _g in enumerate([30, 200, 30, 120]):                 # فریم سوم همان فریم اول است (نمودار برگشته)
    _im = np.full((360, 640, 3), _g, np.uint8); cv2.putText(_im, f"S{_g}", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
    _pth = _dd / f"f{_i}.jpg"; cv2.imwrite(str(_pth), _im); _imgs.append((float(_i * 10), _pth))
_kept = visual_analyzer.dedup_frames(_imgs)
ok([t for t, _ in _kept] == [0.0, 10.0, 30.0], f"فریم‌های تکراری پیش از مدل تصویری حذف شدند {[t for t, _ in _kept]}")
ok(visual_analyzer.frame_budget(395) == 20 and visual_analyzer.frame_budget(30) == 4 and visual_analyzer.frame_budget(3 * 3600) == config.MAX_FRAMES_PER_VIDEO,
   "تعداد فریم متناسب با طول ویدیو (هر ۲۰ ثانیه یکی، حداقل ۴، حداکثر سقف)")
_fsrc = "https://co.ir/frames_lesson.mp4"
_fd = config.FRAMES_DIR / _pp7.media_key(_fsrc)
_fd.mkdir(parents=True, exist_ok=True)
for _t in (0, 2, 4, 6, 8, 10):
    (_fd / f"f_{_t:06d}.jpg").write_bytes(b"x")
ok([t for t, _ in visual_analyzer.saved_frames(_fd)] == [0, 2, 4, 6, 8, 10]
   and len(visual_analyzer.pick_frames(visual_analyzer.saved_frames(_fd), 3)) == 3, "فریم‌های ذخیره‌شده روی دیسک و انتخاب یکنواخت")
_dbm = _pp7._db(); _dbm[_fsrc] = {"title": "درس فریم", "speech_chunks": 1, "visual_chunks": 1}; _pp7._save(_dbm)
indexer.add_chunks([indexer.Chunk("بچه ها این اینسکت هست", "speech", _fsrc, "درس فریم", 0, 5, "fa"),
                    indexer.Chunk("[scene] old frame lamp", "visual", _fsrc, "درس فریم", 2.0, 2.0, "fa", "f.jpg")])
_sv8 = visual_analyzer.analyze_frame
visual_analyzer.analyze_frame = lambda p: ({"kind": "scene", "title": "", "scene_description": "کفشدوزک",
                                            "objects": [["insect", "حشره"], ["ladybug", "کفشدوزک"]]} if p.name == "f_000004.jpg" else None)
_nf = more_frames.redo(_fsrc, _dbm[_fsrc], 6, log=lambda *_: None)
visual_analyzer.analyze_frame = _sv8
_pf = [p_.payload for p_ in indexer.client().store[config.COLLECTION].values() if p_.payload["source_url"] == _fsrc]
_vis8 = [p for p in _pf if p["kind"] == "visual"]
_sp8 = [p for p in _pf if p["kind"] == "speech"][0]
ok(_nf == 1 and len(_vis8) == 1 and "ladybug = کفشدوزک" in _vis8[0]["text"] and _vis8[0]["start"] == 4.0
   and "old frame" not in str(_vis8), "فریم‌های بیشتر: قطعه‌های تصویری قبلی جایگزین شد (گفتار دست نخورد)")
ok(any(a[1] == "insect" for a in _sp8["extra"].get("aliases", [])) and _pp7._db()[_fsrc]["visual_chunks"] == 1,
   f"فریم‌های بیشتر: گفتار همان ویدیو واژهٔ insect را گرفت {_sp8['extra']}")
search._bm25["n"] = -1
_h8 = search.retrieve("ladybug", "bm25", 3, expand=False, sources=[_fsrc])
ok(_h8 and _h8[0]["payload"]["kind"] == "visual", "جستجوی ladybug => فریم کفشدوزک")
_sv9 = (config.LLM_PROVIDER, llm.chat)
config.LLM_PROVIDER = "ollama"
_asked = []
def _fw_chat(user, *a, **k):
    if "catch false alarms" in user:
        return "{}"
    _asked.append(user)
    return '{"1": []}'
llm.chat = _fw_chat
indexer.reindex(config.COLLECTION, log=lambda *_: None)
_asked.clear()
indexer.reindex(config.COLLECTION, log=lambda *_: None)
_n_reuse = len(_asked)
indexer.reindex(config.COLLECTION, log=lambda *_: None, fresh_words=True)
ok(_n_reuse == 0 and len(_asked) > 0, f"reindex: پیش‌فرض واژه‌های قبلی را نگه می‌دارد؛ --fresh-words دوباره از LLM می‌پرسد ({_n_reuse}, {len(_asked)})")
_sp9 = [p_.payload for p_ in indexer.client().store[config.COLLECTION].values() if p_.payload["source_url"] == _fsrc and p_.payload["kind"] == "speech"][0]
ok(any(a[1] == "insect" for a in _sp9["extra"].get("aliases", [])), "بعد از --fresh-words هم پیوند تصویر و گفتار برمی‌گردد")
(config.LLM_PROVIDER, llm.chat) = _sv9
_r8 = _c4.post("/api/more_frames", json={"source": _fsrc, "max": 3})
ok(_r8.status_code == 200 and _r8.json()["status"] == "running", "API: فریم‌های بیشتر به‌صورت کار پس‌زمینه")
import time as _tm; _tm.sleep(1.0)

# v4.8: بررسی دوم واژه‌ها با جملهٔ اطراف («ریلی» در «جاده‌ای و ریلی» = rail فارسی، نه really)
_sv12 = (config.LLM_PROVIDER, llm.chat, config.VOCAB_VERIFY)
config.LLM_PROVIDER, config.VOCAB_VERIFY = "ollama", True
_vq = []
def _ver_chat(user, *a, **k):
    _vq.append(user)
    if "catch false alarms" in user:
        _ls = re.findall(r"^\[(\d+)\] (.*)$", user, re.M)
        return json.dumps({n: ("fa" if "ریلی" in line.split("|")[0] else "en") for n, line in _ls})
    return fake_chat(user, *a, **k)
llm.chat = _ver_chat
_v1 = indexer.Chunk("کالاهای خطرناک برای حمل جاده ای و ریلی هستند و بچه ها آیس کریم", "speech", "v48")
_v1.extra["aliases"] = [["ریلی", "really", "واقعا"], ["آیس کریم", "ice cream", "بستنی"]]
_v2 = indexer.Chunk("بدون واژه", "speech", "v48")
_dr = vocab.verify([_v1, _v2])
ok(_dr == 1 and _v1.extra["aliases"] == [["آیس کریم", "ice cream", "بستنی"]] and _v1.extra.get("aliases_checked")
   and "جاده" in _vq[0] and len(_vq) == 1, f"بررسی دوم: «ریلی» فارسی حذف شد، ice cream ماند، فقط یک درخواست کوتاه {_v1.extra}")
_vq.clear(); vocab.verify([_v1])
ok(not _vq, "واژه‌های بررسی‌شده دوباره پرسیده نمی‌شوند")
llm.chat = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down"))
_v3 = indexer.Chunk("ریلی", "speech", "v48"); _v3.extra["aliases"] = [["ریلی", "really", ""]]
vocab.verify([_v3])
ok(_v3.extra["aliases"] and not _v3.extra.get("aliases_checked"), "LLM خاموش: واژه دست نمی‌خورد و دفعهٔ بعد بررسی می‌شود")
llm.chat = _ver_chat
_vsrc = "https://co.ir/verify_words.mp4"
_sv13 = config.VOCAB_VERIFY; config.VOCAB_VERIFY = False
_c13 = indexer.Chunk("حمل جاده ای و ریلی", "speech", _vsrc); _c13.extra["aliases"] = [["ریلی", "really", ""]]
indexer.add_chunks([_c13]); config.VOCAB_VERIFY = _sv13
ok(indexer.check_words(log=lambda *_: None, dry_run=True) == 1 and [p_ for p_ in indexer.client().store[config.COLLECTION].values()
   if p_.payload["source_url"] == _vsrc and p_.payload["extra"].get("aliases")], "--check-words --dry: فقط فهرست، بانک دست نخورد")
ok(indexer.check_words(log=lambda *_: None) == 1 and not [p_ for p_ in indexer.client().store[config.COLLECTION].values()
   if p_.payload["source_url"] == _vsrc and p_.payload["extra"].get("aliases")], "reindex.py --check-words: واژهٔ اشتباه قبلی از بانک حذف شد")
(config.LLM_PROVIDER, llm.chat, config.VOCAB_VERIFY) = _sv12
ok(config.VOCAB_VERIFY is False, "بررسی دوم با LLM پیش‌فرض خاموش است (مدل‌های کوچک liquid را فارسی گرفتند)")

# فهرست سیاه: دکمهٔ «×» کنار واژه (ریلی = حمل ریلی، نه really)
ok(vocab.clean([["ریلی", "really", ""], ["آیس کریم", "ice cream", "بستنی"]]) == [["آیس کریم", "ice cream", "بستنی"]],
   "فهرست سیاه پیش‌فرض: «ریلی» = really نمایش/جستجو نمی‌شود")
_rb = _c4.post("/api/vocab_block", json={"fa": "تنک", "en": "tank"})
ok(_rb.status_code == 200 and vocab.clean([["تنک", "tank", "مخزن"], ["پورتبل", "portable", ""]]) == [["پورتبل", "portable", ""]]
   and vocab.is_blocked("تنك", "TANK"), "API «×»: واژه به فهرست سیاه رفت و بدون ساخت دوبارهٔ بانک از نتیجه‌ها حذف شد")
vocab.block("سی")
ok(not vocab.clean([["سی", "see", ""]]) and not vocab.clean([["سی", "sea", ""]]), "فهرست سیاه بدون معادل انگلیسی: همهٔ معادل‌های آن شکل")
_c4.post("/api/vocab_block", json={"fa": " "}).status_code == 400 or ok(False, "واژهٔ خالی پذیرفته نشود")

# API ارزیابی: فقط بازیابی (بدون LLM پاسخ) + همهٔ قطعه‌های یک محتوا
_rr = _c4.post("/api/retrieve", json={"question": "بستنی", "mode": "bm25", "k": 3})
ok(_rr.status_code == 200 and "ms" in _rr.json() and _rr.json()["hits"] and {"start", "end", "url", "score", "kind"} <= set(_rr.json()["hits"][0]),
   "API /api/retrieve: نتیجه با زمان شروع/پایان و مدت اجرا")
ok(_c4.post("/api/retrieve", json={"question": "x", "mode": "bad"}).status_code == 400, "API /api/retrieve: روش نامعتبر رد شد")
_ch = _c4.get("/api/chunks", params={"source": _wsrc}).json()
ok(_ch and _ch == sorted(_ch, key=lambda x: (x["start"], x["kind"])) and any(c["kind"] == "visual" for c in _ch),
   "API /api/chunks: قطعه‌های گفتار و تصویر یک محتوا به ترتیب زمان")

# باگ e2e: yt-dlp برای آپارات کار نمی‌کرد (Unable to extract og:title) => لینک mp4 از API خود آپارات
import transcriber as _tra
_sv14 = (_tra._aparat_api, _tra._download_direct)
_dl = []
_tra._aparat_api = lambda vh, url: {"data": {"attributes": {"title": "TF IDF چیست", "duration": 395, "file_link_all": [
    {"profile": "144p", "urls": ["https://persian19.asset.aparat.com/v/x-144p.mp4?wmsAuthSign=a"]},
    {"profile": "480p", "urls": ["https://persian19.asset.aparat.com/v/x-480p.mp4?wmsAuthSign=a", "https://caspian19.asset.aparat.com/v/x-480p.mp4?wmsAuthSign=a"]}]}}}
def _fake_direct(u, out_dir, tries=5):
    _dl.append(u)
    if "persian19" in u and "480p" in u:
        raise RuntimeError("HTTP 403")
    return pathlib.Path(out_dir) / "x.mp4", {"title": "x"}
_tra._download_direct = _fake_direct
_pa, _ia = _tra.download("https://www.aparat.com/v/kxp711v", pathlib.Path(config.DATA_DIR), need_video=True)
ok(_tra.aparat_hash("https://www.aparat.com/video/video/embed/videohash/kxp711v/vt/frame") == "kxp711v" and _ia["title"] == "TF IDF چیست"
   and _ia["format"] == "480p" and "caspian19" in _dl[-1] and _ia["duration"] == 395,
   f"آپارات بدون yt-dlp: لینک ۴۸۰ از API، سرور دوم وقتی اولی خطا داد {_ia}")
_dl.clear(); _tra.download("https://www.aparat.com/v/kxp711v", pathlib.Path(config.DATA_DIR), need_video=False)
ok(_dl and "144p" in _dl[0], "آپارات فقط صدا: کوچک‌ترین فایل دانلود می‌شود")
(_tra._aparat_api, _tra._download_direct) = _sv14

# v4.7: لینک صفحه => لینک ویدیو با ریجکس در HTML
import media_finder as _mf
_html = r'''<html><head><title>درس</title><meta property="og:video" content="https://cdn.x.ir/v/lesson1-720p.mp4"></head>
<body><div data-video-src="/media/lesson2_480p.mp4"></div>
<script>var p={"file":"https:\/\/cdn.x.ir\/v\/lesson1-360p.mp4","hls":"https:\u002F\u002Fcdn.x.ir\u002Fhls\u002Fmaster.m3u8?token=a&amp;b=1"};</script>
<iframe src="https://www.aparat.com/video/video/embed/videohash/AbC12/vt/frame"></iframe>
<script src="https://www.aparat.com/embed/XyZ9?data[rnddiv]=1"></script>
<a href="https://youtu.be/dQw4w9WgXcQ">yt</a> <img src="/img/poster.jpg"> <source src="/ads/preroll.mp4">
<a href="podcast/ep1.mp3?dl=1">قسمت ۱</a></body></html>'''
_rl = dict(_mf.regex_links(_html, "https://site.ir/course/1"))
ok("https://cdn.x.ir/hls/master.m3u8?token=a&b=1" in _rl and "https://site.ir/media/lesson2_480p.mp4" in _rl
   and "https://www.aparat.com/v/XyZ9" in _rl and "https://site.ir/course/podcast/ep1.mp3?dl=1" in _rl
   and not any("preroll" in u or "poster" in u for u in _rl), f"ریجکس: لینک escape‌شده در JSON، data-*، نسبی، embed آپارات، بدون تبلیغ/عکس {list(_rl)}")
_t, _cs = _mf.collect_candidates(_html, "https://site.ir/course/1")
_cu = [c["url"] for c in _cs]
ok("https://cdn.x.ir/v/lesson1-720p.mp4" in _cu and "https://cdn.x.ir/v/lesson1-360p.mp4" not in _cu
   and _cu.count("https://www.aparat.com/v/AbC12") == 1 and "https://www.youtube.com/watch?v=dQw4w9WgXcQ" in _cu
   and not any("youtu.be" in u or "embed" in u for u in _cu), f"کاندیدها: یک کیفیت از هر فایل، embed و لینک کوتاه یکسان {_cu}")
_sv10 = config.LINK_FINDER
config.LINK_FINDER = "regex"
ok(len(_mf.find_media("https://site.ir/course/1", _html)) == len(_cs), "LINK_FINDER=regex: بدون LLM همهٔ لینک‌ها")
config.LINK_FINDER = _sv10
# باگ e2e: روی صفحهٔ واقعی آپارات css، فونت و صفحهٔ اصلی «ویدیو» حساب می‌شدند (هر نشانی aparat.com)
_ap_html = """«html»«link rel="stylesheet" href="https://www.aparat.com/_next/static/css/7a190c58911378b2.css"»
«link rel="preload" href="https://www.aparat.com/_next/static/media/1fb34ecfad6f58d1-s.p.woff2"»«a href="https://tv.aparat.com/"»tv«/a»
«a href="https://www.aparat.com/"»home«/a»«a href="https://www.aparat.com/user/abc"»ch«/a»
«meta property="og:video" content="https://www.aparat.com/video/video/embed/videohash/kxp711v/vt/frame"»«/html»""".replace("«", chr(60)).replace("»", chr(62))
_apc = [c["url"] for c in _mf.collect_candidates(_ap_html, "https://www.aparat.com/v/kxp711v")[1]]
ok(_apc == ["https://www.aparat.com/v/kxp711v"], f"لینک‌یاب: css/فونت/صفحهٔ اصلی آپارات رد شد، فقط خود ویدیو {_apc}")
ok(_mf._is_media("https://www.youtube.com/watch?v=dQw4w9WgXcQ") and not _mf._is_media("https://www.youtube.com/feed/trending")
   and _mf._is_media("https://cdn.x.ir/a.mp4?token=1") and not _mf._is_media("https://cdn.x.ir/player.js?v=mp4"),
   "لینک‌یاب: صفحهٔ ویدیو پلتفرم بله، صفحه‌های دیگر و فایل‌های js نه")
ok(_pp7.is_page("https://maktabkhooneh.org/course/faiss-mk123") and not _pp7.is_page("https://www.aparat.com/v/AbC12")
   and not _pp7.is_page("https://cdn.x.ir/a.mp4?x=1") and not _pp7.is_page("https://x.ir/a.pdf") and not _pp7.is_page("D:/v.mp4"),
   "تشخیص لینک صفحه از لینک ویدیو/سند/فایل محلی")
_done = []
_sv11 = (_pp7.fetch, _pp7.process_media, config.PAGE_VISUALS)
_pp7.fetch = lambda u, b=False: _html
_pp7.process_media = lambda url, title="", page_url="", with_visual=True, progress=None, fix=None: _done.append((url, page_url)) or 2
config.PAGE_VISUALS = False
_lg = []
_np = _pp7.process_page("https://site.ir/course/1", progress=lambda st, t=None, p=None: _lg.append(t))
ok(_np == 2 * len(_cs) and all(p == "https://site.ir/course/1" for _, p in _done) and any("لینک پیدا شد" in (x or "") for x in _lg),
   f"لینک صفحه: همهٔ ویدیوهای صفحه پردازش شد و لینک صفحه کنار هر کدام ماند ({_np})")
_done.clear()
_pp7.fetch = lambda u, b=False: "<html><body>no video</body></html>"
_pp7.process_page("https://site.ir/empty")
ok(_done == [("https://site.ir/empty", "")], "صفحه بدون لینک: خود لینک به yt-dlp داده می‌شود")
_pp7.fetch, _pp7.process_media, config.PAGE_VISUALS = _sv11

# ---------- v4.13: گسترش بی‌ضرر، جای ثابت جدول، پاسخ بدون نام گوینده، ارزیابی سخت‌گیر ----------
def _H(i, s, kind="speech", vk=None):
    return {"id": i, "score": s, "payload": {"kind": kind, "visual_kind": vk, "text": i, "extra": {}, "source_url": "u", "start": 0}}
_r = search._rrf([[_H("a", 0), _H("b", 0)], [_H("c", 0)]], weights=[1.0, 0.1])
ok([h["id"] for h in _r] == ["a", "b", "c"], "RRF وزن‌دار: فهرست پرسش اصلی (وزن ۱) بر فهرست گسترش (وزن ۰٫۱) می‌چربد")
_r = search._orig_first([_H("x", 0.9), _H("a", 0.6), _H("b", 0.5)], {"a", "b"})
ok([h["id"] for h in _r] == ["a", "b", "x"] and _r[2]["score"] < 0.5,
   "گسترش فقط اضافه می‌کند: سند فقط-گسترش زیر همهٔ سندهای پرسش اصلی و امتیازش کمتر")
_sv13 = (search._dense, search._sparse, search._expand, search.spell_fix, indexer.need_reindex, indexer.collection_exists)
_Q = "تی اف آی دی اف چیست"
_D = {_Q: [_H("s1", 0.7), _H("s2", 0.6), _H("s3", 0.5)], "EXP": [_H("e1", 0.95), _H("s3", 0.9)]}
search._dense = lambda q, k, s=None, f=None: [h for h in [_H("t1", 0.4, "visual", "table")] if f and f.get("visual_kinds")] or \
    [dict(h) for h in _D.get(q.replace(" در جدول", ""), [])]
search._sparse = lambda q, k, s=None, f=None: [dict(h) for h in _D.get(q.replace(" در جدول", ""), [])] if not (f and f.get("visual_kinds")) else [_H("t1", 3.0, "visual", "table")]
search._expand = lambda q: ([q, "EXP"], False)
search.spell_fix = lambda q: (q, {})
indexer.need_reindex, indexer.collection_exists = (lambda: None), (lambda: True)
for _m in ("dense", "hybrid", "hybrid_rerank"):
    _ids = [h["id"] for h in search.retrieve(_Q, _m, 5, expand=True)]
    ok("s1" in _ids[:2] and _ids.index("e1") > max(_ids.index(x) for x in ("s1", "s2", "s3")),
       f"{_m}+گسترش: نتیجهٔ اول پرسش اصلی بالا می‌ماند و سند فقط-گسترش بالای سندهای اصلی نمی‌رود {_ids}")
_ids = [h["id"] for h in search.retrieve(_Q + " در جدول", "hybrid", 5, expand=False)]
ok("t1" in _ids[:3] and _ids[0] != "t1", f"پرسش «جدول»: بخش جدولِ تصویری در ۳ نتیجهٔ اول (رتبهٔ ۱ همان نتیجهٔ اصلی) {_ids}")
ok("t1" not in [h["id"] for h in search.retrieve(_Q, "hybrid", 5, expand=False)], "پرسش بدون «جدول/اسلاید»: جای ثابت تصویری ندارد")
(search._dense, search._sparse, search._expand, search.spell_fix, indexer.need_reindex, indexer.collection_exists) = _sv13
_n = []
_fc13 = llm.chat
llm.chat = lambda user, *a, **k: (_n.append(1), '{"rewritten":"r","translation":"t","hypothetical_answer":"h"}')[1] if "Produce JSON" in user else _fc13(user, *a, **k)
search._exp_cache.clear(); search._expand("پرسش تکراری"); search._expand("پرسش  تکراری")
ok(len(_n) == 1, "گسترش پرسش ذخیره می‌شود: پرسش تکراری بدون فراخوانی دوبارهٔ LLM")
llm.chat = _fc13; search._exp_cache.clear()
ok("Ali" not in search.ANSWER_SYSTEM and "never name or invent a speaker" in search.ANSWER_SYSTEM and "ANY excerpt" in search.ANSWER_SYSTEM
   and "ONLY from the transcript" in search.ANSWER_SYSTEM, "پرامپت پاسخ: بدون مثال «Ali»، بدون نام گویندهٔ ویدیو، فقط از متن ویدیو")
ok(len(search.EXPAND_PROMPT) < 800, f"پرامپت گسترش کوتاه ({len(search.EXPAND_PROMPT)} نویسه)")
import e2e_check as _e2e
_src = [{"snippet": "ولی گفته چیکار کن از اس 24 کمتر استفاده کن از قیمت روز بیشتر استفاده کنید اسکول که کنید دوباره چنین پشت نهاداتی داره و گفته مثلا موبایل ایران رو اضافه کن مقایسه گوشی رو اضافه کن تمام دیتایی"}]
ok(_e2e._copied("[4] " + _src[0]["snippet"] + " و زومیت " * 20, _src) and not _e2e._copied("سایت زومیت رتبهٔ اول را داشت [2].", _src),
   "ارزیابی: پاسخی که متن منبع را کپی کرده «نادرست» است")
ok(_e2e._SPEAKER.search("Ali, 04:14 [5] می‌گوید") and not _e2e._SPEAKER.search("TF-IDF مخفف term frequency است [1]"),
   "ارزیابی: نام گویندهٔ ساختگی («Ali, 04:14») توهم شمرده می‌شود")

# ---------- v4.14: ردِ انگلیسی و پاسخ غیرفارسی ----------
ok(search.is_refusal("The excerpts do not contain information about the BM25 formula [1]. They discuss TF*IDF analysis.")
   and search.is_refusal("در متن‌ها اطلاعاتی درباره فرمول BM25 وجود ندارد.") and search.is_refusal("This topic is not mentioned in the video.")
   and not search.is_refusal("سایت زومیت رتبهٔ اول را داشت [2].") and not search.is_refusal("TF-IDF measures the importance of a word [1]."),
   "ردِ مدل (انگلیسی/فارسی) تشخیص داده می‌شود؛ پاسخ واقعی نه")
ok(search._mostly_persian("فرمول idf برابر \\( log(|D|/df) \\) است [3].") and not search._mostly_persian("The chart displays the weighted terms of a webpage [2]."),
   "تشخیص پاسخ فارسی (فرمول و شمارهٔ منبع شمرده نمی‌شوند)")
_vh = [{"score": 0.9, "payload": {"kind": "visual", "visual_kind": "table", "title": "t", "start": 120, "source_url": "u", "frame_path": None,
        "text": "Search Results table: Rank 1 zoomit.ir 12.1; Rank 2 technolife.ir. سایت زومیت رتبه اول جدول", "extra": {}}}]
_cs14, _ch14, _calls = llm.chat_stream, llm.chat, []
_prov14 = config.LLM_PROVIDER; config.LLM_PROVIDER = "ollama"
llm.chat_stream = lambda *a, **k: iter(["The excerpts do not contain ", "information about BM25 [1]. They discuss a research paper."])
_ev = list(search._answer_events("فرمول BM25 چیست؟", "hybrid", _vh, False, config.NOT_FOUND_TEXT))
ok([e for e in _ev if e["type"] == "replace"][-1]["text"] == config.NOT_FOUND_TEXT, "ردِ انگلیسی با توضیح اضافه => فقط جملهٔ استاندارد «صحبت نشده»")
llm.chat_stream = lambda *a, **k: iter(["The chart displays ", "the weighted terms [1]."])
llm.chat = lambda user, *a, **k: (_calls.append(user), "سایت زومیت (zoomit.ir) رتبه اول جدول را داشت [1].")[1]
_ev = list(search._answer_events("در جدول کدام سایت رتبهٔ اول را داشت؟", "hybrid", _vh, False, config.NOT_FOUND_TEXT))
_fin = [e for e in _ev if e["type"] == "replace"]
ok(len(_calls) == 1 and "فارسی" in _calls[0] and _fin and "زومیت" in _fin[-1]["text"], f"پرسش فارسی + پاسخ انگلیسی => یک بار دوباره به فارسی {_fin}")
_calls.clear()
llm.chat_stream = lambda *a, **k: iter(["سایت زومیت رتبه اول جدول را داشت [1]."])
list(search._answer_events("در جدول کدام سایت رتبهٔ اول را داشت؟", "hybrid", _vh, False, config.NOT_FOUND_TEXT))
list(search._answer_events("Which site ranked first in the table?", "hybrid", _vh, False, config.NOT_FOUND_TEXT))
ok(not _calls, "پاسخ فارسی، یا پرسش انگلیسی: بدون تلاش دوباره (بدون معطلی اضافه)")
llm.chat_stream = lambda *a, **k: iter(["The idf formula is ", "\\( idf = log(|D| / df) \\) [1]."])
llm.chat = lambda user, *a, **k: "NOT_FOUND"
_ev = list(search._answer_events("فرمول idf در تصویر چیست؟", "hybrid", [{**_vh[0], "payload": {**_vh[0]["payload"], "text": "The idf formula is idf = log(|D| / df)"}}],
                                 False, config.NOT_FOUND_TEXT))
ok(not any(e["type"] == "replace" and e["text"] == config.NOT_FOUND_TEXT for e in _ev),
   "تلاش دوبارهٔ فارسی «پیدا نشد» گفت: پاسخ اول (فرمول) می‌ماند، «صحبت نشده» نمی‌شود")
llm.chat_stream, llm.chat, config.LLM_PROVIDER = _cs14, _ch14, _prov14

# ---------- v4.15: عنوان معنی‌دار و چکیدهٔ یک‌خطی (autotitle) ----------
import autotitle
_sv15 = (llm.chat, config.LLM_PROVIDER, config.AUTO_TITLE, config.AUTO_SUMMARY, llm.ollama_up)
config.LLM_PROVIDER, config.AUTO_TITLE, config.AUTO_SUMMARY = "ollama", True, True
for _n in ("a1b2c3d4e5_AUD-20261209-WA0003.opus", "file_12.mp4", "VID_20261201_120301.mp4", "PTT-20261102-WA0012.opus",
           "3f2a9c1e-7b4d-4e0a-9c1e-1a2b3c4d5e6f.ogg", "voice_message_2026.ogg", "IMG_0042.jpg"):
    ok(autotitle.name_quality(_n) == "junk", f"اسم بی‌معنی: {_n}")
ok(autotitle.name_quality("a1b2c3d4e5_شاهنامه_رستم_و_سهراب_قسمت_۳.mp3") == "keep"
   and autotitle.clean_name("a1b2c3d4e5_شاهنامه_رستم_و_سهراب_قسمت_۳.mp3") == "شاهنامه رستم و سهراب قسمت ۳",
   "اسم معنی‌دار: هش و پسوند و _ حذف، خود اسم می‌ماند")
ok(autotitle.clean_name("9dae5e5a_346b248b_خطر پارت دو جلسه چهار.mp3") == "خطر پارت دو جلسه چهار", "دو پیشوند هش پشت‌سرهم هم حذف می‌شود")
ok(autotitle.name_quality("lecture notes week 3.mp4") == "keep" and autotitle.name_quality("936d316c82_خطر E5P1.mp3") == "hint"
   and autotitle.name_quality("Screen Recording 2026-11-02 at 10.22.31.mov") == "junk", "انگلیسی معنی‌دار / فقط یک واژه / Screen Recording")
ok(autotitle.title_quality("bed5aa9f6e2fb286c8b7e8413a91fd6272883774-480p", "u") == "junk"
   and autotitle.title_quality("https://site.com/v.mp4", "u") == "junk"
   and autotitle.title_quality("TF IDF (تراکم کلمات کلیدی) چیست", "u") == "keep", "عنوان وب: هش/نشانی بی‌معنی، عنوان واقعی معنی‌دار")
_calls15 = []
def _fc15(user, system="", images=None, max_tokens=0, model=None):
    _calls15.append((user, max_tokens))
    return '```json\n{"title": "«نبرد رستم و سهراب در شاهنامه»", "summary": "**دربارهٔ** نبرد رستم و سهراب و سرنوشت تلخ پدر و پسر است. جملهٔ دوم\\nخط دوم"}\n```'
llm.chat = _fc15
_long = "رستم و سهراب " * 3000
_r = autotitle.make(r"D:\x\data\uploads\a1b2c3d4e5_AUD-20261209-WA0003.opus", "a1b2c3d4e5_AUD-20261209-WA0003", _long)
ok(_r["title"] == "نبرد رستم و سهراب در شاهنامه" and _r["how"] == "llm" and _r["changed"], f"اسم بی‌معنی => عنوان LLM بدون گیومه {_r}")
ok(_r["summary"] == "دربارهٔ نبرد رستم و سهراب و سرنوشت تلخ پدر و پسر است." and "\n" not in _r["summary"],
   f"چکیده: یک خط، یک جمله، بدون markdown {_r['summary']}")
ok(_r["orig_name"] == "AUD-20261209-WA0003.opus", "اسم اصلی فایل (بدون هش) نگه داشته می‌شود")
ok(len(_calls15) == 1 and _calls15[0][1] <= 200 and len(_calls15[0][0]) < config.TITLE_CHARS + 2500,
   f"یک فراخوانی LLM با متن کوتاه‌شده و num_predict کم ({len(_calls15[0][0])} نویسه)")
_r = autotitle.make("D:/u/a1b2c3d4e5_شاهنامه_رستم_و_سهراب_قسمت_۳.mp3", "a1b2c3d4e5_شاهنامه_رستم_و_سهراب_قسمت_۳", "متن")
ok(_r["title"] == "شاهنامه رستم و سهراب قسمت ۳" and _r["how"] == "keep" and _r["summary"], "اسم معنی‌دار همان می‌ماند (تمیزشده) + چکیده")
_r = autotitle.make("D:/u/936d316c82_خطر E5P1.mp3", "936d316c82_خطر E5P1", "متن")
ok(_r["title"] == "نبرد رستم و سهراب در شاهنامه (خطر E5P1)", f"فقط یک واژه: عنوان LLM + اسم فایل در پرانتز {_r['title']}")
_r = autotitle.make("https://www.aparat.com/v/x", "TF IDF (تراکم کلمات کلیدی) چیست", "متن")
ok(_r["title"] == "TF IDF (تراکم کلمات کلیدی) چیست" and _r["summary"], "عنوان واقعی وب/آپارات دست نمی‌خورد")
_r = autotitle.make("https://cdn.x/bed5aa9f6e2fb286c8b7e8413a91fd6272883774-480p.mp4", "bed5aa9f6e2fb286c8b7e8413a91fd6272883774-480p", "متن")
ok(_r["title"] == "نبرد رستم و سهراب در شاهنامه", "عنوان وب بی‌معنی (هش) => عنوان LLM")
_calls15.clear()
_r = autotitle.make("telegram:Ali", "ویس علی", "متن")
ok(not _calls15 and _r["title"] == "ویس علی", "ویس‌های چت تلگرام: بدون LLM، عنوان دست نمی‌خورد")
def _down(*a, **k): raise ConnectionError("Ollama در دسترس نیست")
llm.chat = _down
_r = autotitle.make("D:/u/a1b2c3d4e5_AUD-20261209-WA0003.opus", "a1b2c3d4e5_AUD-20261209-WA0003", "متن")
ok(_r["error"] and _r["summary"] == "" and _r["title"] == "AUD 20261209 WA0003", f"خطای LLM: بدون استثنا، چکیده خالی، اسم فقط تمیز می‌شود {_r}")
llm.chat = lambda *a, **k: "عنوان: جلسهٔ دوم کلاس\nچکیده: بحث دربارهٔ رتبه‌بندی اسناد با BM25 است."
_r = autotitle.make("D:/u/file_12.mp4", "file_12", "متن")
ok(_r["title"] == "جلسهٔ دوم کلاس" and _r["summary"] == "بحث دربارهٔ رتبه‌بندی اسناد با BM25 است.", f"خروجی بدون JSON هم خوانده می‌شود {_r}")
config.AUTO_TITLE = False
llm.chat = _fc15
_r = autotitle.make("D:/u/file_12.mp4", "file_12", "متن")
ok(_r["title"] == "file 12" and _r["summary"], "AUTO_TITLE=0: عنوان LLM ساخته نمی‌شود، چکیده بله")
config.AUTO_TITLE = True
ok(len(autotitle.excerpt("الف " * 20000)) < config.TITLE_CHARS + 1500, "متن بلند کوتاه می‌شود (ابتدا + وسط + آخر)")
# در pipeline: عنوان جدید روی قطعه‌ها و کتابخانه؛ شکست LLM ایندکس را خراب نمی‌کند
_old15 = (pipeline.transcriber.download, pipeline.transcriber.transcribe, pipeline.indexer.add_chunks)
_up = str(pathlib.Path(config.DATA_DIR) / "uploads" / "a1b2c3d4e5_AUD-20261209-WA0003.opus")
pipeline.transcriber.download = lambda u, **k: (_tmp, {"title": pathlib.Path(u).stem, "local": True})
pipeline.transcriber.transcribe = lambda p, **k: ([{"start": 0, "end": 5, "text": "رستم و سهراب " * 50}], "fa")
llm.ollama_up = lambda: True
got15 = []
pipeline.indexer.add_chunks = lambda ch: got15.extend(ch)
pipeline.process_media(_up, with_visual=False, fix=False)
_e = pipeline._db()[_up]
ok(got15 and all(c.title == "نبرد رستم و سهراب در شاهنامه" for c in got15), "قطعه‌های تازه با عنوان جدید ایندکس می‌شوند")
ok(_e["title"] == "نبرد رستم و سهراب در شاهنامه" and _e["summary"].startswith("دربارهٔ") and _e["orig_name"] == "AUD-20261209-WA0003.opus",
   f"کتابخانه: عنوان + چکیده + اسم اصلی {_e}")
ok(not pipeline._partial_path(pipeline.media_key(_up)).exists(), "بعد از پایان فایل نیمه‌کاره نمی‌ماند")
llm.chat = _down; got15.clear()
_up2 = _up.replace("WA0003", "WA0004")
pipeline.process_media(_up2, with_visual=False, fix=False)
ok(got15 and pipeline._db()[_up2]["title"] == "AUD 20261209 WA0004" and "summary" not in pipeline._db()[_up2],
   "LLM خطا داد: ایندکس انجام شد، عنوان فقط تمیز شد، بدون چکیده")
# محتواهای قبلی: عنوان قطعه‌های بانک برداری بدون ساخت دوبارهٔ بردار
def _set_payload(s, n, payload=None, points=None):
    for p in s.store.get(n, {}).values():
        if _match(p.payload, points.filter):
            p.payload.update(payload)
QdrantClient.set_payload = _set_payload
_cn = config.COLLECTION
QdrantClient.store.setdefault(_cn, {})
QdrantClient.store[_cn]["rt1"] = _S(id="rt1", vector=[1.0, 0.0], payload={"source_url": _up2, "title": "old", "text": "x"})
QdrantClient.store[_cn]["rt2"] = _S(id="rt2", vector=[0.0, 1.0], payload={"source_url": "other", "title": "keep", "text": "y"})
llm.chat = _fc15
_r = autotitle.retitle(_up2, dry_run=True)
ok(_r["title"] == "نبرد رستم و سهراب در شاهنامه" and pipeline._db()[_up2]["title"] == "AUD 20261209 WA0004"
   and QdrantClient.store[_cn]["rt1"].payload["title"] == "old", "retitle --dry-run: پیشنهاد می‌دهد ولی چیزی ذخیره نمی‌کند")
autotitle.retitle(_up2)
ok(pipeline._db()[_up2]["title"] == "نبرد رستم و سهراب در شاهنامه" and pipeline._db()[_up2]["summary"]
   and QdrantClient.store[_cn]["rt1"].payload["title"] == "نبرد رستم و سهراب در شاهنامه"
   and QdrantClient.store[_cn]["rt1"].vector == [1.0, 0.0] and QdrantClient.store[_cn]["rt2"].payload["title"] == "keep",
   "retitle: کتابخانه و عنوان قطعه‌ها عوض شد، بردار و منبع‌های دیگر دست نخورد")
import retitle as _rt
_dbx = {"D:/u/a1b2c3d4e5_AUD-1.opus": {"title": "x"}, "D:/u/a1b2c3d4e5_شاهنامه_قسمت_۳.mp3": {"title": "s", "summary": "ok"},
        "D:/u/a1b2c3d4e5_درس_اول.mp3": {"title": "d"}, "telegram:Ali": {"title": "t", "kind": "chat"}}
ok(_rt.candidates(_dbx, False, False) == ["D:/u/a1b2c3d4e5_AUD-1.opus", "D:/u/a1b2c3d4e5_درس_اول.mp3"]
   and _rt.candidates(_dbx, True, False) == ["D:/u/a1b2c3d4e5_AUD-1.opus"] and len(_rt.candidates(_dbx, False, True)) == 3,
   "retitle.py: پیش‌فرض = بی‌معنی + بدون چکیده | --only-junk | --force (تلگرام هرگز)")
del QdrantClient.store[_cn]["rt1"], QdrantClient.store[_cn]["rt2"]
(pipeline.transcriber.download, pipeline.transcriber.transcribe, pipeline.indexer.add_chunks) = _old15
(llm.chat, config.LLM_PROVIDER, config.AUTO_TITLE, config.AUTO_SUMMARY, llm.ollama_up) = _sv15
# ---------- GLiNER2 (نام شخصیت‌ها و جاها) و دست‌نوشته (Bina) ----------
import entities, handwriting, subprocess as _sp
_match_old = _match
def _match(payload, flt):                       # MatchAny روی فیلد فهرستی (entity_names) مثل Qdrant: کافی است یکی مشترک باشد
    for c in (flt.must if flt else []):
        v = payload
        for part in c.key.split("."):
            v = (v or {}).get(part)
        if isinstance(v, list) and hasattr(c, "match") and hasattr(c.match, "any"):
            if not set(v) & set(c.match.any): return False
        elif not _match_old(payload, _S(must=[c])): return False
    return True
def _set_payload(s, n, payload=None, points=None):
    for i in points: s.store[n][i].payload.update(payload)
QdrantClient.set_payload = _set_payload

class _FakeGliner:
    calls = 0
    def batch_extract_entities(s, texts, schema, batch_size=8, threshold=0.5):
        _FakeGliner.calls += 1
        assert "person" in schema and "location" in schema
        out = []
        for t in texts:
            per = [w for w in ("رستم", "سهراب", "او", "افراسیاب") if w in t] + (["کیخسرو"] if "رستم" in t else [])   # کیخسرو در متن نیست => حذف
            loc = [w for w in ("توران", "سمنگان") if w in t]
            out.append({"entities": {"person": per, "location": loc}})
        return out
ok(entities.clean(["رستم", " «سهراب» ", "او", "رستم", "کیخسرو", "۱۲"], "رستم و سهراب و او") == ["رستم", "سهراب"],
   "نام‌ها: ضمیر، تکراری، عدد و نامِ نبودِ در متن کنار رفت؛ گیومه پاک شد")
_ent_old = (config.ENTITIES, entities._model, entities._err)
config.ENTITIES = False
_hc = [indexer.Chunk("رستم به توران رفت", "speech", "e://x", "t", 1, 2, "fa")]
ok(entities.enrich(_hc) == 0 and "entities" not in _hc[0].extra, "ENTITIES=0: هیچ استخراجی (پیش‌فرض خاموش)")
config.ENTITIES, entities._model, entities._err = True, _FakeGliner(), ""
_es = "shahnameh://ep1"
_ech = [indexer.Chunk("سهراب پسر رستم در سمنگان به دنیا آمد و رستم او را نشناخت", "speech", _es, "قسمت ۱", 0, 30, "fa"),
        indexer.Chunk("افراسیاب شاه توران سپاه را آماده کرد", "speech", _es, "قسمت ۱", 30, 60, "fa"),
        indexer.Chunk("درود بر شنوندگان عزیز برنامه", "speech", _es, "قسمت ۱", 60, 90, "fa"),
        indexer.Chunk("[scene] رستم", "visual", _es, "قسمت ۱", 5, 5, "fa", visual_kind="scene")]
indexer.add_chunks(_ech)
_ep = {p.payload["start"]: p.payload for p in indexer.client().store[config.COLLECTION].values() if p.payload["source_url"] == _es}
ok(_ep[0]["extra"]["entities"] == {"person": ["رستم", "سهراب"], "location": ["سمنگان"]} and _ep[0]["extra"]["entity_names"] == ["رستم", "سهراب", "سمنگان"]
   and _ep[30]["extra"]["entities"] == {"person": ["افراسیاب"], "location": ["توران"]} and _ep[60]["extra"]["entities"] == {}
   and "entities" not in _ep[5]["extra"], f"ایندکس: نام‌ها در payload (توصیف صحنه بدون نام) {_ep}")
ok(vocab.index_text(_ech[0].text, _ech[0].extra) == _ech[0].text or "رستم" not in vocab.alias_line(_ech[0].extra),
   "نام‌ها وارد متن بردار نمی‌شوند (ویدیوهای قبلی بازسازی بردار لازم ندارند)")
search._bm25["n"] = -1
_hits = search.retrieve("سپاه آماده شد", "hybrid", 5, expand=False, sources=[_es], filters={"entities": ["رستم"]})
ok(_hits and all("رستم" in h["payload"]["extra"]["entity_names"] for h in _hits), "فیلتر نام (Qdrant و BM25): فقط بخش‌هایی که «رستم» را دارند")
_hits = search.retrieve("سپاه آماده شد", "hybrid", 5, expand=False, sources=[_es])
ok(any(h["payload"]["start"] == 30 for h in _hits), "بدون فیلتر نام: بخش افراسیاب هم هست")
ok(search._entity_bonus("رستم کی سهراب را شناخت؟", _ep[0]) == config.ENTITY_BONUS and search._entity_bonus("توران کجاست", _ep[0]) == 0
   and search._entity_bonus("رستمی", _ep[0]) == 0, "امتیاز اضافهٔ نام: فقط وقتی نامِ کامل در پرسش است")
_src = search._sources([{"score": .5, "payload": _ep[0]}], "رستم")
ok(_src[0]["entities"] == [{"label": "person", "name": "شخصیت‌ها", "names": ["رستم", "سهراب"]},
                           {"label": "location", "name": "جاها", "names": ["سمنگان"]}], f"نام‌ها زیر هر نتیجه {_src[0]['entities']}")
_cnt = entities.counts([{"payload": p} for p in _ep.values()])
ok(_cnt[0]["name"] in ("رستم", "سهراب") and any(x["name"] == "توران" and x["label_name"] == "جاها" for x in _cnt), "پرتکرارترین نام‌ها برای فهرست فیلتر")
_ec = TestClient(api.app)
_r = _ec.get("/api/entities").json()
ok(_r["enabled"] and any(x["name"] == "رستم" for x in _r["items"]), "API: /api/entities")
ok(api.Ask(question="x", entity="رستم، توران").filters() == {"entities": ["رستم", "توران"]}, "API: پرسش با فیلتر نام")
for p in indexer.client().store[config.COLLECTION].values():                     # قطعه‌های قبلی بانک: بدون نام
    if p.payload["source_url"] == _es: p.payload["extra"].pop("entities", None); p.payload["extra"].pop("entity_names", None)
_n = entities.backfill(log=lambda *a: None)
ok(_n >= 3 and _ep[30]["extra"]["entity_names"] == ["افراسیاب", "توران"], f"python entities.py: نام‌ها به قطعه‌های قبلی اضافه شد ({_n})")
_c0 = _FakeGliner.calls
ok(entities.backfill(log=lambda *a: None) == 0 and _FakeGliner.calls == _c0, "اجرای دوباره: قطعهٔ نام‌دار دوباره پردازش نمی‌شود")
entities._model, entities._err = None, "x"
_hc = [indexer.Chunk("رستم", "speech", "e://y", "t", 1, 2, "fa")]
ok(entities.enrich(_hc) == 0, "مدل نصب نیست: ایندکس بدون نام ادامه پیدا می‌کند")
ok(("استخراج نام‌ها", config.ENTITY_MODEL) in config.needed_hf_models(), "download_models.py مدل GLiNER2 را هم دانلود می‌کند")
config.ENTITIES, entities._model, entities._err = _ent_old
ok(("استخراج نام‌ها", config.ENTITY_MODEL) not in config.needed_hf_models(), "ENTITIES=0: مدل GLiNER2 لازم نیست")
_m = _ec.get("/api/models").json()
ok(any(x["stage"] == "handwriting" for x in _m["stages"]), "پنل مدل‌ها: موتور دست‌نوشته")

# دست‌نوشته: Bina با subprocess (اینجا یک rizeh.py ساختگی) و جایگزین مدل تصویری
_bd = _pl.Path(tempfile.mkdtemp()); (_bd / "rizeh.py").write_text(
    "import sys,pathlib,argparse\n"
    "ap=argparse.ArgumentParser();ap.add_argument('inputs',nargs='+');ap.add_argument('--out');ap.add_argument('--device');ap.add_argument('--input-type')\n"
    "a=ap.parse_args();o=pathlib.Path(a.out);o.mkdir(exist_ok=True)\n"
    "assert a.device=='cpu'\n"
    "[(o/(pathlib.Path(p).stem+'.txt')).write_text('رستم و سهراب در دست‌نوشتهٔ صفحه '+pathlib.Path(p).stem[-1]+'\\n\\nخط دوم یادداشت',encoding='utf-8') for p in a.inputs]\n",
    encoding="utf-8")
_hw_old = (config.BINA_DIR, config.BINA_PYTHON, config.HANDWRITING_OCR, config.LLM_PROVIDER)
config.LLM_PROVIDER = "ollama"
config.BINA_DIR, config.BINA_PYTHON = "", ""
ok(handwriting.engine() == "vision", "Bina نصب نیست => مدل تصویری Ollama")
config.HANDWRITING_OCR = "off"; ok(handwriting.engine() == "none", "HANDWRITING_OCR=off"); config.HANDWRITING_OCR = "auto"
config.BINA_DIR, config.BINA_PYTHON = str(_bd), sys.executable
ok(handwriting.engine() == "bina" and handwriting.status()["bina"], "Bina نصب است => موتور اصلی")
_hwimg = _pl.Path(config.DATA_DIR) / "uploads" / "aaaabbbb_note.png"; _hwimg.write_bytes(_png(900, 1200, "NOTE"))
_hch = doc_visuals.process_file(str(_hwimg), handwriting=True, log=lambda *a: None)
ok(_hch and all(c.kind == "text" and c.visual_kind == "handwriting" and c.extra.get("handwriting") == "bina" and c.frame_path for c in _hch)
   and "رستم و سهراب" in _hch[0].text and "page" not in _hch[0].extra and _hch[0].title == "note", f"عکس دست‌نوشته => متن با Bina {[c.text for c in _hch]}")
_hpdf = _pl.Path(config.DATA_DIR) / "uploads" / "ccccdddd_notes.pdf"
_d = pymupdf.open()
for _i in range(2):
    _pg = _d.new_page(); _pg.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=_png(600, 800, f"P{_i}"))
_d.save(_hpdf); _d.close()
_hch = doc_visuals.process_file(str(_hpdf), handwriting=True, log=lambda *a: None)
ok(sorted({c.extra["page"] for c in _hch}) == [1, 2] and "صفحه 1" in [c for c in _hch if c.extra["page"] == 1][0].text,
   "PDF اسکن دست‌نوشته: هر صفحه جدا، با شمارهٔ صفحه")
(_bd / "rizeh.py").write_text("import sys; sys.exit('CUDA out of memory')", encoding="utf-8")
_vc = llm.chat
llm.chat = lambda user, *a, **k: "متن خوانده‌شده با مدل تصویری" if "HANDWRITTEN" in user else _vc(user, *a, **k)
_logs = []
_hch = doc_visuals.process_file(str(_hwimg), handwriting=True, log=_logs.append)
ok(_hch and _hch[0].extra["handwriting"] == "vision" and "مدل تصویری" in _hch[0].text and any("CUDA out of memory" in x for x in _logs),
   "Bina خطا داد => مدل تصویری جایش (و خطا در گزارش)")
(_bd / "rizeh.py").write_text("import pathlib,sys\na=sys.argv;o=pathlib.Path(a[a.index('--out')+1]);o.mkdir(exist_ok=True)\n"
    "[(o/(pathlib.Path(p).stem+'.txt')).write_text('یادداشت رستم دربارهٔ توران',encoding='utf-8') for p in a[1:a.index('--out')]]\n", encoding="utf-8")
llm.chat = _vc
_at = (config.AUTO_TITLE, config.AUTO_SUMMARY)
config.AUTO_TITLE = config.AUTO_SUMMARY = False      # این تست دربارهٔ عنوان نیست؛ اگر Ollama واقعی روشن باشد LLM واقعی صدا زده نشود
_jid = _ec.post("/api/ingest", json={"source": str(_hwimg), "visual": True, "handwriting": True}).json()["id"]
for _ in range(100):
    if api.jobs[_jid]["status"] != "running": break
    _tm.sleep(0.1)
config.AUTO_TITLE, config.AUTO_SUMMARY = _at
_lib = {x["source"]: x for x in pipeline.list_library()}
ok(api.jobs[_jid]["status"] == "done" and _lib.get(str(_hwimg), {}).get("handwriting") and _lib[str(_hwimg)]["type"] == "document",
   f"آپلود با گزینهٔ «دست‌نوشته»: پردازش و ثبت در کتابخانه {api.jobs[_jid]}")
search._bm25["n"] = -1
_hits = search.retrieve("یادداشت توران", "hybrid", 3, expand=False, sources=[str(_hwimg)])
ok(_hits and _hits[0]["payload"]["visual_kind"] == "handwriting", "متن دست‌نوشته قابل جستجو است")
_src = search._sources(_hits[:1])
ok(_src[0]["link"] and _src[0]["frame_path"], "نتیجهٔ دست‌نوشته: لینک فایل و عکس صفحه")
_md = _pl.Path(tempfile.mkdtemp()); (_md / "microscopy.py").write_text(       # Bina-0.4-Microscopy: همان پایتون برنامه، بدون --input-type
    "import sys,pathlib,argparse\n"
    "ap=argparse.ArgumentParser();ap.add_argument('inputs',nargs='+');ap.add_argument('--out');ap.add_argument('--device')\n"
    "a=ap.parse_args();o=pathlib.Path(a.out);o.mkdir(exist_ok=True)\n"
    "[(o/(pathlib.Path(p).stem+'.txt')).write_text('میکروسکوپ: یادداشت سیاوش',encoding='utf-8') for p in a.inputs]\n", encoding="utf-8")
config.BINA_DIR, config.BINA_PYTHON = str(_md), ""
ok(handwriting.bina_ready()[0] and "Microscopy" in handwriting.status()["detail"], "Bina-0.4-Microscopy پیدا شد (BINA_PYTHON خالی = پایتون برنامه)")
_hch = doc_visuals.process_file(str(_hwimg), handwriting=True, log=lambda *a: None)
ok(_hch and "سیاوش" in _hch[0].text and _hch[0].extra["handwriting"] == "bina", f"دست‌نوشته با Microscopy {[c.text for c in _hch]}")
# کتاب اسکن‌شده: بیشتر از ۶۰ صفحه، چند اجرای Bina، ترتیب تکه‌های یک صفحه در Word و «بیشتر»
(_md / "microscopy.py").write_text(
    "import sys,pathlib,argparse\n"
    "ap=argparse.ArgumentParser();ap.add_argument('inputs',nargs='+');ap.add_argument('--out');ap.add_argument('--device')\n"
    "a=ap.parse_args();o=pathlib.Path(a.out);o.mkdir(exist_ok=True)\n"
    "open(pathlib.Path(sys.argv[0]).with_name('runs.txt'),'a').write(str(len(a.inputs))+'\\n')\n"
    "[(o/(pathlib.Path(p).stem+'.txt')).write_text('\\n'.join(f'سطر {k} صفحه {pathlib.Path(p).stem} واژه‌ها و واژه‌ها و واژه‌ها و واژه‌ها' for k in range(40)),encoding='utf-8') for p in a.inputs]\n",
    encoding="utf-8")
_bk = _pl.Path(config.DATA_DIR) / "uploads" / "eeeeffff_book.pdf"
_d = pymupdf.open()
for _i in range(70):
    _pg = _d.new_page(width=200, height=280); _pg.insert_image(pymupdf.Rect(0, 0, 200, 280), stream=_png(300, 420, f"{_i}"))
_d.save(_bk); _d.close()
_hb = (config.HANDWRITING_BATCH, config.HANDWRITING_DPI); config.HANDWRITING_BATCH, config.HANDWRITING_DPI = 30, 72
_bch = doc_visuals.process_file(str(_bk), handwriting=True, log=lambda *a: None)
_runs = (_md / "runs.txt").read_text().split()
ok(max(c.extra["page"] for c in _bch) == 70 and _runs == ["30", "30", "10"], f"کتاب ۷۰ صفحه‌ای: همهٔ صفحه‌ها (نه فقط ۶۰)، در ۳ اجرای Bina {_runs}")
ok([c.extra["seq"] for c in _bch] == list(range(len(_bch))) and all(len(c.text) <= 1050 for c in _bch)
   and sum(c.extra["page"] == 1 for c in _bch) >= 2 and _bch[0].text.startswith("سطر 0 صفحه hw_001") and "\n" not in _bch[0].text,
   "تکه‌های هر صفحه به ترتیب شماره دارند؛ سطرها به هم چسبیده‌اند و وسط واژه بریده نمی‌شوند")
ok(doc_visuals._line_pieces("الف ب\nپ ت\n\nبند دوم") == ["الف ب پ ت\nبند دوم"] and
   all(not x.endswith("ا") or True for x in doc_visuals._line_pieces("واژه " * 400)) and
   all(x.endswith("واژه") for x in doc_visuals._line_pieces("واژه " * 400)), "تکه‌بندی متن OCR سر فاصله")
config.HANDWRITING_BATCH, config.HANDWRITING_DPI = _hb
pipeline._index_doc_chunks(str(_bk), "book", list(reversed(_bch[:6])), lambda *a: None)    # درج با ترتیب به‌هم‌ریخته
import docx_export, zipfile as _zf, io as _io
_dx = docx_export._doc_part({"source": str(_bk)})
_txt = " ".join(re.sub(r"<[^>]+>", " ", x) for x in _dx)
_seq = [(int(p_), int(k_)) for k_, p_ in re.findall(r"سطر (\d+) صفحه hw_(\d+)", _txt)]
ok(len(_seq) > 40 and _seq == sorted(_seq), f"خروجی Word: تکه‌های هر صفحه به ترتیب متن (نه ترتیب بانک برداری) {_seq[:12]}")
search._bm25["n"] = -1
_p2 = next(d["payload"] for d in search._all_docs()["docs"] if d["payload"]["source_url"] == str(_bk) and d["payload"]["extra"]["seq"] == 2)
_b, _a = search._neighbors(_p2)
ok(_b == _bch[1].text and _a == _bch[3].text, "«بیشتر» و پاسخ: تکهٔ قبل و بعد متن کتاب (به ترتیب seq)")
config.BINA_DIR, config.BINA_PYTHON, config.HANDWRITING_OCR, config.LLM_PROVIDER = _hw_old

# ---------- بیت شاهنامه که در پادکست خوانده شده (verses.py) ----------
import verses
_vc = _pl.Path(tempfile.mkdtemp())
(_vc / "cat_33.json").write_text(json.dumps({"cat": {"children": [
    {"id": 100, "title": "سهراب", "urlSlug": "sohrab", "fullUrl": "/ferdousi/shahname/sohrab"}]}}, ensure_ascii=False), encoding="utf-8")
(_vc / "cat_100.json").write_text(json.dumps({"cat": {"poems": [{"id": 5, "title": "بخش ۱ - آغاز داستان", "urlSlug": "sh1"}]}},
                                             ensure_ascii=False), encoding="utf-8")
_cps = [("کنون رزم سهراب و رستم شنو", "دگرها شنیدستی این هم شنو"), ("یکی داستان است پر آب چشم", "دل نازک از رستم آید به خشم"),
        ("اگر تندبادی برآید ز کُنج", "به خاک افکند نارسیده ترنج")]
(_vc / "poem_5.json").write_text(json.dumps({"id": 5, "title": "بخش ۱ - آغاز داستان", "fullUrl": "/ferdousi/shahname/sohrab/sh1",
    "verses": [{"vOrder": 2 * i + j + 1, "coupletIndex": i, "text": m, "coupletSummary": "معنی بیت سوم" if i == 2 and j == 0 else None}
               for i, c in enumerate(_cps) for j, m in enumerate(c)]}, ensure_ascii=False), encoding="utf-8")
_vold = verses.CACHE; verses.CACHE, verses._idx = _vc, None
_vm = verses.find("خب فردوسی اینجا میگه اگه تند بادی بر اید ز کنج بخاک افکند نا رسیده ترنج یعنی جوون مرگ میشه")
ok(_vm and _vm[0]["story"] == "سهراب" and _vm[0]["n"] == 3 and _vm[0]["link"].endswith("/sohrab/sh1#bn3")
   and _vm[0]["meaning"] == "معنی بیت سوم" and "ترنج" in _vm[0]["heard"], f"بیت خوانده‌شده با غلط رونوشت پیدا شد {_vm[:1]}")
_vn = verses.find("رستم پهلوان بزرگ ایران بود و سهراب پسرش بود که در میدان جنگ با هم روبرو شدند و رستم داستان را نمیدانست")
ok(_vn == [], f"صحبت عادی دربارهٔ رستم و سهراب بیت حساب نمی‌شود {_vn}")
ok(search._verses({"kind": "text", "text": " / ".join(_cps[2])}) == [], "تکهٔ متن خود شاهنامه (گنجور) تطبیق داده نمی‌شود")
_vs = search._sources([{"score": 0.9, "payload": {"kind": "speech", "title": "پادکست", "source_url": "https://x.test/p.mp3", "start": 61.0,
                        "end": 90.0, "text": "میگه کنون رزم سهراب و رستم شنو دگر ها شنیدستی این هم شنو", "extra": {}}}])
ok(_vs[0].get("verses") and _vs[0]["verses"][0]["n"] == 1, "کارت نتیجهٔ پادکست بیت شاهنامه را دارد")
ok("couplet 1" in verses.context_line(_vs[0]["verses"]) and "سهراب" in verses.context_line(_vs[0]["verses"]), "خط بیت برای متن ورودی LLM")
verses._by_url = None
_ml = verses.meaning_line("https://ganjoor.net/ferdousi/shahname/sohrab/sh1#bn1", 1, 3)
ok(_ml == "Prose meaning of these couplets: [3] معنی بیت سوم" and verses.meaning_line("https://ganjoor.net/x#bn1", 1, 3) == "",
   f"معنی نثر بیت‌های تکهٔ شاهنامه برای LLM {_ml}")
ok(verses._short("هوش مصنوعی: " + "واژه " * 100).endswith("…") and not verses._short("هوش مصنوعی: معنی").startswith("هوش"),
   "معنی کوتاه و بدون برچسب «هوش مصنوعی»")
verses.CACHE, verses._idx, verses._by_url = _vold, None, None
# متن شاهنامه پادکست‌ها را از ۵ نتیجهٔ اول بیرون نکند (SHAHNAMEH_MAX_TOP)
_ph = lambda i, poem: {"score": 1 - i / 100, "payload": {"extra": {"poem": True} if poem else {}, "i": i}}
_hs = [_ph(i, i < 6) for i in range(9)]
_c = search._cap_poems(_hs)
ok([h["payload"]["i"] for h in _c] == [0, 1, 6, 7, 8, 2, 3, 4, 5], f"در ۵ نتیجهٔ اول حداکثر ۲ تکهٔ شاهنامه {[h['payload']['i'] for h in _c]}")
ok(search._cap_poems([_ph(i, True) for i in range(4)]) == [_ph(i, True) for i in range(4)], "فقط شاهنامه: ترتیب دست نمی‌خورد")
_oc = config.SHAHNAMEH_MAX_TOP; config.SHAHNAMEH_MAX_TOP = 0
ok(search._cap_poems(_hs) == _hs, "SHAHNAMEH_MAX_TOP=0 یعنی بدون سقف"); config.SHAHNAMEH_MAX_TOP = _oc
# امتیاز بالای ۱ بریده می‌شود ولی ترتیب با امتیاز بریده‌نشده است (تساوی ۱٫۰ ترتیب تصادفی نمی‌دهد)
_grr, _lb = search._get_reranker, config.LEX_BONUS
search._get_reranker, config.LEX_BONUS = (lambda: None), 1.0
_rh = [{"id": n, "payload": {"text": "x", "extra": {}}} for n in ("a", "b", "c")]
_rr = search._rerank("پرسش", _rh, cosine={"a": 0.9, "b": 0.95, "c": 0.5}, lexical={"a": 0.6, "b": 0.1, "c": 0.0})
ok([h["id"] for h in _rr] == ["a", "b", "c"] and _rr[0]["score"] == 1.0 and _rr[1]["score"] == 1.0, f"ترتیب با امتیاز بریده‌نشده {[(h['id'], h['score']) for h in _rr]}")
search._get_reranker, config.LEX_BONUS = _grr, _lb
# ریشه‌یابی سبک فارسی در BM25 (BM25_STEM)
from textutils import fa_stem, stem_tokens
ok({fa_stem(w) for w in ("شناختن", "بشناخت", "شناخت", "شناختند", "میشناخت")} == {"شناخت"}, "شناختن / بشناخت / شناخت => یک ریشه")
ok([fa_stem(w) for w in ("است", "شد", "رستم", "سیاوش", "ایران", "بلند", "دختر")] == ["است", "شد", "رستم", "سیاوش", "ایران", "بلند", "دختر"],
   "واژهٔ کوتاه و نام‌ها دست نمی‌خورند")
ok([fa_stem(w) for w in ("ranking", "models", "BM25")] == ["ranking", "models", "BM25"] and fa_stem("کتابها") == "کتاب", "واژهٔ انگلیسی دست نمی‌خورد")
ok(stem_tokens(["شناختن", "رستم"]) == ["شناختن", "رستم", "شناخت"], "واژهٔ اصلی هم می‌ماند (تطبیق دقیق امتیاز بیشتر)")
_st = config.BM25_STEM
config.BM25_STEM = True
ok(search._bm25_toks(["شناختن"]) == ["شناختن", "شناخت"], "BM25_STEM=1")
config.BM25_STEM = False
ok(search._bm25_toks(["شناختن"]) == ["شناختن"], "BM25_STEM=0 همان رفتار قبلی")
config.BM25_STEM = _st

# فیلتر خودکار نام‌های پرسش (ENTITY_AUTO)
import autofilter
def _ed(i, names, url="u1", vk="speech"):
    return {"id": str(i), "payload": {"source_url": url, "title": url, "visual_kind": vk, "kind": "speech",
                                      "extra": {"entities": {"person": names}, "entity_names": [normalize(n) for n in names]}}}
from textutils import normalize
_om, _oh = config.ENTITY_AUTO_MIN, config.ENTITY_AUTO_MIN_HITS
config.ENTITY_AUTO_MIN, config.ENTITY_AUTO_MIN_HITS = 2, 3
_osc = config.ENTITY_AUTO_SCOPE; config.ENTITY_AUTO_SCOPE = "chunk"
_docs = ([_ed(i, ["سیاوش"], "pod1") for i in range(12)] + [_ed(20, ["سیاووش"], "ganjoor", "poem")]
         + [_ed(30 + i, ["رستم", "سهراب"], "pod2") for i in range(2)] + [_ed(40 + i, ["رستم"], "pod3") for i in range(11)]
         + [_ed(60 + i, ["تیر"], "pod4") for i in range(3)])
autofilter._lex["n"] = -1
_d = autofilter.detect("سیاوش چرا از آتش گذشت؟", _docs)
ok([e["name"] for e in _d] == ["سیاوش"] and set(_d[0]["variants"]) == {"سیاوش", "سیاووش"} and _d[0]["count"] == 13,
   f"تشخیص سیاوش و املای دیگرش (سیاووش) {_d}")
ok(autofilter.detect("هشت تیر خدنگ", _docs) == [], "واژهٔ کم‌تکرار فقط از فهرست (تیر) فیلتر نمی‌شود")
ok([e["name"] for e in autofilter.detect("هشت تیر خدنگ", _docs, gliner_names=["تیر"])] == ["تیر"], "همان واژه با تأیید GLiNER2 پذیرفته می‌شود")
ok(autofilter.detect("عشق چیست؟", _docs) == [] and autofilter.plan("عشق چیست؟", _docs) is None, "پرسش بی‌نام: بدون فیلتر")
_g = ["رستم", "سهراب"]
_p = autofilter.plan("رستم چگونه سهراب را شناخت؟", _docs, gliner_names=_g)
ok(_p["match"] == "some" and [e["name"] for e in _p["entities"] if e["used"]] == ["رستم"] and "سهراب" in _p["note"],
   f"رستم و سهراب با هم کم بود: فقط نامی که بس است {_p['match']} {_p['note']}")
config.ENTITY_AUTO_MIN_HITS = 2
_p = autofilter.plan("رستم چگونه سهراب را شناخت؟", _docs, gliner_names=_g)
ok(_p["match"] == "all" and _p["count"] == 2 and len(_p["groups"]) == 2, f"هر دو نام با هم (AND) {_p['match']}")
config.ENTITY_AUTO_MIN_HITS = 50
_p = autofilter.plan("سیاوش چرا از آتش گذشت؟", _docs)
ok(_p["match"] == "none" and _p["groups"] == [] and "بدون فیلتر" in _p["note"], "فیلتر چیزی باقی نمی‌گذارد: جستجو بدون فیلتر")
config.ENTITY_AUTO_MIN_HITS = 3
_p = autofilter.plan("سیاوش چرا از آتش گذشت؟", _docs)
ok({x["source"] for x in _p["sources"]} == {"pod1", "ganjoor"} and any(x["type"] == "شاهنامه (گنجور)" for x in _p["sources"]),
   "منابع تیک‌خورده: پادکست و داستان شاهنامه‌ای که نام را دارند")
ok(autofilter.count(_docs, _p["groups"], sources=["ganjoor"]) == 1, "فیلتر خودکار منابع انتخاب‌شدهٔ کاربر را هم رعایت می‌کند")
ok(search._payload_ok(_docs[0]["payload"], filters={"entity_groups": [["سیاوش", "سیاووش"]]})
   and not search._payload_ok(_docs[14]["payload"], filters={"entity_groups": [["سیاوش"]]}), "شرط BM25 برای گروه نام‌ها")
ok(search._payload_ok(_docs[13]["payload"], filters={"entity_groups": [["رستم"], ["سهراب"]]})
   and not search._payload_ok(_docs[15]["payload"], filters={"entity_groups": [["رستم"], ["سهراب"]]}), "چند گروه = همه با هم")
_qf = search._qdrant_filter(None, {"entity_groups": [["رستم"], ["سهراب"]]})
ok(_qf is not None and len(_qf.must) == 2, "فیلتر Qdrant: یک شرط MatchAny برای هر نام")
# تصمیم گسترش پرسش
_ex = config.ENTITY_SKIP_EXPAND
ok(autofilter.decide_expand("سیاوش چرا از آتش گذشت؟", _p)[0] is False, "نام فیلتر شد و پرسش کامل است: بدون گسترش")
ok(autofilter.decide_expand("عشق چیست؟", None)[0] is True, "پرسش کوتاه و بی‌نام: گسترش")
ok(autofilter.decide_expand("در این درس دربارهٔ ارزیابی بازیابی چه گفته شد؟", None)[0] is False, "پرسش بلند و روشن: بدون گسترش")
config.ENTITY_SKIP_EXPAND = False
ok(autofilter.decide_expand("سیاوش چرا از آتش گذشت؟", _p)[0] is False and "روشن" in autofilter.decide_expand("سیاوش چرا از آتش گذشت؟", _p)[1],
   "ENTITY_SKIP_EXPAND=0")
config.ENTITY_SKIP_EXPAND = _ex
# رویداد «auto» برای چیپ سایت
_ev = search.auto_event(_p, False, "دلیل")
ok(_ev["type"] == "auto" and _ev["applied"] and _ev["entities"][0]["name"] == "سیاوش" and _ev["sources"] and _ev["expand"] is False
   and "سیاوش" in _ev["note"], f"رویداد چیپ فیلتر خودکار {_ev}")
_evf = search.auto_event(_p, False, "", fallback=True)
ok(not _evf["applied"] and _evf["sources"] == [] and "بدون فیلتر" in _evf["note"], "رویداد چیپ پس از برگشت به جستجوی بی‌فیلتر")
ok(search.auto_on({}) == config.ENTITY_AUTO and not search.auto_on({"entities": ["رستم"]}) and not search.auto_on({"no_auto": True}),
   "نام انتخاب‌شده دستی یا auto=false: فیلتر خودکار اجرا نمی‌شود")
# حالت پیش‌فرض: فیلتر در سطح منبع (همهٔ بخش‌های گفتار/داستانی که از آن نام گفته)
config.ENTITY_AUTO_SCOPE = "source"
_docs2 = _docs + [_ed(80, [], "pod1"), _ed(81, ["آتش"], "pod1")]
autofilter._lex["n"] = -1
_ps = autofilter.plan("سیاوش چرا از آتش گذشت؟", _docs2)
ok(_ps["scope"] == "source" and _ps["scope_sources"] == ["pod1"] and _ps["count"] == 14,
   f"حالت منبع: فقط pod1 (۱۲ اشاره)؛ گنجور با یک اشاره کنار می‌رود؛ همهٔ ۱۴ بخش pod1 جستجو می‌شوند {_ps.get('scope_sources')} {_ps.get('count')}")
ok("پادکست" in _ps["note"] and "سیاوش" in _ps["note"], f"متن چیپ حالت منبع {_ps['note']}")
config.ENTITY_AUTO_SRC_MIN = 50
autofilter._lex["n"] = -1
_ps = autofilter.plan("سیاوش چرا از آتش گذشت؟", _docs2)
ok(set(_ps["scope_sources"]) == {"pod1", "ganjoor"}, "هیچ منبعی به حد نرسید: همهٔ منابع دارای نام")
config.ENTITY_AUTO_SRC_MIN = 2
config.ENTITY_AUTO_SCOPE = _osc
# پرسش «چرا»: بافت پیشین بیشتر
ok(search.is_why("سیاوش چرا از آتش گذشت؟") and search.is_why("why did he go") and not search.is_why("رستم چگونه سهراب را شناخت؟"),
   "تشخیص پرسش «چرا»")
config.ENTITY_AUTO_MIN, config.ENTITY_AUTO_MIN_HITS = _om, _oh
autofilter._lex["n"] = -1

# پرسش «چرا» در دو مرحله (WHY_TWO_STAGE)
ok(search.why_notes("[1] برای اثبات بی‌گناهی\n[2] -\n[3] ندارد\nمتن اضافه\n[4] چون سودابه تهمت زد.") ==
   [(1, "برای اثبات بی‌گناهی"), (4, "چون سودابه تهمت زد")], "خواندن یادداشت‌های دلیل (سطر «-» و «ندارد» کنار می‌رود)")
_calls = []
_ochat, _ostream, _ots, _olp = llm.chat, llm.chat_stream, config.WHY_TWO_STAGE, config.LLM_PROVIDER
config.LLM_PROVIDER = "ollama"
llm.chat = lambda user, **kw: (_calls.append(("chat", user)), "[1] برای اثبات بی‌گناهی در برابر تهمت سودابه\n[2] -")[1]
llm.chat_stream = lambda prompt, **kw: (_calls.append(("stream", prompt)), iter(["سیاوش برای اثبات بی‌گناهی از آتش گذشت. [1]"]))[1]
_wh = [{"score": 1.0, "payload": {"kind": "speech", "text": "سودابه تهمت زد و سیاوش برای اثبات بی‌گناهی از آتش گذشت", "source_url": "u",
                                  "title": "t", "start": 0, "end": 5, "language": "fa", "extra": {}}}] * 2
config.WHY_TWO_STAGE = True
_ev = list(search._answer_events("سیاوش چرا از آتش گذشت؟", "hybrid", _wh, False, "NF"))
ok([c[0] for c in _calls] == ["chat", "stream"] and "Reason notes" in _calls[1][1] and "تهمت سودابه" in _calls[1][1],
   f"پرسش «چرا»: مرحلهٔ ۱ یادداشت دلیل، مرحلهٔ ۲ پاسخ از روی یادداشت‌ها {[(c[0], c[1][:80]) for c in _calls]}")
ok(any(e["type"] == "stage" and "دلیل‌های یافته‌شده" in e["text"] for e in _ev), "دلیل‌ها در مراحل سایت نشان داده می‌شوند")
_calls.clear()
list(search._answer_events("رستم چگونه سهراب را شناخت؟", "hybrid", _wh, False, "NF"))
ok([c[0] for c in _calls] == ["stream"], "پرسش غیر «چرا»: یک مرحله")
_calls.clear(); config.WHY_TWO_STAGE = False
list(search._answer_events("سیاوش چرا از آتش گذشت؟", "hybrid", _wh, False, "NF"))
ok([c[0] for c in _calls] == ["stream"], "WHY_TWO_STAGE=0: یک مرحله")
llm.chat, llm.chat_stream, config.WHY_TWO_STAGE, config.LLM_PROVIDER = _ochat, _ostream, _ots, _olp

# معیارهای ارزیابی (ir_eval.py) با عددهای دستی
import ir_eval as _ie
_m = _ie.metrics(["a", "x", "b", "y", "z", "c"], {"a": 2, "b": 1, "c": 1, "d": 2})
ok(_m["hit5"] == 1.0 and abs(_m["p5"] - 0.4) < 1e-9 and abs(_m["r10"] - 0.75) < 1e-9 and _m["mrr"] == 1.0,
   "HitRate@5=1، P@5=0.4، Recall@10=3/4 (مرتبطِ داوری‌شده‌ای که پیدا نشد هم در مخرج)، MRR=1")
ok(abs(_m["ap"] - (1 + 2 / 3 + 3 / 6) / 4) < 1e-9, "MAP: (1 + 2/3 + 3/6) / 4")
_ideal = 3 + 3 / math.log2(3) + 1 / 2 + 1 / math.log2(5)
ok(abs(_m["ndcg5"] - 3.5 / _ideal) < 1e-9, "nDCG@5: ایده‌آل از همهٔ مرتبط‌های داوری‌شده (۲،۲،۱،۱)، نه فقط پیدا شده‌ها")
_m = _ie.metrics(["x", "y", "a"], {"a": 1})
ok(_m["hit5"] == 1 and abs(_m["mrr"] - 1 / 3) < 1e-9 and abs(_m["ap"] - 1 / 3) < 1e-9 and _m["r10"] == 1, "مرتبط در رتبهٔ ۳")
ok(_ie.metrics(["x"], {})["ndcg5"] == 0 and _ie.metrics(["x"], {"x": 0})["hit5"] == 0, "بی مرتبط: صفر")
ok(_ie.key({"source_url": "https://ganjoor.net/ferdousi/shahname/sohrab", "extra": {"seq": 7}}) == "gj:sohrab#7"
   and _ie.key({"source_url": "D:\\x\\uploads\\ab12_CD 05 - Track 2.mp3", "start": 1166.1}) == "CD 05 - Track 2.mp3@1166"
   and _ie.key({"source_url": "C:\\a\\b.pdf", "extra": {"seq": 3}}) == "book#3", "کلید پایدار هر بخش")
# بررسی ارجاع‌ها (check_citations)
_ex = ["[1] سهراب پسر رستم بود و مادرش تهمینه نام داشت", "[2] رستم مهره را بر بازوی سهراب دید و او را شناخت",
       "[3] چنین گفت: «بدو گفت کز تو بپرسم سخن / همه هرچه پرسم تو پاسخ بکن»"]
_t, _n = search.check_citations("رستم سهراب را از مهرهٔ روی بازویش شناخت [1].", _ex)
ok("[2]" in _t and "[1]" not in _t and _n, f"ارجاع نادرست به بخشی که ادعا در آن است درست شد: {_t}")
_t, _n = search.check_citations("مادر سهراب تهمینه بود [1].", _ex)
ok(_t == "مادر سهراب تهمینه بود [1]." and not _n, "ارجاع درست دست نمی‌خورد")
_t, _n = search.check_citations("رستم گفت «بدو گفت کز تو بپرسم سخن» [1]. مادر سهراب تهمینه بود [1].", _ex)
ok("[3]" in _t and "تهمینه بود [1]" in _t, f"بیت به بخشی ارجاع داده شد که بیت در آن است: {_t}")
_t, _n = search.check_citations("مادر سهراب تهمینه بود [1]. اسفندیار در هفت‌خان سیمرغ را کشت و جام‌جم را یافت [2].", _ex)
ok("اسفندیار" not in _t and "تهمینه" in _t and _n, f"ادعایی که در هیچ بخشی نیست برداشته شد: {_t}")
_t, _n = search.check_citations("سهراب گفت «ای پدر من از جهان سیر گشته‌ام امروز» [3].", _ex)
ok("«" not in _t and _n, f"نقل‌قول ساختگی برداشته شد: {_t}")

# حافظهٔ پاسخ (ANSWER_CACHE)
_calls.clear()
_ochat, _ostream, _olp, _oret = llm.chat, llm.chat_stream, config.LLM_PROVIDER, search.retrieve
config.LLM_PROVIDER, config.ANSWER_CACHE = "ollama", True
llm.chat_stream = lambda prompt, **kw: (_calls.append("stream"), iter(["مادر سهراب تهمینه بود. [1]"]))[1]
search.retrieve = lambda *a, **kw: [{"id": "1", "score": 1.0, "payload": {"kind": "speech", "text": _ex[0][4:], "source_url": "u",
                                     "title": "t", "start": 0, "end": 5, "language": "fa", "extra": {}}}]
_q = "مادر سهراب که بود؟ (آزمون حافظه)"
_a1 = search.answer(_q, "hybrid", 5, False, filters={"no_auto": True})
_a2 = search.answer(_q, "hybrid", 5, False, filters={"no_auto": True})
ok(_calls == ["stream"] and _a1["answer"] == _a2["answer"] and _a2["sources"], "پرسش تکراری از حافظه (LLM فقط یک بار)")
config.ANSWER_CTX += 1
search.answer(_q, "hybrid", 5, False, filters={"no_auto": True})
ok(_calls == ["stream", "stream"], "با تغییر تنظیمات، حافظه باطل می‌شود")
config.ANSWER_CTX -= 1
llm.chat, llm.chat_stream, config.LLM_PROVIDER, search.retrieve, config.ANSWER_CACHE = _ochat, _ostream, _olp, _oret, False
print("\nهمه تست‌ها گذشت")
