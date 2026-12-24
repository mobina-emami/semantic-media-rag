"""مرحله ۴: قطعه‌بندی، embedding چندزبانه و درج در بانک برداری Qdrant (حالت محلی، بدون سرور)."""
import atexit
import uuid
from dataclasses import dataclass, field, asdict

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import config

_embedder = None
_client = None


@dataclass
class Chunk:
    text: str
    kind: str                 # speech | visual | voice (ویس چت)
    source_url: str
    title: str = ""
    start: float = 0.0
    end: float = 0.0
    language: str = ""
    frame_path: str = ""
    visual_kind: str = ""     # table | chart | slide ...
    page_url: str = ""
    extra: dict = field(default_factory=dict)


def config_load(cls, repo: str, label: str, **kw):
    """بارگذاری مدل sentence-transformers: اگر روی دیسک است بدون اینترنت، وگرنه با اعلام دانلود (و HF_PROXY)."""
    if config.hf_cached(repo):
        try:
            return cls(repo, local_files_only=True, **kw)
        except TypeError:                              # نسخهٔ قدیمی sentence-transformers
            pass
    else:
        print(f"[models] ⬇️ مدل {label} «{repo}» روی دیسک نیست و از HuggingFace دانلود می‌شود (در {config.HF_HUB_CACHE})")
    with config.hf_proxy():
        return cls(repo, **kw)


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = config_load(SentenceTransformer, config.EMBED_MODEL, "ساخت بردار (embedding)")
        _embedder.max_seq_length = 512
    return _embedder


def _embed_ollama(texts: list[str]):
    """بردار از Ollama محلی (POST /api/embed)؛ بدون HuggingFace."""
    import numpy as np
    import requests
    out = []
    for i in range(0, len(texts), 16):
        body = {"model": config.OLLAMA_EMBED_MODEL, "input": texts[i:i + 16], "keep_alive": config.OLLAMA_KEEP_ALIVE}
        try:
            r = requests.post(f"{config.OLLAMA_URL}/api/embed", json=body, timeout=config.OLLAMA_TIMEOUT)
        except requests.ConnectionError as e:
            raise ConnectionError(f"Ollama در {config.OLLAMA_URL} در دسترس نیست؛ برنامهٔ Ollama را اجرا کنید (ollama serve).") from e
        if r.status_code == 404 or (r.status_code >= 400 and "not found" in r.text.lower()):
            raise RuntimeError(f"مدل embedding {config.OLLAMA_EMBED_MODEL!r} روی Ollama نصب نیست؛ اجرا کنید: ollama pull {config.OLLAMA_EMBED_MODEL}")
        if r.status_code == 400:
            # bge-m3 روی Ollama برای بعضی متن‌ها NaN می‌دهد و کل دسته رد می‌شود: یکی‌یکی، و متن مشکل‌دار با فاصله‌گذاری تمیز یا کوتاه‌تر
            out += [_embed_one_ollama(t) for t in texts[i:i + 16]]
            continue
        r.raise_for_status()
        out += r.json()["embeddings"]
    v = np.asarray(out, dtype="float32")
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def _embed_one_ollama(t: str) -> list[float]:
    import requests
    for cand in (t, " ".join(t.split()), t + " .", t[:2000], t[:1000]):
        body = {"model": config.OLLAMA_EMBED_MODEL, "input": [cand], "keep_alive": config.OLLAMA_KEEP_ALIVE}
        r = requests.post(f"{config.OLLAMA_URL}/api/embed", json=body, timeout=config.OLLAMA_TIMEOUT)
        if r.ok:
            return r.json()["embeddings"][0]
    r.raise_for_status()
    raise RuntimeError(f"بردار ساخته نشد: {t[:80]!r}")


def _query_prefix() -> str:
    return config._prefix(config._QP, config.EMBED_QUERY_PREFIX)


def _doc_prefix() -> str:
    return config._prefix(config._DP, config.EMBED_DOC_PREFIX)


def embed(texts: list[str], query: bool = False):
    """بردار سندها (یا با query=True بردار پرسش، با پیشوند پرسشِ مدل)."""
    pre = _query_prefix() if query else _doc_prefix()
    if pre:
        texts = [pre + t for t in texts]
    if config.EMBED_PROVIDER == "ollama":
        return _embed_ollama(texts)
    if config.EMBED_PROVIDER != "hf":
        raise RuntimeError(f"EMBED_PROVIDER={config.EMBED_PROVIDER!r} پشتیبانی نمی‌شود (hf یا ollama)")
    return embedder().encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False)


def embed_query(query: str):
    """بردار پرسش؛ مدل‌هایی مثل qwen3-embedding با دستور پرسش (Instruct/Query) دقیق‌ترند."""
    return embed([query], query=True)[0]


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path=str(config.QDRANT_PATH))
        atexit.register(lambda: getattr(_client, "close", lambda: None)())   # بستن تمیز، بدون خطای پایان برنامه
    return _client


def collection_exists() -> bool:
    return client().collection_exists(config.COLLECTION)


def all_collections() -> list[str]:
    """همهٔ بانک‌های این برنامه (یکی برای هر مدل embedding)."""
    try:
        names = [c.name for c in client().get_collections().collections]
    except Exception:
        names = [n for n in (config.COLLECTION, "media_rag") if client().collection_exists(n)]
    return sorted({n for n in names if n == "media_rag" or n.startswith("media_rag__")})


def _count(name: str) -> int:
    try:
        return client().count(name).count
    except Exception:
        return 0


def other_collections() -> list[tuple[str, int]]:
    """بانک‌های مدل‌های embedding دیگر که داده دارند."""
    return [(n, k) for n in all_collections() if n != config.COLLECTION and (k := _count(n))]


def need_reindex() -> str:
    """اگر بانک مدل فعلی خالی است ولی بانک مدل دیگری داده دارد: پیام راهنما؛ وگرنه رشتهٔ خالی."""
    if collection_exists() and _count(config.COLLECTION):
        return ""
    others = other_collections()
    if not others:
        return ""
    name, n = max(others, key=lambda x: x[1])
    return (f"مدل embedding عوض شده ({config.embed_id()}) و بانک برداری آن هنوز خالی است، ولی بانک «{name}» {n} قطعه دارد. "
            f"یک‌بار اجرا کنید: python reindex.py   (بردارها با مدل جدید از متن ذخیره‌شده ساخته می‌شوند؛ رونویسی دوباره لازم نیست)")


def delete_source(source: str):
    """حذف بردارهای یک منبع از بانک همهٔ مدل‌ها (تا با reindex بعدی برنگردد)."""
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
    for name in all_collections():
        client().delete(name, points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=source))])))


def reindex(src: str | None = None, batch: int = 32, log=print, fresh_words: bool = False) -> int:
    """بردار همهٔ قطعه‌های بانک src با مدل embedding فعلی دوباره ساخته و در بانک فعلی درج می‌شود (شناسه و متن همان).
    src=None: پرداده‌ترین بانک دیگر؛ اگر نبود، خود بانک فعلی (مثلاً برای افزودن واژه‌های انگلیسی به ویدیوهای قبلی).
    fresh_words: واژه‌های انگلیسی همهٔ قطعه‌ها دوباره از LLM پرسیده شود (واژه‌های قبلی کنار گذاشته می‌شود)."""
    import vocab
    others = dict(other_collections())
    if src is None:
        src = max(others, key=others.get) if others else config.COLLECTION
    if not client().collection_exists(src):
        log("بانکی با داده پیدا نشد؛ کاری برای انجام نیست.")
        return 0
    c, total, off, n, words = client(), _count(src), None, 0, 0
    log(f"بازسازی بردارها: «{src}» ({total} قطعه) => «{config.COLLECTION}» با {config.embed_id()}")
    pts_all, all_ch = [], []
    while True:                                       # اول همه خوانده می‌شود (وقتی مبدأ و مقصد یکی است، نوشتن وسط خواندن نباشد)
        pts, off = c.scroll(src, limit=256, offset=off, with_payload=True)
        pts_all += pts
        if off is None:
            break
    for b in range(0, len(pts_all), batch):
        pts = pts_all[b:b + batch]
        chunks = [Chunk(**{k: v for k, v in p.payload.items() if k in Chunk.__dataclass_fields__}) for p in pts]
        if fresh_words:
            for ch in chunks:
                ch.extra.pop("aliases", None)
                ch.extra.pop("aliases_checked", None)
        elif src != config.COLLECTION and c.collection_exists(config.COLLECTION):   # اجرای دوباره بعد از توقف: واژه‌های پیداشده دوباره از LLM پرسیده نشوند
            try:
                done = {str(x.id): x.payload for x in c.retrieve(config.COLLECTION, [str(p.id) for p in pts], with_payload=True)}
            except Exception:
                done = {}
            for p, ch in zip(pts, chunks):
                al = ((done.get(str(p.id)) or {}).get("extra") or {}).get("aliases")
                if al is not None and "aliases" not in ch.extra:
                    ch.extra["aliases"] = vocab.clean(al)            # واژه‌های اشتباه قبلی (از = from) با فیلتر تلفظی حذف می‌شوند
                    if (done.get(str(p.id)) or {}).get("extra", {}).get("aliases_checked"):
                        ch.extra["aliases_checked"] = True
        _upsert(chunks, [str(p.id) for p in pts])
        all_ch += [(str(p.id), ch) for p, ch in zip(pts, chunks)]
        n += len(pts)
        log(f"  {n}/{total}")
    linked = relink([ch for _, ch in all_ch], [i for i, _ in all_ch])
    words = sum(len(ch.extra.get("aliases") or []) for _, ch in all_ch)
    log(f"واژه‌های انگلیسیِ فارسی‌نوشته: {words}" + (f" ({linked} قطعهٔ گفتار از روی تصویرها واژه گرفت)" if linked else ""))
    return n


def check_words(log=print, dry_run: bool = False) -> int:
    """فقط بررسی دوم واژه‌های گفتارِ بانک فعلی (بدون ساخت دوبارهٔ همهٔ بردارها): قطعه‌هایی که واژه‌شان عوض شد دوباره بردار می‌شوند."""
    import vocab
    c = client()
    if not c.collection_exists(config.COLLECTION):
        log("بانکی پیدا نشد.")
        return 0
    pts, off = [], None
    while True:
        got, off = c.scroll(config.COLLECTION, limit=256, offset=off, with_payload=True)
        pts += got
        if off is None:
            break
    pairs = [(str(p.id), Chunk(**{k: v for k, v in p.payload.items() if k in Chunk.__dataclass_fields__})) for p in pts]
    pairs = [(i, ch) for i, ch in pairs if ch.kind in ("speech", "voice") and ch.extra.get("aliases") and not ch.extra.get("aliases_checked")]
    log(f"{len(pairs)} قطعهٔ گفتار واژهٔ بررسی‌نشده دارد")
    if not pairs:
        return 0
    dropped = vocab.verify([ch for _, ch in pairs], dry_run=dry_run)
    if dry_run:
        log(f"(آزمایشی) {dropped} واژه حذف می‌شد؛ در بانک چیزی تغییر نکرد. برای اعمال: python reindex.py --check-words")
        return dropped
    done = [(i, ch) for i, ch in pairs if ch.extra.get("aliases_checked")]
    if done:
        vecs = embed([vocab.index_text(ch.text, ch.extra) for _, ch in done])
        c.upsert(config.COLLECTION, [PointStruct(id=i, vector=v.tolist(), payload=asdict(ch)) for (i, ch), v in zip(done, vecs)])
    log(f"✅ {len(done)} قطعه بررسی شد، {dropped} واژهٔ اشتباه حذف شد" +
        (f" ({len(pairs) - len(done)} قطعه بی‌جواب ماند؛ دوباره اجرا کنید)" if len(done) < len(pairs) else ""))
    return dropped


def relink(chunks: list[Chunk], ids: list[str]) -> int:
    """پیوند تصویر و گفتار روی همهٔ قطعه‌های یک یا چند منبع؛ فقط قطعه‌های تغییرکرده دوباره بردار و درج می‌شوند."""
    import vocab
    changed = sorted(vocab.cross_link(chunks))
    if changed:
        vecs = embed([vocab.index_text(chunks[i].text, chunks[i].extra) for i in changed])
        client().upsert(config.COLLECTION, [PointStruct(id=ids[i], vector=v.tolist(), payload=asdict(chunks[i]))
                                             for i, v in zip(changed, vecs)])
    return len(changed)


def chunk_transcript(segs: list[dict], url: str, title: str, lang: str,
                     max_chars: int = 700, overlap: int = 1) -> list[Chunk]:
    """ادغام قطعات Whisper تا ~۷۰۰ نویسه با هم‌پوشانی یک قطعه؛ زمان شروع/پایان حفظ می‌شود."""
    chunks, buf = [], []
    for s in segs:
        buf.append(s)
        if sum(len(x["text"]) for x in buf) >= max_chars:
            chunks.append(_mk(buf, url, title, lang))
            buf = buf[-overlap:] if overlap else []
    if buf and (not chunks or len(buf) > overlap):
        chunks.append(_mk(buf, url, title, lang))
    return chunks


def _mk(buf, url, title, lang) -> Chunk:
    return Chunk(" ".join(x["text"] for x in buf), "speech", url, title, buf[0]["start"], buf[-1]["end"], lang)


def visual_to_chunk(v: dict, url: str, title: str, lang: str) -> Chunk:
    parts = [f"[{v.get('kind', 'visual')}] {v.get('title', '')}", v.get("scene_description", ""), v.get("description", "")]
    if v.get("table_markdown"):
        parts.append("جدول / Table:\n" + v["table_markdown"])
    if v.get("ocr_text"):
        parts.append("متن روی تصویر / On-screen text: " + v["ocr_text"])
    obj = [o for o in (v.get("objects") or []) if isinstance(o, (list, tuple)) and o and str(o[0]).strip()]
    if obj:
        parts.append("اشیا / Objects: " + "; ".join(" = ".join(str(x).strip() for x in o[:2] if str(x).strip()) for o in obj[:25]))
    if v.get("key_facts"):
        parts.append("نکات کلیدی / Key facts: " + "; ".join(map(str, v["key_facts"])))
    return Chunk("\n".join(p for p in parts if p), "visual", url, title, v["time"], v["time"], lang,
                 v.get("frame_path", ""), v.get("kind", ""))


def add_chunks(chunks: list[Chunk]):
    if not chunks:
        return
    def pid(ch, i):                                   # ویس‌های یک چت source_url مشترک دارند: شمارهٔ پیام هم در شناسه می‌آید
        msg = f"|{ch.extra['msg_id']}" if ch.extra.get("msg_id") is not None else ""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ch.source_url}{msg}|{ch.kind}|{ch.start:.1f}|{i}"))
    _upsert(chunks, [pid(ch, i) for i, ch in enumerate(chunks)])
    print(f"[indexer] {len(chunks)} chunk درج شد.")


def _upsert(chunks: list[Chunk], ids: list[str]):
    import vocab
    vocab.enrich(chunks)                               # «آیس کریم = ice cream = بستنی» (فقط قطعه‌هایی که هنوز ندارند)
    vocab.verify(chunks)                               # «ریلی» در «جاده‌ای و ریلی» فارسی است، نه really (با جملهٔ اطراف)
    vocab.cross_link(chunks)                           # واژهٔ دیده‌شده در تصویر (insect) که در گفتار همان ویدیو آمده (اینسکت)
    if config.ENTITIES:                                # نام شخصیت‌ها و جاها (GLiNER2)؛ فقط payload، متن بردار عوض نمی‌شود
        try:
            import entities
            entities.enrich(chunks)
        except Exception as e:
            print(f"[indexer] استخراج نام‌ها انجام نشد: {e}")
    vecs = embed([vocab.index_text(ch.text, ch.extra) for ch in chunks])
    c = client()
    if not c.collection_exists(config.COLLECTION):
        c.create_collection(config.COLLECTION,
                            vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    else:
        try:
            size = c.get_collection(config.COLLECTION).config.params.vectors.size
        except Exception:
            size = None
        if size and size != vecs.shape[1]:
            raise RuntimeError(f"اندازهٔ بردار مدل embedding فعلی ({vecs.shape[1]}) با بانک «{config.COLLECTION}» ({size}) فرق دارد. "
                               f"اگر COLLECTION را دستی در .env گذاشته‌اید خالی‌اش کنید تا هر مدل بانک خودش را داشته باشد، "
                               f"سپس اجرا کنید: python reindex.py")
    pts = [PointStruct(id=i, vector=v.tolist(), payload=asdict(ch)) for i, ch, v in zip(ids, chunks, vecs)]
    c.upsert(config.COLLECTION, pts)


def compact() -> int:
    """بعد از حذف: فشرده‌سازی فایل بانک برداری محلی تا فضای دیسک واقعاً آزاد شود (VACUUM). خروجی: بایت آزادشده."""
    import sqlite3
    freed = 0
    for f in config.QDRANT_PATH.rglob("*.sqlite"):
        try:
            before = f.stat().st_size
            con = sqlite3.connect(str(f), timeout=30)
            con.execute("VACUUM")
            con.close()
            freed += max(0, before - f.stat().st_size)
        except Exception as e:
            print(f"[indexer] فشرده‌سازی {f.name} ناموفق: {e}")
    return freed
