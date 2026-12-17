"""تحلیل بصری ویدیو: استخراج فریم‌های کلیدی (تغییر صحنه/اسلاید) و تحلیل با مدل تصویری محلی (Ollama، مثل gemma3 یا qwen2.5vl).
اگر در فریم جدول، نمودار، اسلاید متنی یا تصویر آموزشی باشد، توضیح + OCR + جدول Markdown استخراج و
به‌صورت chunk قابل جست‌وجو ذخیره می‌شود تا پرسش‌های مربوط به آن‌ها پاسخ داده شود."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import config
import llm


def extract_keyframes(video: Path, out_dir: Path) -> list[tuple[float, Path]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 0:
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    step = max(int(fps * config.FRAME_SAMPLE_SEC), 1)
    out_dir.mkdir(parents=True, exist_ok=True)

    kept, last_small, idx = [], None, 0
    while idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32) / 255
        if last_small is None or np.abs(small - last_small).mean() > config.FRAME_MIN_DIFF:
            t = idx / fps
            h, w = frame.shape[:2]
            if w > 1280:
                frame = cv2.resize(frame, (1280, int(h * 1280 / w)))
            p = out_dir / f"f_{int(t):06d}.jpg"
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            kept.append((t, p))
            last_small = small
        idx += step
    cap.release()

    n0 = len(kept)
    kept = dedup_frames(kept)
    n1 = len(kept)
    budget = frame_budget(total / fps)
    if len(kept) > budget:                            # نمونه‌برداری یکنواخت برای کنترل هزینه
        sel = np.linspace(0, len(kept) - 1, budget).astype(int)
        kept = [kept[i] for i in sorted(set(sel))]
    last_stats.clear()
    last_stats.update(candidates=n0, duplicates=n0 - n1, selected=len(kept), budget=budget)
    print(f"[visual] {n0} فریم متفاوت، {n0 - n1} تکراری حذف شد، {len(kept)} فریم به مدل تصویری می‌رود (سقف برای این طول: {budget})")
    return kept


last_stats: dict = {}


def frame_budget(duration_sec: float) -> int:
    """تعداد فریم متناسب با طول ویدیو (حدود هر VISUAL_SEC_PER_FRAME ثانیه یک فریم)، حداکثر MAX_FRAMES_PER_VIDEO."""
    per = max(1.0, float(getattr(config, "VISUAL_SEC_PER_FRAME", 20)))
    n = int(np.ceil(max(0.0, duration_sec) / per))
    return max(min(config.MAX_FRAMES_PER_VIDEO, 4), min(config.MAX_FRAMES_PER_VIDEO, n))


def _thumb(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if img is None else cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def dedup_frames(frames: list, diff: float | None = None) -> list:
    """فریم‌های تقریباً تکراری نسبت به «هر» فریم نگه‌داشته‌شده (نه فقط فریم قبلی) پیش از مدل تصویری حذف می‌شوند؛
    مثلاً همان نمودار که چند بار در ویدیو برگشته. همان آستانهٔ FRAME_MIN_DIFF. خاموش: VISUAL_DEDUP=0"""
    if not getattr(config, "VISUAL_DEDUP", True) or len(frames) < 2:
        return list(frames)
    diff = float(getattr(config, "VISUAL_DEDUP_DIFF", config.FRAME_MIN_DIFF) if diff is None else diff)
    out, seen = [], []
    for t, p in frames:
        th = _thumb(p)
        if th is not None and any(np.abs(th - s).mean() <= diff for s in seen):
            continue
        if th is not None:
            seen.append(th)
        out.append((t, p))
    return out


PROMPT = """Analyze this video frame. Decide whether it contains INFORMATIVE visual content:
a table, chart/graph, slide with meaningful text, diagram, formula, code, or an explanatory image.
(Plain talking-head shots, backgrounds, logos => has_content=false.)
If has_content=true, extract everything a student might later ask about.
Write texts in the same language as the on-screen content (Persian or English).
Return ONLY JSON:
{"scene_description": "ALWAYS fill: 1-2 sentences in Persian (with English names in parentheses) saying what is visible: characters (name cartoon/fictional characters if you recognize them), objects, setting, actions, visible text. Do not identify real people by face.",
 "has_content": true/false,
 "kind": "table|chart|slide|diagram|formula|code|image",
 "title": "short title",
 "description": "detailed description of what is shown and its meaning",
 "ocr_text": "all readable text on the frame",
 "table_markdown": "tables as Markdown (empty string if none)",
 "objects": [["English name", "Persian name"]] for EVERY distinct thing visible (animals, insects, food, toys, furniture,
             e.g. ["ladybug", "کفشدوزک"], ["lamp", "آباژور"]); look closely and use the most specific name,
 "key_facts": ["important numbers/relations/facts"]}"""


_ocr = None


def ocr_frame(path: Path) -> dict | None:
    """جایگزین سبک برای مدل تصویری (وقتی LLM_PROVIDER=none): OCR فارسی/انگلیسی با EasyOCR (فقط متن روی تصویر)."""
    global _ocr
    try:
        if _ocr is None:
            import easyocr
            _ocr = easyocr.Reader(["fa", "en"], gpu=False)
        lines = _ocr.readtext(str(path), detail=0, paragraph=True)
    except Exception as e:
        print(f"[ocr] {path.name}: {e}")
        return None
    text = "\n".join(lines).strip()
    if len(text) < 25:                      # فریم بدون متن معنادار
        return None
    return {"has_content": True, "kind": "slide", "title": lines[0][:80], "description": "",
            "ocr_text": text, "table_markdown": "", "key_facts": []}


def analyze_frame(path: Path) -> dict | None:
    if config.LLM_PROVIDER == "none":
        return ocr_frame(path)
    try:
        out = llm.parse_json(llm.chat(PROMPT, images=[path.read_bytes()], max_tokens=2000))
        if not out.get("has_content"):
            if config.FRAME_MODE != "all" or not (out.get("scene_description") or out.get("objects")):
                return None
            out.update(kind="scene", title="")
        return out
    except Exception as e:
        print(f"[visual] {path.name}: {e}")
        return None


def analyze_video(video: Path, out_dir: Path, on_frame=None) -> list[dict]:
    """خروجی: لیست {time, frame_path, kind, title, description, ocr_text, table_markdown, key_facts}
    on_frame(i, n, time, result): برای نمایش زندهٔ پیشرفت تحلیل فریم‌ها."""
    return analyze_frames(extract_keyframes(video, out_dir), on_frame)


def analyze_frames(frames: list[tuple[float, Path]], on_frame=None) -> list[dict]:
    if not frames:
        return []
    done = [0]

    def one(tp):
        r = analyze_frame(tp[1])
        done[0] += 1
        if on_frame:
            on_frame(done[0], len(frames), tp[0], r)
        return r
    with ThreadPoolExecutor(max_workers=config.VISION_WORKERS) as ex:
        results = list(ex.map(one, frames))
    out = []
    for (t, p), r in zip(frames, results):
        if r:
            out.append({**r, "time": t, "frame_path": str(p)})
    # حذف فریم‌های تکراری ازنظر محتوا (اسلاید ثابت)
    uniq, seen = [], set()
    for r in out:
        k = (r.get("ocr_text", "")[:80] + r.get("title", "")).strip()
        if k and k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    return uniq


def saved_frames(out_dir: Path) -> list[tuple[float, Path]]:
    """فریم‌هایی که موقع پردازش ویدیو روی دیسک مانده‌اند (همهٔ تغییر صحنه‌ها، نه فقط آن‌هایی که تحلیل شدند)."""
    out = []
    for p in sorted(Path(out_dir).glob("f_*.jpg")):
        try:
            out.append((float(int(p.stem[2:])), p))
        except ValueError:
            pass
    return out


def pick_frames(frames: list, n: int) -> list:
    if n <= 0 or len(frames) <= n:
        return list(frames)
    sel = np.linspace(0, len(frames) - 1, n).astype(int)
    return [frames[i] for i in sorted(set(sel))]
