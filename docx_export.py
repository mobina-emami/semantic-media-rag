"""خروجی Word (.docx) از رونوشت‌های کتابخانه — بدون کتابخانهٔ اضافه (فایل docx همان zip چند فایل XML است).

هر محتوا با عنوان خودش (Heading 1، در «Navigation Pane» ورد دیده می‌شود)، مشخصات (منبع، زبان، مدت) و متن کامل.
ویس‌های چت تلگرام: زیرعنوان برای هر ویس با فرستنده، تاریخ شمسی و ساعت.  PDF/عکس: متن و جدول‌ها از بانک برداری.
times=True: زمان هر جمله [mm:ss] اول خط؛ times=False: جمله‌ها پشت هم به‌صورت پاراگراف.
"""
import io
import json
import re
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape

import config
from textutils import describe_time, fmt_time

FONT = config.DOCX_FONT or "Tahoma"
_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


def _x(t) -> str:
    return escape(_BAD.sub("", str(t or "")))


def _run(text, *, bold=False, color="", size=0, rtl=True) -> str:
    pr = ("<w:b/><w:bCs/>" if bold else "") + (f'<w:color w:val="{color}"/>' if color else "") \
        + (f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' if size else "") + ("<w:rtl/>" if rtl else "")
    return f'<w:r><w:rPr>{pr}</w:rPr><w:t xml:space="preserve">{_x(text)}</w:t></w:r>'


def _p(runs: str, style: str = "", keep_next=False, page_break=False) -> str:
    pr = (f'<w:pStyle w:val="{style}"/>' if style else "") + ("<w:keepNext/>" if keep_next else "") \
        + ("<w:pageBreakBefore/>" if page_break else "") + "<w:bidi/>"
    return f"<w:p><w:pPr>{pr}</w:pPr>{runs}</w:p>"


def _segments_body(segs: list[dict], times: bool) -> list[str]:
    out = []
    if times:
        for s in segs:
            out.append(_p(_run(f"[{fmt_time(s.get('start'))}]  ", color="808080", rtl=False) + _run(s.get("text", ""))))
        return out
    buf, last_end = [], None
    for s in segs:                                   # بدون زمان: جمله‌ها پاراگراف می‌شوند (مکث بلند یا متن طولانی = پاراگراف تازه)
        gap = (s.get("start", 0) - last_end) if last_end is not None else 0
        if buf and (gap > 2.0 or sum(len(x) for x in buf) > 600):
            out.append(_p(_run(" ".join(buf))))
            buf = []
        buf.append((s.get("text") or "").strip())
        last_end = s.get("end", s.get("start", 0))
    if buf:
        out.append(_p(_run(" ".join(buf))))
    return out


def _meta(text: str) -> str:
    return _p(_run(text, color="808080", size=18), style="Meta")


def _media_part(item: dict, times: bool) -> list[str]:
    import pipeline
    key = pipeline.media_key(item["source"])
    tf = config.TRANSCRIPT_DIR / f"{key}.json"
    note = ""
    if tf.exists():
        t = json.loads(tf.read_text(encoding="utf-8"))
        segs, lang = t.get("segments", []), t.get("language", "")
    else:                                            # رونویسی نیمه‌کاره: همان مقداری که تا حالا انجام شده
        part = pipeline.load_partial(item["source"])
        segs, lang = part.get("segments", []), part.get("language", "")
        if part:
            note = f"⚠️ رونویسی نیمه‌کاره است (تا {fmt_time(part.get('done_until', 0))})"
    if not segs:
        return [_p(_run("(متنی برای این محتوا ذخیره نشده است)", color="A00000"))]
    dur = segs[-1].get("end", 0)
    info = [f"منبع: {item['source']}", f"مدت: {fmt_time(dur)}", f"{len(segs)} جمله"] + ([f"زبان: {lang}"] if lang else [])
    out = [_meta(" · ".join(info))]
    if note or item.get("pending_index"):
        out.append(_meta(note or "⏸ هنوز ایندکس نشده (Ollama خاموش بود)"))
    return out + _segments_body(segs, times)


def _chat_part(item: dict, times: bool) -> list[str]:
    import chat_voices
    rec = chat_voices.load_record(item["source"])
    voices = sorted(rec.get("voices", {}).values(), key=lambda v: (v.get("sent_unix", 0), v.get("msg_id", 0)))
    if not voices:
        return [_p(_run("(ویسی رونویسی نشده است)", color="A00000"))]
    out = [_meta(f"{len(voices)} ویس · {chat_voices.type_label(rec.get('type', 'private'))}")]
    for v in voices:
        if v.get("jalali"):
            when = f"{v.get('weekday', '')} {v['jalali']} ({v.get('gregorian', '')}) ساعت {str(v.get('clock', ''))[:5]}"
        else:
            d = describe_time(v.get("sent_unix", 0), config.TIMEZONE)
            when = f"{d['jalali']} ساعت {d['clock'][:5]}"
        head = f"{v.get('sender', '')} — {when}"
        out.append(_p(_run(head), style="Heading2", keep_next=True))
        sub = f"مدت ویس: {fmt_time(v.get('voice_duration', 0))} · پیام شمارهٔ {v.get('msg_id', '')}"
        if v.get("forwarded_from"):
            sub += f" · بازارسال از {v['forwarded_from']}"
        out.append(_meta(sub))
        segs = v.get("segments") or []
        out += _segments_body(segs, times) if segs else [_p(_run("(بی‌صدا یا بدون متن)", color="808080"))]
    return out


def _doc_part(item: dict) -> list[str]:
    """PDF/عکس: متن و جدول‌های ذخیره‌شده در بانک برداری، به ترتیب صفحه."""
    import indexer
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    pts, off = [], None
    if indexer.collection_exists():
        flt = Filter(must=[FieldCondition(key="source_url", match=MatchValue(value=item["source"]))])
        while True:
            got, off = indexer.client().scroll(config.COLLECTION, scroll_filter=flt, limit=256, offset=off,
                                               with_payload=True, with_vectors=False)
            pts += [p.payload for p in got]
            if off is None:
                break
    if not pts:
        return [_p(_run("(متنی برای این محتوا ذخیره نشده است)", color="A00000"))]
    pts.sort(key=lambda p: ((p.get("extra") or {}).get("page", 0), (p.get("extra") or {}).get("seq", 0), p.get("kind") != "text"))
    out, page = [_meta(f"منبع: {item['source']}")], None
    for p in pts:
        pg = (p.get("extra") or {}).get("page")
        if pg and pg != page:
            out.append(_p(_run(f"صفحهٔ {pg}", bold=True), keep_next=True))
            page = pg
        for line in (p.get("text") or "").splitlines():
            if line.strip():
                out.append(_p(_run(line)))
    return out


def build(items: list[dict], times: bool = True, title: str = "") -> bytes:
    now = datetime.now()
    jy = describe_time(now.timestamp(), config.TIMEZONE)
    body = [_p(_run(title or "رونوشت‌ها"), style="Title"),
            _meta(f"{len(items)} محتوا · ساخته‌شده در {jy['jalali']} ساعت {jy['clock'][:5]} · Semantic Media RAG")]
    for i, it in enumerate(items):
        body.append(_p(_run(it.get("title") or it["source"]), style="Heading1", keep_next=True, page_break=i > 0))
        try:
            if it.get("kind") == "chat" or it["source"].startswith("telegram:"):
                body += _chat_part(it, times)
            elif it.get("type") == "document":
                body += _doc_part(it)
            else:
                body += _media_part(it, times)
        except Exception as e:                       # یک مورد خراب کل خروجی را از کار نیندازد
            print(f"[docx] {it['source']}: {e}")
            body.append(_p(_run(f"(خواندن متن این مورد ناموفق بود: {e})", color="A00000")))
    sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" '
            'w:left="1134" w:header="709" w:footer="709" w:gutter="0"/><w:bidi/></w:sectPr>')
    doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f'<w:document xmlns:w="{_W}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
           f'<w:body>{"".join(body)}{sect}</w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CT)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/_rels/document.xml.rels", _DOC_RELS)
        z.writestr("word/styles.xml", _styles())
        z.writestr("word/settings.xml", _SETTINGS)
        z.writestr("word/document.xml", doc)
    return buf.getvalue()


def _safe_name(s: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", s).strip(" .")
    return (s[:80] or "transcripts")


def export(sources: list[str] | None = None, times: bool = True, title: str = "") -> tuple[bytes, str]:
    """خروجی: (بایت‌های فایل docx، نام پیشنهادی فایل)."""
    import pipeline
    lib = pipeline.list_library()
    if sources:
        by = {x["source"]: x for x in lib}
        items = [by[s] for s in sources if s in by]
    else:
        items = lib
    if not items:
        raise ValueError("محتوایی برای خروجی انتخاب نشده است")
    name = items[0].get("title") or "transcripts" if len(items) == 1 else f"رونوشت‌ها {datetime.now():%Y-%m-%d}"
    return build(items, times=times, title=title or (name if len(items) == 1 else "")), _safe_name(name) + ".docx"


_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_CT = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
       '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
       '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
       '<Default Extension="xml" ContentType="application/xml"/>'
       '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
       '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
       '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
       '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
         '</Relationships>')
_DOC_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
             '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
             '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>'
             '</Relationships>')
_SETTINGS = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:settings xmlns:w="{_W}">'
             '<w:themeFontLang w:val="en-US" w:bidi="fa-IR"/></w:settings>')


def _styles() -> str:
    f = _x(FONT)
    fonts = f'<w:rFonts w:ascii="{f}" w:hAnsi="{f}" w:cs="{f}" w:eastAsia="{f}"/>'

    def st(sid, name, size, extra_p="", extra_r="", outline=None):
        ol = f'<w:outlineLvl w:val="{outline}"/>' if outline is not None else ""
        return (f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/><w:basedOn w:val="Normal"/>'
                f'<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:bidi/>{extra_p}{ol}</w:pPr>'
                f'<w:rPr>{extra_r}<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:style>')
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="{_W}">'
            f'<w:docDefaults><w:rPrDefault><w:rPr>{fonts}<w:sz w:val="24"/><w:szCs w:val="24"/>'
            '<w:lang w:val="en-US" w:bidi="fa-IR"/></w:rPr></w:rPrDefault>'
            '<w:pPrDefault><w:pPr><w:bidi/><w:spacing w:after="120" w:line="320" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr></w:pPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>'
            '<w:pPr><w:bidi/></w:pPr><w:rPr><w:rtl/></w:rPr></w:style>'
            + st("Title", "Title", 40, '<w:spacing w:after="200"/><w:jc w:val="center"/>', '<w:b/><w:bCs/><w:color w:val="1F3864"/>')
            + st("Heading1", "heading 1", 32, '<w:spacing w:before="240" w:after="120"/>', '<w:b/><w:bCs/><w:color w:val="1F3864"/>', 0)
            + st("Heading2", "heading 2", 26, '<w:spacing w:before="200" w:after="60"/>', '<w:b/><w:bCs/><w:color w:val="2E74B5"/>', 1)
            + st("Meta", "Meta", 18, '<w:spacing w:after="120"/>', '<w:color w:val="808080"/>')
            + '</w:styles>')
