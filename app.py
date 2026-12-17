"""مرحله ۵: سامانهٔ جویشگر (Streamlit).   اجرا:  streamlit run app.py"""
import streamlit as st

import pipeline
import search

st.set_page_config(page_title="جستجوی معنایی صوت و ویدیو", layout="wide")
st.markdown("<style>body,.stMarkdown{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
st.title("🔎 جستجوی معنایی در صوت و ویدیو (فارسی / English)")

with st.sidebar:
    st.header("افزودن محتوا")
    site = st.text_input("آدرس سایت برای خزش")
    media = st.text_input("یا لینک مستقیم ویدیو/صوت")
    pages = st.number_input("حداکثر صفحه", 1, 200, 10)
    visual = st.checkbox("تحلیل جدول/عکس داخل ویدیو", True)
    if st.button("شروع ایندکس") and (site or media):
        with st.spinner("در حال پردازش..."):
            n = (pipeline.ingest_site([site], pages, with_visual=visual) if site
                 else pipeline.process_media(media, with_visual=visual))
        st.success(f"{n} قطعه ایندکس شد.")
    st.divider()
    mode = st.selectbox("روش بازیابی", ["hybrid_rerank", "hybrid", "dense", "bm25"])
    expand = st.checkbox("گسترش پرسش با LLM", True)
    clean = st.checkbox("متن نتایج بدون غلط املایی", True)
    topk = st.number_input("تعداد نتایج (۰ = خودکار)", 0, 50, 0)

q = st.text_input("پرسش خود را بنویسید (مثلاً دربارهٔ یک جدول یا نمودار داخل ویدیو)")
if q:
    with st.spinner("در حال جستجو..."):
        res = search.answer(q, mode=mode, expand=expand, k=topk or None, clean=clean)
    st.subheader("پاسخ")
    st.write(res["answer"])
    sm = res.get("summary") or {}
    st.subheader(f"منابع ({len(res['sources'])} مورد از {sm.get('found', '?')} نامزد)")
    for s in res["sources"]:
        tier = search.TIER_NAMES.get(s.get("tier"), "")
        with st.expander(f"#{s['rank']} | {tier} | امتیاز ربط: {s['score']:.3f} | {s['kind']} {s['visual_kind']} | {s['title']} | {s['time']}"):
            st.markdown(f"[باز کردن منبع در زمان {s['time']}]({s['link']})")
            st.write(s.get("snippet_clean") or s["snippet"])
            if s.get("snippet_clean"):
                st.caption("متن اصلی (رونوشت دست‌نخورده): " + s["snippet"])
            if s["frame_path"]:
                st.image(s["frame_path"])
