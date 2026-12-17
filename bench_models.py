"""مقایسه سرعت مدل‌ها (متن و تصویر):  python bench_models.py gemma3:4b qwen2.5vl:7b llama3.2:3b   (مدل‌های Ollama محلی)
تصویر آزمایشی: D:\\rag\\test.jpg (یا متغیر BENCH_IMG)"""
import os
import sys
import time

import llm

IMG = os.getenv("BENCH_IMG", r"D:\rag\test.jpg")
for m in sys.argv[1:]:
    for label, imgs in (("متن", None), ("تصویر", [open(IMG, "rb").read()] if os.path.exists(IMG) else None)):
        if label == "تصویر" and imgs is None:
            continue
        t = time.time()
        try:
            out = llm.chat("Read the table: what is the accuracy of GPT?" if imgs else "Say hi in one short sentence.",
                           images=imgs, model=m, max_tokens=200)
            print(f"{m:18}{label:7}{time.time() - t:6.1f}s  {out[:50]!r}")
        except Exception as e:
            print(f"{m:18}{label:7}خطا: {str(e)[:90]}")
