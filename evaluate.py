"""ارزیابی علمی: HitRate@5 ، MRR ، nDCG@5 برای ۴ روش بازیابی.
  python evaluate.py eval_questions.json [--expand]
فرمت فایل: [{"question": "...", "relevant_urls": ["..."], "time_range": [شروع, پایان]  (اختیاری)}]"""
import json
import math
import sys

import search

MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"]
TOL = 30  # ثانیه تلورانس برای تطبیق بازهٔ زمانی


def is_rel(hit, item) -> bool:
    p = hit["payload"]
    if p["source_url"] not in item["relevant_urls"]:
        return False
    tr = item.get("time_range")
    return True if not tr else (p["end"] >= tr[0] - TOL and p["start"] <= tr[1] + TOL)


def evaluate(items, mode, expand, k=5):
    """=> (HitRate@k, MRR, nDCG@k). نام درست «HitRate» است (دست‌کم یک مرتبط در k تای اول)، نه Recall.
    nDCG: ترتیب ایده‌آل از همهٔ بخش‌های مرتبطِ شناخته‌شده (همهٔ بخش‌های منبع مرتبط در بازهٔ زمانی)، نه فقط نتایج پیدا شده.
    برای معیارهای کامل (P@5، Recall@10، MAP) و برچسب‌های درجه‌دار: ir_eval.py"""
    docs = search._all_docs()["docs"]
    rec, rr, ndcg = [], [], []
    for it in items:
        hits = search.retrieve(it["question"], mode, k, expand)
        rels = [1 if is_rel(h, it) else 0 for h in hits]
        n_rel = sum(1 for d in docs if is_rel(d, it))                   # همهٔ مرتبط‌های بانک
        rec.append(1 if any(rels) else 0)
        rr.append(next((1 / (i + 1) for i, r in enumerate(rels) if r), 0))
        dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(n_rel, k)))
        ndcg.append(dcg / idcg if idcg else 0)
    n = len(items)
    return sum(rec) / n, sum(rr) / n, sum(ndcg) / n


if __name__ == "__main__":
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    expand = "--expand" in sys.argv
    print(f"{'mode':<16}{'HitRate@5':>10}{'MRR':>8}{'nDCG@5':>9}")
    for m in MODES:
        r, mrr, nd = evaluate(items, m, expand)
        print(f"{m:<16}{r:>10.3f}{mrr:>8.3f}{nd:>9.3f}")
