"""ارزیابی علمی: Recall@5 ، MRR ، nDCG@5 برای ۴ روش بازیابی.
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
    rec, rr, ndcg = [], [], []
    for it in items:
        hits = search.retrieve(it["question"], mode, k, expand)
        rels = [1 if is_rel(h, it) else 0 for h in hits]
        rec.append(1 if any(rels) else 0)
        rr.append(next((1 / (i + 1) for i, r in enumerate(rels) if r), 0))
        dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rels, reverse=True)))  # چینش ایده‌آل همان نتایج
        ndcg.append(dcg / idcg if idcg else 0)
    n = len(items)
    return sum(rec) / n, sum(rr) / n, sum(ndcg) / n


if __name__ == "__main__":
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    expand = "--expand" in sys.argv
    print(f"{'mode':<16}{'Recall@5':>10}{'MRR':>8}{'nDCG@5':>9}")
    for m in MODES:
        r, mrr, nd = evaluate(items, m, expand)
        print(f"{m:<16}{r:>10.3f}{mrr:>8.3f}{nd:>9.3f}")
