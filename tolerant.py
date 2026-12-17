"""بازیابی مقاوم در برابر غلط املایی (درس بازیابی اطلاعات، لکچر ۳: Dictionaries and Tolerant Retrieval).

رونوشت Whisper از ویس‌های محاوره‌ای پر از غلط املایی است («ارائه/ارایه»، «میخوام/می‌خوام»، نام‌ها).
اگر واژهٔ پرسش در واژه‌نامهٔ (Dictionary) شاخص نباشد:
  ۱) با شاخص k-gram (k=2 با نشانهٔ مرز $) نامزدهای هم‌شکل پیدا می‌شوند (ضریب جاکارد ≥ JACCARD_MIN)
  ۲) از میان نامزدها، کمترین فاصلهٔ ویرایشی (Levenshtein) انتخاب می‌شود و در تساوی، واژهٔ پرتکرارتر (df بیشتر)
خروجی یک نسخهٔ اصلاح‌شدهٔ پرسش است که در کنار پرسش اصلی به BM25 داده می‌شود (نه به‌جای آن).
"""
from collections import defaultdict

from textutils import tokenize

JACCARD_MIN = 0.4


def kgrams(term: str, k: int = 2) -> set[str]:
    t = f"${term}$"
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def edit_distance(a: str, b: str) -> int:
    """فاصلهٔ لونشتاین با برنامه‌ریزی پویا (درج، حذف، جایگزینی هرکدام هزینهٔ ۱)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class KGramIndex:
    """شاخص وارونهٔ k-gram → واژه‌ها، به همراه بسامد سندی (df) هر واژه."""

    def __init__(self, docs_tokens: list[list[str]], k: int = 2):
        self.k = k
        self.df: dict[str, int] = defaultdict(int)
        for toks in docs_tokens:
            for t in set(toks):
                self.df[t] += 1
        self.index: dict[str, set[str]] = defaultdict(set)
        for t in self.df:
            for g in kgrams(t, k):
                self.index[g].add(t)

    def suggest(self, term: str) -> str | None:
        if term in self.df or len(term) < 3 or term.isdigit():
            return None
        q = kgrams(term, self.k)
        overlap: dict[str, int] = defaultdict(int)
        for g in q:
            for t in self.index.get(g, ()):
                overlap[t] += 1
        max_ed = 1 if len(term) <= 4 else 2
        best = None
        for t, n in overlap.items():
            jac = n / (len(q) + len(kgrams(t, self.k)) - n)
            if jac < JACCARD_MIN:
                continue
            ed = edit_distance(term, t)
            if ed <= max_ed:
                key = (ed, -self.df[t])
                if best is None or key < best[0]:
                    best = (key, t)
        return best[1] if best else None

    def correct(self, query: str) -> tuple[str, dict[str, str]]:
        """پرسش اصلاح‌شده و جدول تغییرها {واژهٔ اصلی: پیشنهاد}."""
        toks, fixes = tokenize(query), {}
        out = []
        for t in toks:
            s = self.suggest(t)
            if s:
                fixes[t] = s
            out.append(s or t)
        return " ".join(out), fixes
