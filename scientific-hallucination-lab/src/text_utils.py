"""Lightweight, dependency-free text utilities shared by the improved retrieval/verification stack.

Why this exists: the original tokenizer kept stop-words and did no stemming, so claims such as
"increases" and papers saying "increased" never matched. Stop-word removal + light stemming +
hyphen splitting raised Recall@5 on the SciFact dev claims from 0.713 to 0.777 (BM25 alone).
"""

import re
from typing import List

STOP = set(
    """a an the of in on at to for from by with without within into onto over under between among about as is are was
    were be been being am do does did doing have has had having it its this that these those there their them they he
    she his her we our you your i not no nor or and but if then than so such can could may might must shall should
    will would also both each other some any all more most many much very which who whom whose what when where why how
    only same just per via using used use based""".split()
)

_RAW = re.compile(r"\b[\w-]+\b")


def tok_orig(text: str) -> List[str]:
    """The project's original tokenizer (kept for the baseline BM25 signal)."""
    return _RAW.findall((text or "").lower())


def light_stem(w: str) -> str:
    """Conservative suffix stripper (no external stemmer dependency)."""
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        return w[:-1] if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz" else w
    if w.endswith("ed") and len(w) > 4:
        w = w[:-2]
        return w[:-1] if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz" else w
    if w.endswith("ly") and len(w) > 5:
        return w[:-2]
    if w.endswith("ions") and len(w) > 6:
        return w[:-4]
    if w.endswith("ion") and len(w) > 5:
        return w[:-3]
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxz":
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    return w


def tokenize(text: str, stop: bool = True, stem: bool = True, split_hyphen: bool = True) -> List[str]:
    """Improved tokenizer: lowercase, split hyphens, drop stop-words, light-stem."""
    toks = _RAW.findall((text or "").lower())
    if split_hyphen:
        toks = [p for w in toks for p in w.split("-") if p]
    if stop:
        toks = [w for w in toks if w not in STOP]
    if stem:
        toks = [light_stem(w) for w in toks]
    return toks
