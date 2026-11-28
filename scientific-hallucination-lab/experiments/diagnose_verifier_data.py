"""Reproduces the diagnostics behind the 'leaky NEI' finding and the evidence-sentence picker comparison.

1. Evidence length by label: NOT_ENOUGH_INFO pairs carry the WHOLE abstract, SUPPORTS/REFUTES only the gold rationale
   sentences -> length alone separates NEI.
2. The TF-IDF+LogReg verifier on (a) the leaky benchmark inputs vs (b) pipeline-realistic inputs (top-2 retrieved sentences).
3. How often the top-k picked sentences contain a gold rationale sentence: original overlap picker vs the trained picker.

Usage (project root):  python -m experiments.diagnose_verifier_data
Related literature: Kumar (BioNLP 2026) and "Evidence Absence Is Not Evidence Insufficiency" (2026) document NEI-construction
artefacts in SciFact-style data.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.improved_engine import _read_jsonl, build_verifier_pairs, get_improved_engine, load_corpus  # noqa: E402
from src.config import PROCESSED_DATA_DIR  # noqa: E402
from src.text_utils import tok_orig  # noqa: E402

LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]


def overlap_pick(claim, sents, k=2):  # the original pipeline's word-overlap picker
    ct = set(tok_orig(claim))
    sc = sorted(((len(ct & set(tok_orig(s))), i) for i, s in enumerate(sents)), key=lambda x: (x[0], -x[1]), reverse=True)
    return [i for _, i in sc[:k]]


def fit_tfidf(X, y):
    best = None
    return Pipeline([("t", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
                     ("c", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))]).fit(X, y)


def main():
    docs = {int(d["doc_id"]): d for d in load_corpus()}
    tr, dv = build_verifier_pairs("train", docs), build_verifier_pairs("dev", docs)
    oracle = {}
    for split in ("train", "dev"):
        for rec in _read_jsonl(Path(PROCESSED_DATA_DIR) / f"{split}_processed.jsonl"):
            for p in rec["evidence_pairs"]:
                oracle[(split, rec["id"], int(p["doc_id"]))] = p["evidence_text"]
    print("1) Words of evidence text given to the ORIGINAL verifier benchmark, by label (train):")
    for lab in LABELS:
        L = [len(oracle[("train", p["group"], p["doc_id"])].split()) for p in tr if p["label"] == lab]
        print(f"   {lab:16s} n={len(L):4d}  mean {np.mean(L):6.1f}  median {np.median(L):5.0f}")

    fmt = lambda c, e: f"{c} [SEP] {e}"
    ytr, ydv = [p["label"] for p in tr], [p["label"] for p in dv]
    leaky = lambda ps, s: [fmt(p["claim"], oracle[(s, p["group"], p["doc_id"])]) for p in ps]
    real = lambda ps: [fmt(p["claim"], " ".join(p["sentences"][i] for i in sorted(overlap_pick(p["claim"], p["sentences"])))) for p in ps]
    m1 = fit_tfidf(leaky(tr, "train"), ytr)
    print("\n2) TF-IDF + LogReg verifier (macro-F1 on the 452 dev pairs)")
    print(f"   leaky benchmark inputs (gold evidence / full abstract for NEI): {f1_score(ydv, m1.predict(leaky(dv, 'dev')), average='macro', labels=LABELS):.3f}"
          f"   (NEI F1 {f1_score(ydv, m1.predict(leaky(dv, 'dev')), average=None, labels=LABELS)[2]:.2f})")
    print(f"   same model on pipeline-realistic inputs (top-2 retrieved)      : {f1_score(ydv, m1.predict(real(dv)), average='macro', labels=LABELS):.3f}")
    m2 = fit_tfidf(real(tr), ytr)
    print(f"   retrained on realistic inputs                                   : {f1_score(ydv, m2.predict(real(dv)), average='macro', labels=LABELS):.3f}")

    eng = get_improved_engine()
    sr = [p for p in dv if p["label"] != "NOT_ENOUGH_INFO" and p["gold"]]
    print(f"\n3) Top-k picked sentences containing >=1 gold rationale sentence ({len(sr)} SUPPORTS/REFUTES dev pairs)")
    for k in (1, 2, 3):
        a = np.mean([bool(set(overlap_pick(p["claim"], p["sentences"], k)) & p["gold"]) for p in sr])
        b = np.mean([bool(set(eng.verifier.ranker.rank(p["claim"], p["sentences"], k)[0]) & p["gold"]) for p in sr])
        print(f"   top-{k}: original overlap picker {a:.1%}   trained picker {b:.1%}")


if __name__ == "__main__":
    main()
