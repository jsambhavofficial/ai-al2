"""Out-of-scope gate: abstain when a claim is unrelated to everything in the SciFact corpus.

Problem: the retriever always returns the "least bad" abstracts, so for a claim about quicksort or Jupiter the verifier can still
emit a weak SUPPORTS/REFUTES. This gate scores how well a claim matches the corpus (BM25 / TF-IDF / LSA / coverage / learned
ranker scores, plus the share of the claim's words the corpus has never seen and their average rarity) with a small logistic
regression, and abstains (NOT_ENOUGH_INFO, `out_of_scope=True`) when the score is below the alpha-quantile of in-scope TRAIN claims.

Training data: in-scope = SciFact train claims (scored out-of-fold, so the threshold is honest); off-topic = hand-written
claims in data/offtopic_claims.jsonl whose `split` is "select" (the "test" half is never used for fitting). Add more off-topic
lines to that file to make the gate stronger. Limits: it detects *clearly off-corpus* claims; claims on biomedical topics that
SciFact simply does not cover cannot be told apart from in-scope ones this way.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.text_utils import tokenize

FEATURES = ["max_bm25", "max_tfidf", "max_lsa", "max_cov_idf", "max_sent_bm25", "ltr_top1", "oov_rate", "mean_idf", "qlen"]


def scope_features(retriever, claim: str) -> Dict[str, float]:
    """Query-level relevance of `claim` to the corpus (single retrieval pass)."""
    cand, F, s = retriever.featurize(claim)
    if retriever.ranker is not None:
        ltr = float(retriever.ranker.predict_proba(F)[:, 1].max())
    else:
        ltr = float(s["bm_new"].max())
    toks = tokenize(claim)
    known = [w for w in toks if w in retriever.bm_new.vocab]
    return {
        "max_bm25": float(s["bm_new"].max()), "max_tfidf": float(s["tfidf"].max()), "max_lsa": float(s["lsa"].max()),
        "max_cov_idf": float(s["cov_idf"].max()), "max_sent_bm25": float(s["sent_max"].max()), "ltr_top1": ltr,
        "oov_rate": 1.0 - len(known) / max(1, len(toks)),
        "mean_idf": float(np.mean([retriever.bm_new.idf[retriever.bm_new.vocab[w]] for w in known])) if known else 0.0,
        "qlen": float(len(toks)),
    }


def feature_matrix(retriever, claims: Sequence[str]) -> np.ndarray:
    rows = []
    for c in claims:
        f = scope_features(retriever, c)  # one retrieval pass per claim
        rows.append([f[name] for name in FEATURES])
    return np.array(rows, dtype=float)


class ScopeGate:
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.threshold = float("-inf")
        self.model: Optional[Any] = None
        self.n_in_scope = 0
        self.n_off_topic = 0

    @staticmethod
    def _make():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))

    def fit_from_features(self, X_in: np.ndarray, X_off: np.ndarray) -> "ScopeGate":
        X = np.vstack([X_in, X_off])
        y = np.r_[np.ones(len(X_in)), np.zeros(len(X_off))]
        oof = cross_val_predict(self._make(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
        self.threshold = float(np.quantile(oof[: len(X_in)], self.alpha))  # in-scope scores are out-of-fold
        self.model = self._make().fit(X, y)
        self.n_in_scope, self.n_off_topic = len(X_in), len(X_off)
        return self

    def fit(self, retriever, in_scope_claims: Sequence[str], off_topic_claims: Sequence[str]) -> "ScopeGate":
        return self.fit_from_features(feature_matrix(retriever, in_scope_claims), feature_matrix(retriever, off_topic_claims))

    def score_features(self, X: np.ndarray) -> np.ndarray:
        return self.model.decision_function(np.atleast_2d(X))

    def score(self, retriever, claim: str) -> float:
        return float(self.score_features(feature_matrix(retriever, [claim]))[0])

    def out_of_scope(self, score: float) -> bool:
        return bool(score < self.threshold)
