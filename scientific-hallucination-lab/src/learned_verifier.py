"""Learned claim verifier trained on *pipeline-realistic* inputs.

Why a new verifier: the original SciFact verifier datasets paired SUPPORTS/REFUTES with 1-2 gold
rationale sentences (~31 words) but NOT_ENOUGH_INFO with the whole abstract (~197 words). Text length
alone separated NEI, so the TF-IDF baseline's "NEI F1 = 0.93" was an artefact; at inference time the
pipeline only ever sees the top retrieved sentences, and the baseline collapsed (macro-F1 0.29).
(The same NEI-construction artefact is documented for SciFact in recent literature: Kumar, BioNLP 2026;
"Evidence Absence Is Not Evidence Insufficiency", 2026.)

This verifier is trained and evaluated on exactly what the pipeline feeds it: the top-2 sentences chosen
by a *trained* sentence ranker from the candidate abstract, for every label alike.
Features: relevance (ranker/BM25/coverage), stance cues (negation, direction, "no effect", numbers) and
two stacked n-gram logistic models (out-of-fold on train), combined by gradient boosting.
"""

import logging
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.sentence_ranker import SentenceRanker, sentence_features
from src.stance_features import stance_feats
from src.text_utils import tokenize

logger = logging.getLogger("LearnedVerifier")

LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
L2I = {l: i for i, l in enumerate(LABELS)}
CLASS_WEIGHT = {0: 1.0, 1: 2.0, 2: 1.0}  # REFUTES is the minority and the costliest to miss


def _tfidf_lr():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)


class LearnedVerifier:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.ranker = SentenceRanker(seed)
        self.sparse: Dict[str, Any] = {}
        self.gbm = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
            l2_regularization=2.0, random_state=seed,
        )
        self.fitted = False
        self.oof_evidence: List[str] = []  # evidence text chosen for each TRAINING pair by the out-of-fold ranker

    # -------------------------------------------------------------- feature rows
    @staticmethod
    def _pair_row(claim: str, sents: Sequence[str], probs: np.ndarray, F: np.ndarray):
        order = np.argsort(-probs, kind="stable")[:2]
        top_idx = [int(i) for i in order]
        ts = [sents[i] for i in top_idx]
        ev = " ".join(ts)
        sp_ = np.sort(probs)[::-1]
        f1 = F[order[0]]
        f2 = F[order[1]] if len(order) > 1 else np.zeros_like(f1)
        ct, et = set(tokenize(claim)), set(tokenize(ev))
        base = [sp_[0], sp_[1] if len(sp_) > 1 else 0.0, float(probs.sum()), len(probs), len(ct & et) / max(1, len(ct))]
        row = base + list(f1[:7]) + list(f2[:3]) + stance_feats(claim, ts[0]) + stance_feats(claim, ev)
        return np.array(row, dtype=np.float32), ev, top_idx

    # ----------------------------------------------------------------- training
    def fit(self, pairs: Sequence[Dict[str, Any]], n_splits: int = 5) -> "LearnedVerifier":
        """pairs: dicts with claim, sentences(list[str]), gold(set[int]), label, group(claim id)."""
        n = len(pairs)
        y = np.array([L2I[p["label"]] for p in pairs])
        groups = np.array([p["group"] for p in pairs])
        feats = [sentence_features(p["claim"], p["sentences"]) for p in pairs]
        has_gold = np.array([p["label"] != "NOT_ENOUGH_INFO" and len(p["sentences"]) > 0 for p in pairs])

        def fit_ranker(idx):
            r = SentenceRanker(self.seed)
            r.fit([(feats[i], pairs[i]["gold"]) for i in idx if has_gold[i]])
            return r

        # out-of-fold sentence probabilities for the training pairs (so train/test selection quality matches)
        oof_probs: List[Any] = [None] * n
        for a, b in GroupKFold(n_splits=n_splits).split(np.zeros(n), groups=groups):
            r = fit_ranker(a)
            for i in b:
                oof_probs[i] = r.predict_from_features(feats[i])
        self.ranker = fit_ranker(list(range(n)))

        rows, evs = [], []
        for p, pr, F in zip(pairs, oof_probs, feats):
            row, ev, _ = self._pair_row(p["claim"], p["sentences"], pr, F)
            rows.append(row)
            evs.append(ev)
        self.oof_evidence = evs
        X = np.vstack(rows)
        texts = {"a": evs, "b": [f"{p['claim']} {e}" for p, e in zip(pairs, evs)]}
        oof_sparse = {k: np.zeros((n, 3)) for k in texts}
        for a, b in GroupKFold(n_splits=n_splits).split(np.zeros(n), groups=groups):
            for k, t in texts.items():
                v, m = _tfidf_lr()
                m.fit(v.fit_transform([t[i] for i in a]), y[a])
                oof_sparse[k][b] = m.predict_proba(v.transform([t[i] for i in b]))
        for k, t in texts.items():
            v, m = _tfidf_lr()
            m.fit(v.fit_transform(t), y)
            self.sparse[k] = (v, m)
        A = np.hstack([X, oof_sparse["a"], oof_sparse["b"]])
        self.gbm.fit(A, y, sample_weight=np.array([CLASS_WEIGHT[t] for t in y]))
        self.fitted = True
        return self

    # ---------------------------------------------------------------- inference
    def predict_pair(self, claim: str, sentences: Sequence[str]) -> Dict[str, Any]:
        """Verdict for one (claim, abstract). Returns class probabilities and the evidence used."""
        if not self.fitted or not sentences:
            return {"probs": {"SUPPORTS": 0.0, "REFUTES": 0.0, "NOT_ENOUGH_INFO": 1.0}, "evidence_idx": [], "evidence_text": ""}
        F = sentence_features(claim, sentences)
        probs = self.ranker.predict_from_features(F)
        row, ev, top_idx = self._pair_row(claim, sentences, probs, F)
        a = self.sparse["a"][1].predict_proba(self.sparse["a"][0].transform([ev]))
        b = self.sparse["b"][1].predict_proba(self.sparse["b"][0].transform([f"{claim} {ev}"]))
        p = self.gbm.predict_proba(np.hstack([row[None, :], a, b]))[0]
        return {"probs": {l: float(p[i]) for i, l in enumerate(LABELS)}, "evidence_idx": sorted(top_idx), "evidence_text": ev}

    def predict_pairs(self, claims_sents: Sequence[Any]) -> List[Dict[str, Any]]:
        return [self.predict_pair(c, s) for c, s in claims_sents]
