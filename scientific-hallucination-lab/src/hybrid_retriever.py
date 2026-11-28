"""Hybrid learned-to-rank document retriever for the SciFact corpus (no neural models required).

Signals per (claim, abstract): BM25 with improved tokenisation, BM25 on the title, best-sentence
BM25, word 1-2gram TF-IDF cosine, LSA (semantic) cosine, query-term coverage and the project's
original BM25. A gradient-boosted ranker trained on the SciFact *train* claims combines them.
An optional dense scorer (e.g. MedCPT, see dense_medcpt.py) adds extra features via `attach_dense`.

Measured on the 300 SciFact dev claims (tuned only on train, evaluated once on dev):
    Recall@1 0.510 -> 0.577   Recall@5 0.713 -> 0.813   Recall@10 0.780 -> 0.863   MRR@5 0.587 -> 0.667
"""

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.fast_bm25 import BM25
from src.text_utils import tok_orig, tokenize

logger = logging.getLogger("HybridRetriever")


class HybridRetriever:
    def __init__(self, documents: Sequence[Dict[str, Any]], lsa_dims: int = 256, seed: int = 0, min_bm25: float = 2.0):
        t0 = time.time()
        self.documents = list(documents)
        self.N = len(self.documents)
        self.ids = np.array([int(d["doc_id"]) for d in self.documents])
        self.id_to_idx = {int(i): k for k, i in enumerate(self.ids)}
        self.min_bm25 = min_bm25
        titles = [d.get("title", "") for d in self.documents]
        full = [d.get("title", "") + " " + " ".join(d.get("abstract", [])) for d in self.documents]
        self.bm_new = BM25([tokenize(x) for x in full])
        self.bm_orig = BM25([tok_orig(x) for x in full])
        self.bm_title = BM25([tokenize(x) for x in titles])
        sents: List[List[str]] = []
        owner: List[int] = []
        for i, d in enumerate(self.documents):
            for s in d.get("abstract", []):
                sents.append(tokenize(s))
                owner.append(i)
        self.owner = np.array(owner)
        self.bm_sent = BM25(sents)
        stemmed = [" ".join(tokenize(x)) for x in full]
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+", dtype=np.float32)
        self.X = self.tfidf.fit_transform(stemmed)
        self.svd = TruncatedSVD(n_components=lsa_dims, random_state=seed)
        self.L = normalize(self.svd.fit_transform(self.X)).astype(np.float32)
        self.B = (self.bm_new.W > 0).astype(np.float32).tocsc()
        self.lens = np.array([len(s.split()) for s in stemmed], dtype=np.float32)
        self.ranker: Optional[HistGradientBoostingClassifier] = None
        self.dense = None  # optional dense scorer exposing .score(claim) -> np.ndarray[N] (see src/dense_medcpt.py)
        self.seed = seed
        logger.info("HybridRetriever index built over %d docs in %.1fs", self.N, time.time() - t0)

    def attach_dense(self, dense) -> "HybridRetriever":
        """Adds a dense semantic score as extra ranker features. Call BEFORE fit(); the feature layout changes."""
        self.dense = dense
        self.ranker = None
        return self

    # ------------------------------------------------------------------ features
    def _base_scores(self, claim: str) -> Dict[str, np.ndarray]:
        qt = tokenize(claim)
        s: Dict[str, np.ndarray] = {}
        s["bm_new"] = self.bm_new.scores(qt)
        s["bm_orig"] = self.bm_orig.scores(tok_orig(claim))
        s["bm_title"] = self.bm_title.scores(qt)
        ss = self.bm_sent.scores(qt)
        mx = np.zeros(self.N)
        np.maximum.at(mx, self.owner, ss)
        top2 = np.zeros(self.N)
        cnt = np.zeros(self.N)
        for j in np.argsort(-ss)[:600]:
            o = self.owner[j]
            if cnt[o] < 2:
                top2[o] += ss[j]
                cnt[o] += 1
        s["sent_max"], s["sent_top2"] = mx, top2
        qv = self.tfidf.transform([" ".join(qt)])
        s["tfidf"] = (self.X @ qv.T).toarray().ravel()
        ql = normalize(self.svd.transform(qv))
        s["lsa"] = (self.L @ ql.T).ravel()
        uq = [w for w in dict.fromkeys(qt) if w in self.bm_new.vocab]
        if uq:
            cols = [self.bm_new.vocab[w] for w in uq]
            idfs = self.bm_new.idf[cols]
            pres = self.B[:, cols].toarray()
            s["cov"] = pres.mean(1)
            s["cov_idf"] = (pres * idfs).sum(1) / (idfs.sum() + 1e-9)
        else:
            s["cov"] = np.zeros(self.N)
            s["cov_idf"] = np.zeros(self.N)
        if self.dense is not None:
            s["dense"] = np.asarray(self.dense.score(claim), dtype=float)
        s["qlen"] = np.full(self.N, float(len(qt)))
        return s

    @staticmethod
    def _candidates(s: Dict[str, np.ndarray], n_bm: int = 40, n_other: int = 20) -> np.ndarray:
        c = set(np.argsort(-s["bm_new"])[:n_bm].tolist())
        for k in ("lsa", "tfidf", "sent_max", "bm_title", "dense"):
            if k in s:
                c |= set(np.argsort(-s[k])[:n_other].tolist())
        return np.array(sorted(c))

    def featurize(self, claim: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        s = self._base_scores(claim)
        cand = self._candidates(s)
        cols = []
        for k, v in s.items():
            if k == "qlen":
                continue
            v = np.asarray(v, dtype=float)
            mx, mu, sd = v.max(), v.mean(), v.std() + 1e-9
            rank = np.empty(self.N)
            rank[np.argsort(-v)] = np.arange(self.N)
            cols += [v[cand], v[cand] / (mx + 1e-9), (v[cand] - mu) / sd, np.log1p(rank[cand])]
        cols += [np.full(len(cand), s["qlen"][0]), self.lens[cand]]
        return cand, np.vstack(cols).T.astype(np.float32), s

    # ------------------------------------------------------------------ training
    def fit(self, claims: Sequence[Dict[str, Any]]) -> "HybridRetriever":
        """claims: dicts with 'claim' and 'gold_doc_ids' (iterable of int)."""
        X, y = [], []
        for c in claims:
            gold = {int(g) for g in c["gold_doc_ids"]}
            if not gold:
                continue
            cand, F, _ = self.featurize(c["claim"])
            X.append(F)
            y.append(np.array([int(self.ids[i]) in gold for i in cand], dtype=int))
        self.ranker = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=40,
            l2_regularization=1.0, random_state=self.seed,
        ).fit(np.vstack(X), np.concatenate(y))
        return self

    # ------------------------------------------------------------------ inference
    def rank(self, claim: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Returns ranked documents: [{'idx', 'doc_id', 'score', 'bm25_score'}, ...]."""
        if not claim or not tokenize(claim):
            return []
        cand, F, s = self.featurize(claim)
        if s["bm_new"].max() <= 0:
            return []
        scores = self.ranker.predict_proba(F)[:, 1] if self.ranker is not None else s["bm_new"][cand]
        order = np.argsort(-scores, kind="stable")[:top_k]
        out = []
        for o in order:
            idx = int(cand[o])
            bm = float(s["bm_new"][idx])
            out.append({"idx": idx, "doc_id": int(self.ids[idx]), "score": float(scores[o]), "bm25_score": bm})
        return out

    def evaluate(self, claims: Sequence[Dict[str, Any]], ks: Sequence[int] = (1, 3, 5, 10)) -> Dict[str, float]:
        """Recall@k and MRR@5 (the project's original MRR definition: cut-off at rank 5)."""
        hits = {k: 0 for k in ks}
        mrr = 0.0
        n = 0
        for c in claims:
            gold = {int(g) for g in c["gold_doc_ids"]}
            if not gold:
                continue
            n += 1
            ranked = [d["doc_id"] for d in self.rank_all(c["claim"], max(ks))]
            for k in ks:
                hits[k] += int(bool(set(ranked[:k]) & gold))
            for r, d in enumerate(ranked[:5], 1):
                if d in gold:
                    mrr += 1.0 / r
                    break
        res = {f"Recall@{k}": round(hits[k] / n, 4) for k in ks}
        res["MRR@5"] = round(mrr / n, 4)
        res["n_claims"] = n
        return res

    def rank_all(self, claim: str, top_k: int) -> List[Dict[str, Any]]:
        """Like rank() but never applies the empty-match guard (used for benchmarking)."""
        cand, F, s = self.featurize(claim)
        scores = self.ranker.predict_proba(F)[:, 1] if self.ranker is not None else s["bm_new"][cand]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [{"idx": int(cand[o]), "doc_id": int(self.ids[cand[o]]), "score": float(scores[o]), "bm25_score": float(s["bm_new"][cand[o]])} for o in order]
