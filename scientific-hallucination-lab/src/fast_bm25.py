"""Vectorised Okapi BM25 (same scoring formula and defaults as `rank_bm25.BM25Okapi`).

Pre-computes the saturated term-frequency matrix once, so scoring a query is a handful of sparse
column additions. Pure numpy/scipy; picklable.
"""

from typing import Dict, List, Sequence

import numpy as np
import scipy.sparse as sp


class BM25:
    def __init__(self, tokenized: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b = k1, b
        vocab: Dict[str, int] = {}
        rows: List[int] = []
        cols: List[int] = []
        vals: List[int] = []
        self.dl = np.array([len(t) for t in tokenized], dtype=float)
        for i, toks in enumerate(tokenized):
            cnt: Dict[int, int] = {}
            for w in toks:
                j = vocab.setdefault(w, len(vocab))
                cnt[j] = cnt.get(j, 0) + 1
            for j, c in cnt.items():
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.vocab = vocab
        self.N = len(tokenized)
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(self.N, max(1, len(vocab))), dtype=float)
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log((self.N - df + 0.5) / (df + 0.5))
        avg = idf.mean() if len(idf) else 0.0
        self.idf = np.where(idf < 0, epsilon * avg, idf)
        self.avgdl = self.dl.mean() if self.N else 1.0
        tfc = tf.tocoo()
        denom = tfc.data + k1 * (1 - b + b * self.dl[tfc.row] / max(self.avgdl, 1e-9))
        w = tfc.data * (k1 + 1) / denom
        self.W = sp.csr_matrix((w, (tfc.row, tfc.col)), shape=tf.shape).tocsc()

    def scores(self, qtokens: Sequence[str]) -> np.ndarray:
        s = np.zeros(self.N)
        for w in qtokens:
            j = self.vocab.get(w)
            if j is None:
                continue
            col = self.W[:, j]
            s[col.indices] += self.idf[j] * col.data
        return s
