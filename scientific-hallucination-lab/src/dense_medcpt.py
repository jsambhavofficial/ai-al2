"""MedCPT dense retrieval signal (Jin et al., Bioinformatics 2023) -- OPTIONAL, needs torch + transformers + internet.

MedCPT is a biomedical retriever (query encoder + article encoder) trained contrastively on PubMed search logs.
This module embeds the 5,183 SciFact abstracts once (cached to disk) and exposes `score(claim) -> np.ndarray[N]`
cosine/dot similarities that HybridRetriever uses as extra learned-to-rank features
(`HybridRetriever.attach_dense(...)` then `fit(...)`).

Model ids follow the public MedCPT model cards: ncbi/MedCPT-Query-Encoder, ncbi/MedCPT-Article-Encoder,
ncbi/MedCPT-Cross-Encoder. They were NOT downloaded or run in the development sandbox: please verify on first use.
Embedding 5,183 abstracts takes ~1-2 min on a GPU, ~15-30 min on CPU (one-off; cached).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger("MedCPT")

QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
CROSS_MODEL = "ncbi/MedCPT-Cross-Encoder"


def _device(device: Optional[str] = None) -> str:
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class MedCPTDense:
    def __init__(self, embeddings: Optional[np.ndarray] = None, doc_ids: Optional[Sequence[int]] = None, device: Optional[str] = None):
        self.embeddings = embeddings  # (N, 768) float32, L2-normalised
        self.doc_ids = np.asarray(doc_ids) if doc_ids is not None else None
        self.device = device
        self._q_tok = None
        self._q_model = None

    # ------------------------------------------------------------------ pickling: never pickle torch models
    def __getstate__(self) -> Dict[str, Any]:
        st = self.__dict__.copy()
        st["_q_tok"] = None
        st["_q_model"] = None
        return st

    # ------------------------------------------------------------------ encoding
    @staticmethod
    def _normalise(x: np.ndarray) -> np.ndarray:
        return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)).astype(np.float32)

    def build(self, documents: Sequence[Dict[str, Any]], batch_size: int = 16) -> "MedCPTDense":
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = _device(self.device)
        tok = AutoTokenizer.from_pretrained(ARTICLE_MODEL)
        model = AutoModel.from_pretrained(ARTICLE_MODEL).to(dev).eval()
        out: List[np.ndarray] = []
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            pairs = [[d.get("title", ""), " ".join(d.get("abstract", []))] for d in batch]
            enc = tok(pairs, truncation=True, padding=True, return_tensors="pt", max_length=512).to(dev)
            with torch.no_grad():
                out.append(model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy())
            if (i // batch_size) % 50 == 0:
                logger.info("MedCPT article embeddings: %d/%d", min(i + batch_size, len(documents)), len(documents))
        self.embeddings = self._normalise(np.vstack(out))
        self.doc_ids = np.array([int(d["doc_id"]) for d in documents])
        return self

    def _embed_query(self, text: str) -> np.ndarray:
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = _device(self.device)
        if self._q_model is None:
            self._q_tok = AutoTokenizer.from_pretrained(QUERY_MODEL)
            self._q_model = AutoModel.from_pretrained(QUERY_MODEL).to(dev).eval()
        enc = self._q_tok([text], truncation=True, padding=True, return_tensors="pt", max_length=64).to(dev)
        with torch.no_grad():
            v = self._q_model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
        return self._normalise(v)[0]

    def score(self, claim: str) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("MedCPTDense has no article embeddings: call build() or load() first.")
        return self.embeddings @ self._embed_query(claim)

    # ------------------------------------------------------------------ cache
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embeddings=self.embeddings, doc_ids=self.doc_ids)

    @classmethod
    def load(cls, path: Path, expected_doc_ids: Optional[Sequence[int]] = None, device: Optional[str] = None) -> "MedCPTDense":
        z = np.load(path)
        if expected_doc_ids is not None and not np.array_equal(z["doc_ids"], np.asarray(expected_doc_ids)):
            raise ValueError("Cached MedCPT embeddings do not match the current corpus order; rebuild them.")
        return cls(z["embeddings"], z["doc_ids"], device)


class MedCPTReranker:
    """Cross-encoder re-ranker (optional). Scores (claim, article) pairs; higher = more relevant."""

    def __init__(self, device: Optional[str] = None):
        self.device = device
        self._tok = None
        self._model = None

    def __getstate__(self) -> Dict[str, Any]:
        st = self.__dict__.copy()
        st["_tok"] = None
        st["_model"] = None
        return st

    def score_pairs(self, claim: str, documents: Sequence[Dict[str, Any]], batch_size: int = 8) -> np.ndarray:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = _device(self.device)
        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(CROSS_MODEL)
            self._model = AutoModelForSequenceClassification.from_pretrained(CROSS_MODEL).to(dev).eval()
        scores: List[float] = []
        for i in range(0, len(documents), batch_size):
            pairs = [[claim, d.get("title", "") + " " + " ".join(d.get("abstract", []))] for d in documents[i:i + batch_size]]
            enc = self._tok(pairs, truncation=True, padding=True, return_tensors="pt", max_length=512).to(dev)
            with torch.no_grad():
                scores += self._model(**enc).logits.squeeze(dim=1).float().cpu().tolist()
        return np.asarray(scores)
