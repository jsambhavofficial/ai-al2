"""Improved evidence engine: hybrid learned retrieval + trained evidence-sentence picker + learned verifier
+ learned claim-level aggregator + conformal acceptance gate (+ optional neural / MiniCheck signals).

`ImprovedEngine.verify()` is a drop-in replacement for the pipeline's (retrieve -> verify_claim) step. It returns the same
keys the pipeline / risk scoring / UI already consume (predicted_label, confidence, class_probabilities,
retrieved_documents[...selected_passage, bm25_score...], retrieval_status, ...) plus a `conformal` block.

Artifacts live in models/improved/engine.joblib. If they are missing, or were saved with an incompatible
scikit-learn / numpy version, the engine retrains itself from data/ (about 4 minutes, CPU only).
Set IMPROVED_AUTOTRAIN=0 to disable the automatic retraining.
"""

import copy
import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CORPUS_DIR, DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR, SPLITS_DIR
from src.conformal import ConformalGate
from src.hybrid_retriever import HybridRetriever
from src.learned_verifier import LABELS, L2I, LearnedVerifier
from src.scope_gate import ScopeGate

logger = logging.getLogger("ImprovedEngine")

IMPROVED_MODEL_DIR = Path(MODELS_DIR) / "improved"
ENGINE_PATH = IMPROVED_MODEL_DIR / "engine.joblib"
PUBMEDQA_ENGINE_PATH = IMPROVED_MODEL_DIR / "engine_pubmedqa.joblib"
MODEL_VERSION = "improved_hybrid_ltr_gbm_v2"


def use_pubmedqa_corpus() -> bool:
    """USE_PUBMEDQA_CORPUS=1 adds the 1,000 PubMedQA abstracts to the retrieval corpus (separate engine file; default is SciFact only)."""
    return os.getenv("USE_PUBMEDQA_CORPUS", "0") == "1"


def active_engine_path() -> Path:
    return PUBMEDQA_ENGINE_PATH if use_pubmedqa_corpus() else ENGINE_PATH


# --------------------------------------------------------------------------- data helpers
def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus() -> List[Dict[str, Any]]:
    docs = _read_jsonl(Path(CORPUS_DIR) / "corpus.jsonl")
    if use_pubmedqa_corpus():
        from src.pubmedqa import corpus_docs

        docs = docs + corpus_docs()
    return docs


def load_claims(split: str) -> List[Dict[str, Any]]:
    return _read_jsonl(Path(SPLITS_DIR) / f"claims_{split}.jsonl")


def claim_labels(split: str) -> Dict[int, str]:
    return {r["id"]: r["label"] for r in _read_jsonl(Path(PROCESSED_DATA_DIR) / f"{split}_processed.jsonl")}


def load_offtopic_claims(splits=("select",)) -> List[str]:
    """Hand-written off-corpus claims used as negatives for the scope gate (see data/offtopic_claims.jsonl)."""
    path = Path(DATA_DIR) / "offtopic_claims.jsonl"
    return [r["claim"] for r in _read_jsonl(path) if r.get("split") in splits] if path.exists() else []


def gold_doc_ids(rec: Dict[str, Any]) -> set:
    g = list(rec.get("evidence", {}).keys()) or [str(d) for d in rec.get("cited_doc_ids", [])]
    return {int(x) for x in g}


def retrieval_records(split: str) -> List[Dict[str, Any]]:
    return [{"claim": r["claim"], "gold_doc_ids": gold_doc_ids(r)} for r in load_claims(split)]


def build_verifier_pairs(split: str, docs_by_id: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """(claim, cited abstract) pairs with label and gold rationale-sentence indices; evidence is NEVER pre-selected."""
    raw = {r["id"]: r for r in load_claims(split)}
    pairs = []
    for rec in _read_jsonl(Path(PROCESSED_DATA_DIR) / f"{split}_processed.jsonl"):
        for p in rec.get("evidence_pairs", []):
            did = int(p["doc_id"])
            if did not in docs_by_id:
                continue
            gold = set()
            for e in raw[rec["id"]].get("evidence", {}).get(str(did), []):
                gold |= set(e["sentences"])
            pairs.append({
                "claim": rec["claim"], "doc_id": did, "label": p["label"], "gold": gold,
                "sentences": docs_by_id[did].get("abstract", []), "group": rec["id"],
            })
    return pairs


# --------------------------------------------------------------------------- claim-level aggregation
def claim_features(docs_out: Sequence[Dict[str, Any]], k: int = 3) -> np.ndarray:
    """Fixed-length features from up to k retrieved papers: per-paper verdict probabilities + retrieval scores + aggregates."""
    v: List[float] = []
    for i in range(k):
        if i < len(docs_out):
            p = docs_out[i]["verdict_probabilities"]
            v += [p["SUPPORTS"], p["REFUTES"], p["NOT_ENOUGH_INFO"], docs_out[i]["retrieval_score"], docs_out[i]["bm25_score"]]
        else:
            v += [0.0, 0.0, 1.0, 0.0, 0.0]
    P = np.array([[d["verdict_probabilities"][l] for l in LABELS] for d in docs_out]) if docs_out else np.array([[0.0, 0.0, 1.0]])
    v += [P[:, 0].max(), P[:, 1].max(), P[:, 2].min(), P[:, 2].mean(), float(len(docs_out)), (1 - P[:, 2]).max()]
    return np.array(v, dtype=float)


def _blend_support(probs: Dict[str, float], p_supported: float, w: float) -> Dict[str, float]:
    """Mixes an external P(supported) (e.g. MiniCheck) into SUPPORTS and rescales the other classes to keep a distribution."""
    s = probs["SUPPORTS"]
    new_s = (1 - w) * s + w * float(np.clip(p_supported, 0.0, 1.0))
    scale = (1 - new_s) / (1 - s) if s < 1.0 else 0.0
    return {"SUPPORTS": new_s, "REFUTES": probs["REFUTES"] * scale, "NOT_ENOUGH_INFO": probs["NOT_ENOUGH_INFO"] * scale}


# --------------------------------------------------------------------------- the engine
class ImprovedEngine:
    def __init__(self, retriever: HybridRetriever, verifier: LearnedVerifier, meta: Optional[Dict[str, Any]] = None,
                 aggregator: Any = None, conformal: Optional[ConformalGate] = None):
        self.retriever = retriever
        self.verifier = verifier
        self.meta = meta or {}
        self.aggregator = aggregator
        self.conformal = conformal
        self.conformal_alpha = 0.10
        self.scope_gate: Optional[ScopeGate] = None  # abstains on claims unrelated to the corpus
        # optional, never persisted: enabled at runtime (see get_improved_engine / enable_*)
        self.neural = None
        self.neural_weight = 0.0
        self.minicheck = None
        self.minicheck_weight = 0.0

    # ---- optional signals
    def enable_neural(self, neural_verifier: Any, weight: float = 0.5) -> "ImprovedEngine":
        self.neural, self.neural_weight = neural_verifier, float(weight)
        return self

    def enable_minicheck(self, scorer: Any, weight: float = 0.3) -> "ImprovedEngine":
        self.minicheck, self.minicheck_weight = scorer, float(weight)
        return self

    # ---- persistence
    @staticmethod
    def _env_meta() -> Dict[str, str]:
        return {"sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version()}

    @staticmethod
    def _compatible(saved: Dict[str, str]) -> bool:
        cur = ImprovedEngine._env_meta()
        mm = lambda v: ".".join(v.split(".")[:2])
        return mm(saved.get("sklearn", "")) == mm(cur["sklearn"]) and saved.get("numpy", "").split(".")[0] == cur["numpy"].split(".")[0]

    def save(self, path: Optional[Path] = None) -> None:
        path = Path(path) if path is not None else active_engine_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.meta["env"] = self._env_meta()
        joblib.dump({"retriever": self.retriever, "verifier": self.verifier, "aggregator": self.aggregator,
                     "conformal": self.conformal, "scope_gate": self.scope_gate, "meta": self.meta}, path, compress=3)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ImprovedEngine":
        blob = joblib.load(Path(path) if path is not None else active_engine_path())
        if blob.get("meta", {}).get("model_version") != MODEL_VERSION:
            raise RuntimeError("Saved engine is from a different model version; retraining.")
        if not cls._compatible(blob.get("meta", {}).get("env", {})):
            raise RuntimeError(f"Saved engine was built with {blob.get('meta', {}).get('env')}, current env is {cls._env_meta()}")
        eng = cls(blob["retriever"], blob["verifier"], blob["meta"], blob.get("aggregator"), blob.get("conformal"))
        eng.scope_gate = blob.get("scope_gate")
        return eng

    # ---- training
    @classmethod
    def train(cls, train_splits=("train",), dense: Any = None, with_aggregator: bool = True, oof_folds: int = 3, verbose: bool = True) -> "ImprovedEngine":
        t0 = time.time()
        docs = load_corpus()
        docs_by_id = {int(d["doc_id"]): d for d in docs}
        retr = HybridRetriever(docs)
        if dense is not None:
            retr.attach_dense(dense)
        recs, pairs, ids, labels = [], [], [], []
        for s in train_splits:
            claims = load_claims(s)
            lab = claim_labels(s)
            recs += retrieval_records(s)
            pairs += build_verifier_pairs(s, docs_by_id)
            ids += [c["id"] for c in claims]
            labels += [lab[c["id"]] for c in claims]
        retr.fit(recs)
        ver = LearnedVerifier().fit(pairs)
        meta = {"model_version": MODEL_VERSION, "trained_on": list(train_splits), "n_train_claims": len(recs),
                "n_train_pairs": len(pairs), "dense_retrieval": dense is not None,
                "corpus": "SciFact + PubMedQA PQA-L abstracts" if use_pubmedqa_corpus() else "SciFact", "n_corpus_docs": len(docs)}
        engine = cls(retr, ver, meta)
        if with_aggregator:
            engine._fit_claim_level(recs, pairs, ids, labels, oof_folds)
        engine.fit_scope_gate([r["claim"] for r in recs])
        meta["train_seconds"] = round(time.time() - t0, 1)
        if verbose:
            logger.info("ImprovedEngine trained in %.1fs (%d claims, %d verifier pairs)", time.time() - t0, len(recs), len(pairs))
        return engine

    def fit_scope_gate(self, in_scope_claims: Sequence[str], alpha: float = 0.05) -> "ImprovedEngine":
        """Calibrates the out-of-scope gate (needs data/offtopic_claims.jsonl; skipped with a warning if absent)."""
        off = load_offtopic_claims(("select", "train"))
        if not off:
            logger.warning("data/offtopic_claims.jsonl not found: the out-of-scope gate is disabled.")
            self.scope_gate = None
            return self
        self.scope_gate = ScopeGate(alpha).fit(self.retriever, in_scope_claims, off)
        self.meta["scope_gate"] = {"alpha": alpha, "n_in_scope": self.scope_gate.n_in_scope, "n_off_topic": self.scope_gate.n_off_topic}
        return self

    def _fit_claim_level(self, recs, pairs, ids, labels, folds: int) -> None:
        """Out-of-fold per-paper verdicts -> learned claim-level aggregator -> conformal gate (no train-set leakage)."""
        claims_text = [r["claim"] for r in recs]
        feats: List[np.ndarray] = [None] * len(recs)  # type: ignore
        for a, b in KFold(folds, shuffle=True, random_state=0).split(np.arange(len(recs))):
            in_fold = {ids[i] for i in a}
            rf = copy.copy(self.retriever)  # shares the (read-only) index, owns its ranker
            rf.ranker = None
            rf.fit([recs[i] for i in a])
            vf = LearnedVerifier().fit([p for p in pairs if p["group"] in in_fold])
            fold_engine = ImprovedEngine(rf, vf)
            for i in b:
                feats[i] = claim_features(fold_engine._retrieve_and_verify(claims_text[i], 3)[0])
        X = np.vstack(feats)
        y = np.array([L2I[l] for l in labels])
        make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))
        cv_p = cross_val_predict(make(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
        self.meta["aggregator_cv_macro_f1"] = round(float(f1_score(y, cv_p.argmax(1), average="macro")), 4)
        self.aggregator = make().fit(X, y)
        # conformal gate: P(SUPPORTS) of known-FALSE (REFUTES) claims, scored out-of-sample
        self.conformal = ConformalGate().fit(cv_p[y == L2I["REFUTES"], L2I["SUPPORTS"]])
        self.meta["conformal_n_calibration"] = self.conformal.n_calibration

    # ---- inference
    def _doc_probs(self, claim: str, sents: Sequence[str]) -> Dict[str, Any]:
        res = self.verifier.predict_pair(claim, sents)
        probs = dict(res["probs"])
        if self.neural is not None and self.neural_weight > 0:
            n = self.neural.predict(claim, res["evidence_text"])
            probs = {l: (1 - self.neural_weight) * probs[l] + self.neural_weight * n[l] for l in LABELS}
        if self.minicheck is not None and self.minicheck_weight > 0 and res["evidence_text"]:
            probs = _blend_support(probs, self.minicheck.score(res["evidence_text"], claim), self.minicheck_weight)
        res["probs"] = probs
        return res

    def _retrieve_and_verify(self, claim: str, top_k: int):
        ranked = [d for d in self.retriever.rank(claim, top_k=top_k) if d["bm25_score"] >= self.retriever.min_bm25]
        docs_out: List[Dict[str, Any]] = []
        for d in ranked:
            doc = self.retriever.documents[d["idx"]]
            sents = doc.get("abstract", [])
            res = self._doc_probs(claim, sents)
            passage = " ".join(sents[i] for i in res["evidence_idx"])
            docs_out.append({
                "doc_id": d["doc_id"], "title": doc.get("title", ""), "bm25_score": round(d["bm25_score"], 3),
                "retrieval_score": round(d["score"], 4), "sentence_indices": res["evidence_idx"], "selected_passage": passage,
                "full_abstract": " ".join(sents), "verdict": max(res["probs"], key=res["probs"].get), "verdict_probabilities": res["probs"],
            })
        return docs_out, ranked

    def verify(self, claim: str, top_k: int = 3) -> Dict[str, Any]:
        """Retrieve, pick evidence sentences, verify each retrieved paper, aggregate to one verdict (+ conformal flag)."""
        empty = {
            "predicted_label": "NOT_ENOUGH_INFO", "confidence": 1.0,
            "class_probabilities": {"NOT_ENOUGH_INFO": 1.0, "SUPPORTS": 0.0, "REFUTES": 0.0},
            "evidence_used": [], "model_version": MODEL_VERSION, "status": "INSUFFICIENT_EVIDENCE",
            "retrieval_status": "INSUFFICIENT_EVIDENCE", "retrieved_documents": [], "warnings": [],
        }
        if not claim or not claim.strip():
            return {**empty, "confidence": 0.0, "class_probabilities": {l: 0.0 for l in LABELS}, "status": "INPUT_ERROR",
                    "retrieval_status": "INPUT_ERROR", "warnings": ["Empty or whitespace-only claim provided."]}
        scope_score = None
        if self.scope_gate is not None and os.getenv("IMPROVED_SCOPE_GATE", "1") != "0":
            scope_score = self.scope_gate.score(self.retriever, claim)
            if self.scope_gate.out_of_scope(scope_score):
                empty.update({"out_of_scope": True, "scope_score": scope_score, "scope_threshold": self.scope_gate.threshold,
                              "warnings": ["This claim looks unrelated to the topics covered by the SciFact corpus, so no verdict is given (out of scope)."]})
                return empty
        docs_out, ranked = self._retrieve_and_verify(claim, top_k)
        if not ranked:
            empty["warnings"] = ["No documents in the SciFact corpus matched this claim well enough."]
            return empty
        if self.aggregator is not None:
            p = self.aggregator.predict_proba(claim_features(docs_out, 3)[None, :])[0]
            probs = {l: float(p[i]) for i, l in enumerate(LABELS)}
        else:  # fallback rule: the paper with the strongest non-NEI signal decides
            probs = max((d["verdict_probabilities"] for d in docs_out), key=lambda q: 1.0 - q["NOT_ENOUGH_INFO"])
        label = max(probs, key=probs.get)
        out = {
            "predicted_label": label, "confidence": float(probs[label]), "class_probabilities": probs,
            "evidence_used": [d["selected_passage"] for d in docs_out if d["selected_passage"]],
            "model_version": MODEL_VERSION, "status": "SUCCESS", "retrieval_status": "SUCCESS",
            "retrieved_documents": docs_out, "warnings": [], "out_of_scope": False, "scope_score": scope_score,
        }
        if self.conformal is not None:
            out["conformal"] = {
                "alpha": self.conformal_alpha, "threshold": self.conformal.threshold(self.conformal_alpha),
                "p_supports": probs["SUPPORTS"], "certified_supported": self.conformal.accept(probs["SUPPORTS"], self.conformal_alpha),
                "meaning": "P(a REFUTED claim is certified as supported) <= alpha, assuming SciFact-like claims",
            }
        return out


# --------------------------------------------------------------------------- singleton access
_ENGINE: Optional[ImprovedEngine] = None
_ENGINE_KEY: Optional[str] = None  # which engine file _ENGINE came from (SciFact-only vs +PubMedQA)


def improved_artifacts_available() -> bool:
    return active_engine_path().exists() or os.getenv("IMPROVED_AUTOTRAIN", "1") != "0"


def get_improved_engine() -> ImprovedEngine:
    """Loads the saved engine; retrains automatically if missing/incompatible (unless IMPROVED_AUTOTRAIN=0).

    Optional signals (off by default): USE_NEURAL_VERIFIER=1 (+NEURAL_BLEND_WEIGHT), USE_MINICHECK=1 (+MINICHECK_BLEND_WEIGHT).
    """
    global _ENGINE, _ENGINE_KEY
    key = str(active_engine_path())
    if _ENGINE is not None and (_ENGINE_KEY is None or _ENGINE_KEY == key):
        return _ENGINE
    _ENGINE = None
    _ENGINE_KEY = key
    try:
        _ENGINE = ImprovedEngine.load()
        logger.info("Loaded improved engine from %s", key)
    except Exception as e:
        if os.getenv("IMPROVED_AUTOTRAIN", "1") == "0":
            raise
        logger.warning("Could not load improved engine (%s). Training it now from local data (about 4 minutes)...", e)
        _ENGINE = ImprovedEngine.train()
        try:
            _ENGINE.save()
        except Exception as se:  # read-only disk etc.
            logger.warning("Could not save trained engine: %s", se)
    if os.getenv("USE_NEURAL_VERIFIER", "0") == "1":
        try:
            from src.neural_verifier import NeuralNLIVerifier
            if NeuralNLIVerifier.available():
                _ENGINE.enable_neural(NeuralNLIVerifier().load(), float(os.getenv("NEURAL_BLEND_WEIGHT", "0.5")))
                logger.info("Neural NLI verifier enabled (blend weight %.2f)", _ENGINE.neural_weight)
            else:
                logger.warning("USE_NEURAL_VERIFIER=1 but models/finetuned_nli is missing; run `python -m src.finetune_nli`.")
        except Exception as e:
            logger.warning("Could not enable the neural verifier: %s", e)
    if os.getenv("USE_MINICHECK", "0") == "1":
        try:
            from src.minicheck_scorer import MiniCheckScorer
            _ENGINE.enable_minicheck(MiniCheckScorer(os.getenv("MINICHECK_MODEL", "roberta-large")), float(os.getenv("MINICHECK_BLEND_WEIGHT", "0.3")))
            logger.info("MiniCheck enabled (blend weight %.2f)", _ENGINE.minicheck_weight)
        except Exception as e:
            logger.warning("Could not enable MiniCheck: %s", e)
    return _ENGINE
