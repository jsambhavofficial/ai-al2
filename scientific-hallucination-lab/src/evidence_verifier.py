"""Standardized evidence verification inference interface (Phase 2 & Phase 3).

Exposes the core claim verification contract:
verify_claim(claim: str, evidence: list[str], model_name: str = "auto") -> dict

Supports both the trained TF-IDF baseline and the Cross-Encoder NLI verifier,
with automated graceful fallback, input validation, and calibrated probabilities.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    BASELINE_MODEL_DIR,
    CANONICAL_LABELS,
    LABEL_NOT_ENOUGH_INFO,
    LABEL_REFUTE,
    LABEL_SUPPORT,
    VERIFIER_MODEL_DIR,
)

logger = logging.getLogger("EvidenceVerifier")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Global cached model instances for low-latency repeated inference
_CACHED_BASELINE_PIPELINE = None
_CACHED_NLI_VERIFIER = None


def get_baseline_pipeline():
    """Lazily loads and caches the trained baseline pipeline."""
    global _CACHED_BASELINE_PIPELINE
    if _CACHED_BASELINE_PIPELINE is None:
        from src.train_baseline import load_baseline_pipeline
        _CACHED_BASELINE_PIPELINE = load_baseline_pipeline(BASELINE_MODEL_DIR)
    return _CACHED_BASELINE_PIPELINE


def get_nli_verifier():
    """Lazily loads and caches the Cross-Encoder NLI verifier."""
    global _CACHED_NLI_VERIFIER
    if _CACHED_NLI_VERIFIER is None:
        from src.train_verifier import NliVerifier
        verifier = NliVerifier()
        verifier.load_model()
        _CACHED_NLI_VERIFIER = verifier
    return _CACHED_NLI_VERIFIER


def verify_claim(
    claim: str,
    evidence: Optional[List[str]] = None,
    model_name: str = "auto",
) -> Dict[str, Any]:
    """Verifies a scientific claim against a list of candidate evidence passages.

    Contract:
    Args:
        claim: Scientific claim text to verify.
        evidence: Optional list of candidate evidence sentences or passages.
        model_name: Model selection:
            - 'auto': Attempts NLI verifier, gracefully falls back to baseline if unavailable.
            - 'nli': Strictly uses pretrained Cross-Encoder NLI verifier.
            - 'baseline': Uses TF-IDF + Logistic Regression baseline pipeline.

    Returns:
        dict containing:
            - 'predicted_label': 'SUPPORTS', 'REFUTES', or 'NOT_ENOUGH_INFO'
            - 'confidence': calibrated float probability (0.0 to 1.0)
            - 'class_probabilities': dict of {label: probability}
            - 'evidence_used': list of non-empty evidence passages used
            - 'model_version': identifier of model generating verdict
            - 'status': 'SUCCESS', 'INSUFFICIENT_EVIDENCE', or 'INPUT_ERROR'
            - 'warnings': list of warning strings if any
    """
    warnings: List[str] = []

    # 1. Validate claim input
    if not claim or not claim.strip():
        return {
            "predicted_label": LABEL_NOT_ENOUGH_INFO,
            "confidence": 0.0,
            "class_probabilities": {lbl: 0.0 for lbl in CANONICAL_LABELS},
            "evidence_used": [],
            "model_version": "none",
            "status": "INPUT_ERROR",
            "warnings": ["Empty or whitespace-only claim provided."],
        }

    clean_claim = claim.strip()

    # 2. Validate evidence input
    clean_evidence: List[str] = [
        e.strip() for e in (evidence or []) if e and e.strip()
    ]

    if not clean_evidence:
        return {
            "predicted_label": LABEL_NOT_ENOUGH_INFO,
            "confidence": 1.0,
            "class_probabilities": {
                LABEL_NOT_ENOUGH_INFO: 1.0,
                LABEL_SUPPORT: 0.0,
                LABEL_REFUTE: 0.0,
            },
            "evidence_used": [],
            "model_version": "heuristics_empty_evidence",
            "status": "INSUFFICIENT_EVIDENCE",
            "warnings": ["No candidate evidence provided or all evidence items were empty."],
        }

    # 3. Model dispatch
    chosen_model = model_name.lower().strip()

    if chosen_model in ["nli", "auto"]:
        try:
            nli = get_nli_verifier()
            combined_evidence = " ".join(clean_evidence)
            result = nli.predict_pair(claim=clean_claim, evidence=combined_evidence)
            return {
                "predicted_label": result["predicted_label"],
                "confidence": result["confidence"],
                "class_probabilities": result["class_probabilities"],
                "evidence_used": clean_evidence,
                "model_version": f"cross_encoder_nli_{nli.model_name}",
                "status": "SUCCESS",
                "warnings": warnings,
            }
        except Exception as e:
            if chosen_model == "nli":
                return {
                    "predicted_label": LABEL_NOT_ENOUGH_INFO,
                    "confidence": 0.0,
                    "class_probabilities": {lbl: 0.0 for lbl in CANONICAL_LABELS},
                    "evidence_used": clean_evidence,
                    "model_version": "nli_error",
                    "status": "INPUT_ERROR",
                    "warnings": [f"NLI model execution failed: {e}"],
                }
            logger.warning(f"NLI verifier unavailable ({e}). Falling back to baseline.")
            warnings.append(f"NLI verifier failed ({e}); gracefully fell back to baseline model.")

    # Baseline execution
    from src.train_baseline import predict_with_baseline
    pipeline = get_baseline_pipeline()
    base_res = predict_with_baseline(pipeline, clean_claim, clean_evidence)
    base_res["warnings"].extend(warnings)
    return base_res
