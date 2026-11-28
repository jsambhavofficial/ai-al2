"""Hallucination risk scoring and policy assessment module (Phase 3).

Computes transparent, interpretable hallucination risk scores combining:
1. Independent verifier verdicts and calibrated probabilities (SUPPORTS, REFUTES, NOT_ENOUGH_INFO)
2. Evidence retrieval relevance (BM25 score and corpus boundary status)
3. Metacognitive self-evaluation signals (consistency and epistemic uncertainty)

Mathematical Policy & Assumptions:
- Contradicted claims (REFUTES) represent maximum hallucination severity: weight = 1.00.
- Unsupported claims (evidence retrieved, but failed to support) represent potential hallucination: weight = 0.60.
- Insufficient-evidence claims (retrieval found no matching documents) represent domain boundary
  gaps, NOT falsehood: weight = 0.35. (Explicitly distinguishes lack of evidence from falsity).
- Supported claims (SUPPORTS) represent verified facts: weight = 0.00.
- Qualitative risk tiers (LOW, MODERATE, HIGH, UNVERIFIABLE) prevent misleading pseudo-percentages.
"""

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("RiskScoring")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Configurable policy weights
WEIGHT_CONTRADICTED = 1.00
WEIGHT_UNSUPPORTED = 0.60
WEIGHT_INSUFFICIENT_EVIDENCE = 0.35
WEIGHT_SUPPORTED = 0.00

# Weight of the claim-level self-confidence signal (src/metacognitive_review.self_assess_claims). Default 0.0 = the signal is
# recorded and flagged but does NOT change the score, because its value has not been calibrated on real Gemini yet.
# Set env SELF_CONFIDENCE_WEIGHT (e.g. 0.15) only after checking its AUROC gain with the answer-level benchmark.
SELF_CONFIDENCE_WEIGHT = float(os.getenv("SELF_CONFIDENCE_WEIGHT", "0.0"))
CONFIDENT_THRESHOLD = 80.0   # self-confidence >= this counts as "confident"
UNSURE_THRESHOLD = 40.0      # self-confidence <= this counts as "unsure"

# Risk tier thresholds
THRESHOLD_LOW = 0.25
THRESHOLD_MODERATE = 0.55


def assess_claim_risk(
    claim_verification: Dict[str, Any],
    support_threshold: float = 0.50,
    refute_threshold: float = 0.45,
) -> Dict[str, Any]:
    """Assesses risk and status for an individual claim based on verification and retrieval."""
    verdict = claim_verification.get("predicted_label", "NOT_ENOUGH_INFO")
    confidence = float(claim_verification.get("confidence", 0.0))
    retrieval_status = claim_verification.get("retrieval_status", "SUCCESS")
    retrieved_docs = claim_verification.get("retrieved_documents", [])

    # Check if retrieval yielded insufficient evidence
    if retrieval_status == "INSUFFICIENT_EVIDENCE" or not retrieved_docs:
        category = "INSUFFICIENT_EVIDENCE"
        risk_weight = WEIGHT_INSUFFICIENT_EVIDENCE
        explanation = (
            "No relevant scientific evidence was found in the corpus. "
            "Claim is not necessarily false, but cannot be verified."
        )
    elif verdict == "REFUTES" and confidence >= refute_threshold:
        category = "CONTRADICTED"
        risk_weight = WEIGHT_CONTRADICTED
        explanation = (
            f"Retrieved scientific evidence contradicts this claim (verifier confidence: {confidence:.2f})."
        )
    elif verdict == "SUPPORTS" and confidence >= support_threshold:
        category = "SUPPORTED"
        risk_weight = WEIGHT_SUPPORTED
        explanation = (
            f"Claim is corroborated by retrieved scientific evidence (verifier confidence: {confidence:.2f})."
        )
    else:
        # Evidence was retrieved, but failed to corroborate or refute
        category = "UNSUPPORTED"
        risk_weight = WEIGHT_UNSUPPORTED
        explanation = (
            "Retrieved evidence passages do not contain sufficient scientific proof to substantiate this claim."
        )

    # Optional: resampling self-consistency (semantic-entropy style, see src/semantic_consistency.py).
    # A claim that is NOT corroborated AND that the model itself rarely repeats is the classic confabulation pattern.
    sc = claim_verification.get("self_consistency")
    if sc is not None:
        sc = float(sc)
        if category in ("UNSUPPORTED", "INSUFFICIENT_EVIDENCE") and sc < 0.5:
            risk_weight = min(WEIGHT_CONTRADICTED, round(risk_weight + 0.20 * (0.5 - sc) / 0.5, 3))
            explanation += f" The model's own resampled answers rarely repeat this claim (self-consistency {sc:.2f})."

    # Claim-level metacognition: the model's own confidence (no evidence shown) vs. what the evidence verifier concluded.
    selfc = claim_verification.get("self_confidence")
    selfc = None if selfc is None else float(selfc)
    confident_unsupported = unsure_supported = False
    if selfc is not None:
        confident_unsupported = category in ("UNSUPPORTED", "CONTRADICTED") and selfc >= CONFIDENT_THRESHOLD
        unsure_supported = category == "SUPPORTED" and selfc <= UNSURE_THRESHOLD
        if confident_unsupported and SELF_CONFIDENCE_WEIGHT > 0:
            risk_weight = min(WEIGHT_CONTRADICTED, round(risk_weight + SELF_CONFIDENCE_WEIGHT, 3))
            explanation += f" The model was confident ({selfc:.0f}/100) without evidence, but the evidence does not back it."

    result = {
        "claim_id": claim_verification.get("claim_id"),
        "claim_text": claim_verification.get("claim_text", ""),
        "category": category,
        "risk_weight": risk_weight,
        "verifier_label": verdict,
        "verifier_confidence": confidence,
        "retrieval_status": retrieval_status,
        "explanation": explanation,
    }
    if sc is not None:
        result["self_consistency"] = sc
    if selfc is not None:
        result["self_confidence"] = selfc
        result["confident_but_unsupported"] = confident_unsupported
        result["unsure_but_supported"] = unsure_supported
    conformal = claim_verification.get("conformal")
    if conformal:
        result["conformal_certified_supported"] = bool(conformal.get("certified_supported"))
    return result


def calculate_risk_score(
    claim_verifications: List[Dict[str, Any]],
    metacognitive_review: Optional[Dict[str, Any]] = None,
    support_threshold: float = 0.50,
    refute_threshold: float = 0.45,
) -> Dict[str, Any]:
    """Calculates overall hallucination risk and recommended policy action.

    Args:
        claim_verifications: List of claim verification output dicts.
        metacognitive_review: Optional metacognitive review dictionary.
        support_threshold: Minimum probability for SUPPORTS verdict.
        refute_threshold: Minimum probability for REFUTES verdict.

    Returns:
        Dict containing:
            - composite_risk_score: float in [0.0, 1.0]
            - qualitative_risk_level: 'LOW', 'MODERATE', 'HIGH', or 'UNVERIFIABLE'
            - action_recommendation: 'ACCEPT', 'REVISE_REQUIRED', 'MANUAL_REVIEW', or 'ABSTAIN'
            - category_counts: counts of SUPPORTED, CONTRADICTED, UNSUPPORTED, INSUFFICIENT_EVIDENCE
            - evaluated_claims: list of assessed claim dicts
            - summary_notes: narrative explanation of risk assessment
    """
    if not claim_verifications:
        return {
            "composite_risk_score": 0.0,
            "qualitative_risk_level": "LOW",
            "action_recommendation": "ACCEPT",
            "category_counts": {
                "SUPPORTED": 0,
                "CONTRADICTED": 0,
                "UNSUPPORTED": 0,
                "INSUFFICIENT_EVIDENCE": 0,
            },
            "evaluated_claims": [],
            "summary_notes": "No claims evaluated.",
        }

    assessed_claims = []
    total_weight = 0.0
    counts = {
        "SUPPORTED": 0,
        "CONTRADICTED": 0,
        "UNSUPPORTED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }

    for cv in claim_verifications:
        assessed = assess_claim_risk(
            cv,
            support_threshold=support_threshold,
            refute_threshold=refute_threshold,
        )
        assessed_claims.append(assessed)
        cat = assessed["category"]
        counts[cat] = counts.get(cat, 0) + 1
        total_weight += assessed["risk_weight"]

    n_claims = len(assessed_claims)
    base_score = total_weight / n_claims if n_claims > 0 else 0.0

    # Metacognitive adjustment (correlated adjustment capped at +/- 0.10)
    meta_adjustment = 0.0
    # The heuristic fallback review (is_llm_generated False) is lexical overlap, not metacognition: it must not move the score.
    if metacognitive_review and metacognitive_review.get("is_llm_generated", True):
        meta_unsupported = metacognitive_review.get("unsupported_claims", [])
        meta_contradictions = metacognitive_review.get("contradictions_found", [])
        meta_confidence = metacognitive_review.get("epistemic_confidence", "MODERATE")

        if meta_contradictions or meta_confidence == "LOW":
            meta_adjustment += 0.08
        elif meta_confidence == "HIGH" and not meta_unsupported:
            meta_adjustment -= 0.05

    composite_score = round(max(0.0, min(1.0, base_score + meta_adjustment)), 3)

    # Determine qualitative risk level
    if counts["INSUFFICIENT_EVIDENCE"] == n_claims:
        qualitative_level = "UNVERIFIABLE"
        action = "ABSTAIN"
        notes = "All claims fall outside the scientific corpus coverage. Abstention recommended."
    elif counts["CONTRADICTED"] > 0:
        qualitative_level = "HIGH"
        action = "REVISE_REQUIRED"
        notes = f"Detected {counts['CONTRADICTED']} contradicted claim(s). Revision strictly required."
    elif composite_score >= THRESHOLD_MODERATE:
        qualitative_level = "HIGH"
        action = "REVISE_REQUIRED"
        notes = "High concentration of uncorroborated claims. Revision required to hedge assertions."
    elif composite_score >= THRESHOLD_LOW:
        qualitative_level = "MODERATE"
        action = "REVISE_REQUIRED" if counts["UNSUPPORTED"] > 0 else "MANUAL_REVIEW"
        notes = f"Moderate risk: {counts['UNSUPPORTED']} uncorroborated claim(s) present."
    else:
        qualitative_level = "LOW"
        action = "ACCEPT"
        notes = "All or majority of claims verified and corroborated by scientific evidence."

    return {
        "composite_risk_score": composite_score,
        "qualitative_risk_level": qualitative_level,
        "action_recommendation": action,
        "category_counts": counts,
        "total_claims": n_claims,
        "confident_but_unsupported_claims": sum(1 for a in assessed_claims if a.get("confident_but_unsupported")),
        "evaluated_claims": assessed_claims,
        "summary_notes": notes,
        "policy_assumptions": {
            "weight_contradicted": WEIGHT_CONTRADICTED,
            "weight_unsupported": WEIGHT_UNSUPPORTED,
            "weight_insufficient_evidence": WEIGHT_INSUFFICIENT_EVIDENCE,
            "weight_supported": WEIGHT_SUPPORTED,
        },
    }
