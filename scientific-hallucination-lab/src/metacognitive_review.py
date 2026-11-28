"""Metacognitive self-evaluation module (Phase 3).

Executes model-based metacognitive self-audit to identify potential errors,
epistemic uncertainty, unsupported claims, and contradictions against retrieved evidence.
Enforces structured schema validation and deterministic offline heuristics when API is inactive.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("MetacognitiveReview")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class MetacognitiveReviewOutput(BaseModel):
    """Pydantic schema for structured self-evaluation."""
    internal_consistency: str = Field(..., description="Assessment of logical coherence")
    unsupported_claims: List[str] = Field(default_factory=list, description="Claims lacking evidence support")
    contradictions_found: List[str] = Field(default_factory=list, description="Statements contradicted by evidence")
    epistemic_confidence: str = Field(default="MODERATE", description="Confidence tier: HIGH, MODERATE, LOW, UNCERTAIN")
    critique: str = Field(..., description="Critical self-evaluation notes")
    suggested_modifications: List[str] = Field(default_factory=list, description="Recommended revisions")


def heuristic_self_evaluate(
    question: str,
    answer: str,
    evidence: Any,
) -> Dict[str, Any]:
    """Deterministic fallback review evaluating lexical grounding between answer and evidence."""
    from src.claim_extractor import rule_based_extract_claims, split_scientific_sentences

    claims = rule_based_extract_claims(answer)
    evidence_text = ""
    if isinstance(evidence, list):
        if evidence and isinstance(evidence[0], dict):
            passages = [d.get("selected_passage", "") or d.get("full_abstract", "") for d in evidence]
            evidence_text = " ".join(passages).lower()
        else:
            evidence_text = " ".join([str(e) for e in evidence]).lower()
    elif isinstance(evidence, str):
        evidence_text = evidence.lower()

    unsupported = []
    contradictions = []

    if not evidence_text.strip():
        unsupported = [c["claim_text"] for c in claims]
        confidence = "UNCERTAIN"
        critique = "No retrieved evidence corpus passages were available to verify claims."
    else:
        # Check token overlap for each claim against evidence
        for c in claims:
            words = set(re.findall(r"\b\w{4,}\b", c["claim_text"].lower()))
            if not words:
                continue
            overlap = [w for w in words if w in evidence_text]
            overlap_ratio = len(overlap) / len(words)
            if overlap_ratio < 0.20:
                unsupported.append(c["claim_text"])

        confidence = "HIGH" if len(unsupported) == 0 else ("MODERATE" if len(unsupported) <= len(claims) // 2 else "LOW")
        critique = (
            f"Heuristic audit found {len(claims) - len(unsupported)}/{len(claims)} claims with direct evidence token overlap."
        )

    return {
        "internal_consistency": "Answer appears structurally coherent.",
        "unsupported_claims": unsupported,
        "contradictions_found": contradictions,
        "epistemic_confidence": confidence,
        "critique": critique,
        "suggested_modifications": [f"Corroborate or qualify: '{u}'" for u in unsupported[:2]],
        "is_llm_generated": False,
        "disclaimer": "Gemini self-evaluation is an additional signal, not proof that a claim is true.",
    }


def self_evaluate(
    question: str,
    answer: str,
    evidence: Any,
    client_manager: Optional[Any] = None,
) -> Dict[str, Any]:
    """Conducts metacognitive self-evaluation on answer with retrieved evidence.

    Combines model critique with evidence alignment. Validates response against schema.

    Args:
        question: Original scientific question.
        answer: Generated scientific answer.
        evidence: Retrieved evidence records or passages.
        client_manager: Optional GeminiClientManager instance.

    Returns:
        Dict containing structured review results, confidence tier, and critique notes.
    """
    if not answer or not answer.strip():
        return {
            "internal_consistency": "Empty input",
            "unsupported_claims": [],
            "contradictions_found": [],
            "epistemic_confidence": "UNCERTAIN",
            "critique": "Input answer was empty.",
            "suggested_modifications": [],
            "is_llm_generated": False,
            "disclaimer": "Gemini self-evaluation is an additional signal, not proof that a claim is true.",
        }

    # Format evidence snippet for LLM review
    evidence_snippets = []
    if isinstance(evidence, list):
        for e in evidence:
            if isinstance(e, dict):
                doc_id = e.get("doc_id", "Unknown")
                p = e.get("selected_passage", "") or e.get("full_abstract", "")
                evidence_snippets.append(f"[Doc {doc_id}]: {p}")
            else:
                evidence_snippets.append(str(e))
    elif isinstance(evidence, str):
        evidence_snippets.append(evidence)

    evidence_str = "\n".join(evidence_snippets[:5]) if evidence_snippets else "No evidence retrieved."

    if client_manager is None:
        try:
            from src.answer_generator import get_client_manager
            client_manager = get_client_manager()
        except Exception:
            client_manager = None

    if client_manager and not client_manager.is_mock_mode:
        system_instruction = (
            "You are a rigorous scientific reviewer conducting a metacognitive self-audit. "
            "Critically analyze the provided answer against the retrieved scientific evidence. "
            "Identify any unsupported statements, epistemic uncertainties, and direct contradictions. "
            "Do not assume the answer is correct just because it sounds plausible. "
            "Output strictly valid JSON according to the schema."
        )

        prompt = (
            f"Scientific Question: {question}\n\n"
            f"Generated Answer:\n{answer}\n\n"
            f"Retrieved Scientific Evidence:\n{evidence_str}\n\n"
            f"Please conduct an objective metacognitive review and return JSON matching:\n"
            f'{{"internal_consistency": "...", "unsupported_claims": [...], "contradictions_found": [...], '
            f'"epistemic_confidence": "HIGH|MODERATE|LOW|UNCERTAIN", "critique": "...", "suggested_modifications": [...]}}'
        )

        res = client_manager.generate_content(
            prompt=prompt,
            system_instruction=system_instruction,
            response_mime_type="application/json",
        )

        if res["status"] == "SUCCESS" and res["text"]:
            try:
                raw_json = res["text"].strip()
                if raw_json.startswith("```"):
                    raw_json = re.sub(r"^```(?:json)?\s*", "", raw_json)
                    raw_json = re.sub(r"\s*```$", "", raw_json)

                data = json.loads(raw_json)
                validated = MetacognitiveReviewOutput.model_validate(data)
                result = validated.model_dump()
                result["is_llm_generated"] = True
                result["latency_s"] = res["latency_s"]
                result["disclaimer"] = "Gemini self-evaluation is an additional signal, not proof that a claim is true."
                return result
            except (json.JSONDecodeError, ValidationError) as e:
                logger.warning(f"Failed to validate Gemini metacognitive review JSON ({e}). Falling back to heuristic.")

    # Fallback to heuristic
    return heuristic_self_evaluate(question, answer, evidence)


SELF_ASSESS_SYSTEM = "You are a calibrated scientific reviewer assessing your own claims. Output strictly valid JSON."


def build_self_assessment_prompt(question: str, claims: List[Dict[str, Any]]) -> str:
    """Prompt for claim-level self-assessment. No evidence is shown on purpose (this is the metacognitive signal)."""
    listing = "\n".join(f'{c.get("claim_id", i + 1)}. {c["claim_text"]}' for i, c in enumerate(claims))
    return (
        f"Scientific question: {question}\n\nClaims you previously asserted:\n{listing}\n\n"
        "For EACH claim, using only your own knowledge (no sources are available), give the probability (integer 0-100) that "
        "the claim is true and a short reason. Be honest about uncertainty; do not default to high numbers.\n"
        'Respond with JSON only: {"claims": [{"claim_id": <id>, "self_confidence": <0-100>, "reason": "<short>"}]}'
    )


def parse_self_assessment(text: str) -> Optional[Dict[Any, Dict[str, Any]]]:
    """{claim_id: {"self_confidence": 0-100, "reason": str}} from the model reply, or None if it cannot be parsed."""
    try:
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
        out: Dict[Any, Dict[str, Any]] = {}
        for item in json.loads(raw).get("claims", []):
            conf = float(item["self_confidence"])
            out[item["claim_id"]] = {"self_confidence": min(100.0, max(0.0, conf)), "reason": str(item.get("reason", ""))}
        return out or None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as e:
        logger.warning(f"Could not parse claim-level self-assessment ({e}); no signal used.")
        return None


def _norm_id(x: Any) -> str:
    """'3', 3 and 'C3' all normalise to '3', so a model that reformats the ids does not silently lose the signal."""
    s = str(x)
    return re.sub(r"\D", "", s) or s


def _align_to_claims(items: List[Any], claims: List[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    """Maps the model's per-claim answers [(model_id, info), ...] onto OUR claim ids (keys keep the caller's own type).

    Matches by normalised id; if no id matches at all but the counts agree, falls back to position."""
    by_id = {_norm_id(i): v for i, v in items}
    out: Dict[Any, Dict[str, Any]] = {}
    for k, c in enumerate(claims):
        cid = c.get("claim_id", k + 1)
        if _norm_id(cid) in by_id:
            out[cid] = by_id[_norm_id(cid)]
    if not out and len(items) == len(claims):
        for k, c in enumerate(claims):
            out[c.get("claim_id", k + 1)] = items[k][1]
    return out


def self_assess_claims(
    question: str,
    claims: List[Dict[str, Any]],
    client_manager: Optional[Any] = None,
) -> Dict[Any, Dict[str, Any]]:
    """Claim-level metacognition: the model rates its OWN confidence in each claim WITHOUT seeing any evidence.

    Returns {claim_id: {"self_confidence": 0-100, "reason": str}}. Returns {} (no signal) in mock mode, on API failure or on
    unparseable output. It never falls back to a heuristic, so a missing signal is never disguised as metacognition.
    One call per answer (all claims in a single JSON).
    """
    if not claims:
        return {}
    if client_manager is None:
        try:
            from src.answer_generator import get_client_manager
            client_manager = get_client_manager()
        except Exception:
            return {}
    if client_manager is None or client_manager.is_mock_mode:
        return {}
    res = client_manager.generate_content(
        prompt=build_self_assessment_prompt(question, claims),
        system_instruction=SELF_ASSESS_SYSTEM,
        response_mime_type="application/json",
    )
    if res.get("status") != "SUCCESS" or not res.get("text"):
        return {}
    parsed = parse_self_assessment(res["text"]) or {}
    return _align_to_claims(list(parsed.items()), claims)  # tolerate ids like "1" / "C1"; keys are OUR claim ids
