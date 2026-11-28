"""Atomic claim extraction and decomposition module (Phase 3).

Deconstructs scientific generated text into atomic, independently verifiable factual claims.
Supports both Gemini-guided structured JSON decomposition and deterministic,
scientific-sentence-aware rule-based extraction fallback.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("ClaimExtractor")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class AtomicClaimItem(BaseModel):
    """Pydantic schema representing a single atomic factual claim."""
    claim_id: int = Field(..., description="Unique 1-indexed claim identifier")
    claim_text: str = Field(..., description="Self-contained atomic factual assertion")
    source_sentence: Optional[str] = Field(default="", description="Original context sentence")
    sentence_idx: Optional[int] = Field(default=0, description="0-indexed sentence order")


class ClaimExtractionOutput(BaseModel):
    """Structured extraction container."""
    claims: List[AtomicClaimItem] = Field(default_factory=list)


def split_scientific_sentences(text: str) -> List[str]:
    """Splits scientific text into sentences while protecting scientific abbreviations.

    Protects:
    - e.g., i.e., et al., fig., vs., ca., no., vol.
    - Decimals (e.g., 3.14, 0.05)
    - Chemical names or references with periods
    """
    if not text or not text.strip():
        return []

    cleaned = text.strip()

    # Mask known scientific abbreviations
    abbreviations = [
        (r"\be\.g\.", "__ABBR_EG__"),
        (r"\bi\.e\.", "__ABBR_IE__"),
        (r"\bet al\.", "__ABBR_ETAL__"),
        (r"\bfig\.", "__ABBR_FIG__"),
        (r"\bvs\.", "__ABBR_VS__"),
        (r"\bca\.", "__ABBR_CA__"),
        (r"\bvol\.", "__ABBR_VOL__"),
        (r"\bno\.", "__ABBR_NO__"),
        (r"\bref\.", "__ABBR_REF__"),
        (r"\bapprox\.", "__ABBR_APPROX__"),
    ]

    masked = cleaned
    for pattern, repl in abbreviations:
        masked = re.sub(pattern, repl, masked, flags=re.IGNORECASE)

    # Protect decimals (digits followed by dot and digits)
    masked = re.sub(r"(\d+)\.(\d+)", r"\1__DECIMAL_DOT__\2", masked)

    # Split on sentence boundaries: period, exclamation, question mark followed by whitespace/end
    raw_sentences = re.split(r"(?<=[.!?])\s+", masked)

    final_sentences = []
    for s in raw_sentences:
        # Unmask
        for pattern, repl in abbreviations:
            s = s.replace(repl, pattern.replace("\\", "").replace("b", ""))
        s = s.replace("__DECIMAL_DOT__", ".")
        s = s.strip()

        # Remove leading bullet points or numbers
        s = re.sub(r"^(\d+\.|\*|-|•)\s*", "", s).strip()

        # Ignore empty or conversational meta-statements
        if not s or len(s.split()) < 3:
            continue
        if re.match(r"^(here is|in summary|in conclusion|overall,|to summarize|based on)", s, re.IGNORECASE) and len(s.split()) < 6:
            continue

        final_sentences.append(s)

    return final_sentences


def rule_based_extract_claims(text: str) -> List[Dict[str, Any]]:
    """Deterministic fallback to extract atomic claims by sentence and clause decomposition."""
    sentences = split_scientific_sentences(text)
    claims: List[Dict[str, Any]] = []
    claim_id = 1

    for s_idx, sent in enumerate(sentences):
        # Check if sentence contains contrasting or coordinate clauses with semicolons
        sub_clauses = [c.strip() for c in sent.split(";") if len(c.strip().split()) >= 4]
        if len(sub_clauses) > 1:
            for clause in sub_clauses:
                # Ensure ending punctuation
                c_text = clause if clause.endswith((".", "!", "?")) else clause + "."
                claims.append({
                    "claim_id": claim_id,
                    "claim_text": c_text,
                    "source_sentence": sent,
                    "sentence_idx": s_idx,
                })
                claim_id += 1
        else:
            claims.append({
                "claim_id": claim_id,
                "claim_text": sent,
                "source_sentence": sent,
                "sentence_idx": s_idx,
            })
            claim_id += 1

    return claims


def extract_claims(
    answer: str,
    client_manager: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Extracts atomic scientific factual claims from generated answer text.

    Uses Gemini structured JSON extraction when an active client is available,
    with automatic schema validation and fallback to deterministic scientific decomposition.

    Args:
        answer: Text of the scientific answer to decompose.
        client_manager: Optional GeminiClientManager instance.

    Returns:
        List of dicts, each containing:
            - 'claim_id': int (1-indexed)
            - 'claim_text': str (atomic factual assertion)
            - 'source_sentence': str
            - 'sentence_idx': int
    """
    if not answer or not answer.strip():
        return []

    clean_answer = answer.strip()

    # Determine if Gemini client is active and non-mock
    if client_manager is None:
        try:
            from src.answer_generator import get_client_manager
            client_manager = get_client_manager()
        except Exception:
            client_manager = None

    if client_manager and not client_manager.is_mock_mode:
        system_instruction = (
            "You are a scientific claim verification specialist. Deconstruct the given text into "
            "independent, atomic factual claims. Each claim must be a single verifiable factual statement "
            "in complete grammatical form without pronouns or vague references: restate the subject and any "
            "needed context so the claim can be checked on its own. Extract ONLY verifiable empirical claims "
            "(findings, measurements, mechanisms, associations, causal statements). Skip opinions, hedges "
            "without content, definitions of common terms, transitions and meta-text such as 'this suggests "
            "further research is needed'. "
            "Output strictly valid JSON according to the schema."
        )

        prompt = (
            f"Extract atomic scientific claims from this text:\n\n"
            f"\"\"\"\n{clean_answer}\n\"\"\"\n\n"
            f"Respond with a JSON object format:\n"
            f'{{"claims": [{{"claim_id": 1, "claim_text": "...", "source_sentence": "...", "sentence_idx": 0}}]}}'
        )

        res = client_manager.generate_content(
            prompt=prompt,
            system_instruction=system_instruction,
            response_mime_type="application/json",
        )

        if res["status"] == "SUCCESS" and res["text"]:
            try:
                # Strip markdown codeblocks if model wrapped output
                raw_json = res["text"].strip()
                if raw_json.startswith("```"):
                    raw_json = re.sub(r"^```(?:json)?\s*", "", raw_json)
                    raw_json = re.sub(r"\s*```$", "", raw_json)

                data = json.loads(raw_json)
                validated = ClaimExtractionOutput.model_validate(data)
                if validated.claims:
                    return [c.model_dump() for c in validated.claims]
            except (json.JSONDecodeError, ValidationError) as e:
                logger.warning(f"Failed to validate Gemini claim extraction output ({e}). Falling back to rule-based.")

    # Rule-based fallback (deterministic, fast, zero-credit)
    return rule_based_extract_claims(clean_answer)
