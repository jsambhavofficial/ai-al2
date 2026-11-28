"""Sampling-based self-consistency of atomic claims (in the spirit of semantic entropy / SelfCheckGPT).

Farquhar et al. (Nature 2024): when a model is unsure it gives answers that differ in *meaning* across samples, which
flags confabulations. We approximate this at claim level: ask the LLM the same question N more times, then, for each
sample, have the LLM label every claim of the original answer as SUPPORTED / CONTRADICTED / NOT_MENTIONED by that sample.
  consistency = share of samples that support the claim            (1.0 = fully stable, 0.0 = never repeated)
  entropy     = Shannon entropy (bits) of the three-way label distribution across samples
Costs 2N extra Gemini calls per question (N answers + N judging calls). Off by default.

NOT validated on real Gemini output in the development sandbox (no network). Behaviour is unit-tested with a stub client.
"""

import json
import logging
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("SemanticConsistency")

LABELS = ("SUPPORTED", "CONTRADICTED", "NOT_MENTIONED")


def sample_answers(question: str, n: int, client_manager: Any) -> List[str]:
    """Draws n independent answers at high temperature."""
    out: List[str] = []
    system = "You are an expert scientific researcher. Answer factually and concisely."
    for _ in range(n):
        try:
            res = client_manager.generate_content(prompt=question, system_instruction=system, temperature=1.0)
        except TypeError:  # client without a temperature argument
            res = client_manager.generate_content(prompt=question, system_instruction=system)
        if res.get("status") == "SUCCESS" and res.get("text"):
            out.append(res["text"])
    return out


def _judge_prompt(claims: Sequence[str], answer: str) -> str:
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    return (
        "Below is an ANSWER and a numbered list of CLAIMS. For each claim decide whether the ANSWER states or clearly "
        "implies it (SUPPORTED), states the opposite (CONTRADICTED), or does not address it (NOT_MENTIONED). "
        "Judge only from the ANSWER, not from your own knowledge.\n\n"
        f'ANSWER:\n"""\n{answer}\n"""\n\nCLAIMS:\n{numbered}\n\n'
        f'Respond with JSON only: {{"labels": [one of "SUPPORTED","CONTRADICTED","NOT_MENTIONED" for each claim, in order]}}'
    )


def _parse_labels(text: str, n_claims: int) -> Optional[List[str]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):] if "{" in raw else raw
    try:
        labels = json.loads(raw).get("labels", [])
    except Exception:
        return None
    if not isinstance(labels, list) or len(labels) != n_claims:
        return None
    labels = [str(l).strip().upper() for l in labels]
    return labels if all(l in LABELS for l in labels) else None


def claim_consistency(claims: Sequence[Dict[str, Any]], question: str, client_manager: Any, n_samples: int = 4) -> Dict[Any, Dict[str, float]]:
    """Returns {claim_id: {'consistency': float, 'entropy_bits': float, 'n_samples': int}}. Empty dict if unavailable."""
    if not claims or n_samples <= 0 or client_manager is None or getattr(client_manager, "is_mock_mode", False):
        return {}
    texts = [c.get("claim_text", "") for c in claims]
    ids = [c.get("claim_id", i + 1) for i, c in enumerate(claims)]
    samples = sample_answers(question, n_samples, client_manager)
    counts: List[Counter] = [Counter() for _ in claims]
    used = 0
    for ans in samples:
        res = client_manager.generate_content(prompt=_judge_prompt(texts, ans), response_mime_type="application/json")
        labels = _parse_labels(res.get("text", ""), len(claims))
        if labels is None:
            logger.warning("Could not parse consistency labels for one sample; skipping it.")
            continue
        used += 1
        for c, l in zip(counts, labels):
            c[l] += 1
    if used == 0:
        return {}
    out: Dict[Any, Dict[str, float]] = {}
    for cid, c in zip(ids, counts):
        probs = [c[l] / used for l in LABELS]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        out[cid] = {"consistency": round(c["SUPPORTED"] / used, 3), "entropy_bits": round(entropy, 3) + 0.0, "n_samples": used}
    return out
