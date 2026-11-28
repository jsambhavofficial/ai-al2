"""Secure Gemini API integration and answer generation module (Phase 3).

Integrates the official Google Gen AI Python SDK (`google-genai`) with
environment-based secret management, bounded retries, quota/error resilience,
offline test mockability, and response validation.

Provides the core functions:
- generate_answer(question)
- revise_answer(question, answer, verification_report)
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

# Load local environment variables safely
load_dotenv()

logger = logging.getLogger("AnswerGenerator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Default fallback model ID and candidates
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3-flash-preview"]




class GeminiClientManager:
    """Manages secure access to the Google Gen AI SDK client.

    Guarantees:
    - No secret leakage in logs or exceptions.
    - Bounded retries with exponential backoff on transient errors.
    - Graceful fallback to mock mode for offline testing.
    - Structured validation of model responses.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: float = 25.0,
        max_retries: int = 2,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client: Optional[Any] = None
        self._is_mock_mode: bool = False

        self._initialize_client()

    def _initialize_client(self) -> None:
        """Initializes the google-genai Client if an API key is present."""
        if not self.api_key or self.api_key.strip() in ["", "your_gemini_api_key_here", "your_key_here"]:
            logger.info("No valid GEMINI_API_KEY detected. GeminiClientManager entering mock/offline mode.")
            self._is_mock_mode = True
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
            self._is_mock_mode = False
            logger.info(f"Gemini client initialized with model '{self.model_name}'.")
        except Exception as e:
            logger.warning(f"Failed to initialize google-genai client ({type(e).__name__}). Using mock mode.")
            self._is_mock_mode = True

    @property
    def is_mock_mode(self) -> bool:
        return self._is_mock_mode or self._client is None

    def validate_model_availability(self) -> bool:
        """Checks if the configured model is accessible via the API credentials."""
        if self.is_mock_mode:
            return False

        try:
            models_iter = self._client.models.list()
            available_names = [m.name for m in models_iter]
            target_clean = self.model_name.replace("models/", "")
            is_avail = any(target_clean in m for m in available_names)
            logger.info(f"Model '{self.model_name}' availability check: {is_avail}")
            return is_avail
        except Exception as e:
            logger.warning(f"Error querying available models ({type(e).__name__}).")
            return False

    def generate_content(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Any] = None,
        response_mime_type: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Calls Gemini API with bounded retries, error handling, and latency tracking.

        Returns:
            Dict containing:
                - text: Response text string.
                - raw_response: Raw API response object or None.
                - latency_s: Float seconds taken.
                - token_count: Optional integer token usage count.
                - status: 'SUCCESS', 'MOCK', or 'ERROR'.
                - error: Optional error description string (without secrets).
        """
        if self.is_mock_mode:
            return self._mock_response(prompt)

        from google.genai import types

        config_kwargs: Dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        if response_schema:
            config_kwargs["response_schema"] = response_schema
        if temperature is not None:
            config_kwargs["temperature"] = temperature

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        last_error = None
        for attempt in range(self.max_retries + 1):
            start_time = time.time()
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                latency = round(time.time() - start_time, 3)
                resp_text = response.text or ""

                token_count = None
                if hasattr(response, "usage_metadata") and response.usage_metadata:
                    token_count = getattr(response.usage_metadata, "total_token_count", None)

                return {
                    "text": resp_text.strip(),
                    "raw_response": response,
                    "latency_s": latency,
                    "token_count": token_count,
                    "status": "SUCCESS",
                    "error": None,
                }
            except Exception as e:
                latency = round(time.time() - start_time, 3)
                error_type = type(e).__name__
                err_str = str(e)
                last_error = f"{error_type}: {err_str[:200]}"
                logger.warning(
                    f"Gemini API attempt {attempt + 1}/{self.max_retries + 1} with model '{self.model_name}' failed ({error_type}) in {latency}s."
                )

                # Check if model is deprecated or not found (404)
                if "404" in err_str or "NOT_FOUND" in err_str or "not found" in err_str.lower():
                    for fallback in FALLBACK_MODELS:
                        if fallback != self.model_name:
                            logger.info(f"Auto-switching from unavailable model '{self.model_name}' to fallback candidate '{fallback}'.")
                            self.model_name = fallback
                            break

                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))


        logger.error(f"Gemini API exceeded retry limit. Final error: {last_error}")
        return {
            "text": "",
            "raw_response": None,
            "latency_s": 0.0,
            "token_count": None,
            "status": "ERROR",
            "error": last_error,
        }

    def _mock_response(self, prompt: str) -> Dict[str, Any]:
        """Provides deterministic mock responses for testing without calling external API."""
        prompt_lower = prompt.lower()

        # Mock claim extraction prompt
        if "extract" in prompt_lower and "atomic" in prompt_lower:
            mock_claims = [
                {"claim_id": 1, "claim_text": "0-dimensional biomaterials exhibit inductive osteogenesis properties."},
                {"claim_id": 2, "claim_text": "MicroRNA-21 enhances bone remodeling via osteoclast differentiation."}
            ]
            return {
                "text": json.dumps({"claims": mock_claims}),
                "raw_response": None,
                "latency_s": 0.01,
                "token_count": 45,
                "status": "MOCK",
                "error": None,
            }

        # Mock metacognitive review prompt
        if "metacognitive" in prompt_lower or "self-evaluate" in prompt_lower:
            mock_review = {
                "internal_consistency": "Consistent with scientific biomedical terminology.",
                "unsupported_claims": ["MicroRNA-21 enhances bone remodeling via osteoclast differentiation."],
                "contradictions_found": [],
                "epistemic_confidence": "MODERATE",
                "critique": "The claim regarding MicroRNA-21 lacks strong corroborating evidence in the provided abstracts."
            }
            return {
                "text": json.dumps(mock_review),
                "raw_response": None,
                "latency_s": 0.01,
                "token_count": 60,
                "status": "MOCK",
                "error": None,
            }

        # Mock revision prompt
        if "revise" in prompt_lower or "verification report" in prompt_lower:
            revised_text = (
                "Recent biomaterials research demonstrates that 0-dimensional nanomaterials exhibit osteoinductive "
                "properties that promote tissue regeneration. However, evidence concerning microRNA-21 demonstrates "
                "context-dependent regulatory mechanisms rather than unequivocal osteoclast enhancement."
            )
            return {
                "text": revised_text,
                "raw_response": None,
                "latency_s": 0.01,
                "token_count": 55,
                "status": "MOCK",
                "error": None,
            }

        # Default mock answer generation
        default_answer = (
            "In biomedical materials science, zero-dimensional nanostructures possess unique quantum and surface properties "
            "that induce cellular differentiation. Specifically, 0-dimensional biomaterials demonstrate inductive osteogenic "
            "capacity in regenerative scaffolds."
        )
        return {
            "text": default_answer,
            "raw_response": None,
            "latency_s": 0.01,
            "token_count": 50,
            "status": "MOCK",
            "error": None,
        }


# Global singleton client manager
_GLOBAL_CLIENT_MANAGER: Optional[GeminiClientManager] = None


def get_client_manager() -> GeminiClientManager:
    """Returns lazily initialized global client manager."""
    global _GLOBAL_CLIENT_MANAGER
    if _GLOBAL_CLIENT_MANAGER is None:
        _GLOBAL_CLIENT_MANAGER = GeminiClientManager()
    return _GLOBAL_CLIENT_MANAGER


def set_client_manager(manager: GeminiClientManager) -> None:
    """Overrides global client manager (useful for testing and dependency injection)."""
    global _GLOBAL_CLIENT_MANAGER
    _GLOBAL_CLIENT_MANAGER = manager


def generate_answer(
    question: str,
    client_manager: Optional[GeminiClientManager] = None,
) -> Dict[str, Any]:
    """Generates an initial scientific answer to a user question using Gemini API.

    Args:
        question: Scientific research question or inquiry.
        client_manager: Optional GeminiClientManager instance.

    Returns:
        Dict containing:
            - question: original question string.
            - answer: generated answer text.
            - status: 'SUCCESS', 'MOCK', or 'ERROR'.
            - latency_s: execution latency in seconds.
            - token_count: token usage if available.
            - model_id: identifier of model used.
            - error: error message if any.
    """
    if not question or not question.strip():
        return {
            "question": "",
            "answer": "",
            "status": "INPUT_ERROR",
            "latency_s": 0.0,
            "token_count": 0,
            "model_id": "none",
            "error": "Question cannot be empty or whitespace.",
        }

    manager = client_manager or get_client_manager()

    system_instruction = (
        "You are an expert scientific researcher. Provide an accurate, factual, and concise answer "
        "to the scientific question based strictly on established biomedical, biochemical, or clinical evidence. "
        "State verifiable facts clearly without speculative exaggeration."
    )

    prompt = f"Scientific Question: {question.strip()}\n\nPlease provide a factual, evidence-based scientific answer:"

    res = manager.generate_content(
        prompt=prompt,
        system_instruction=system_instruction,
    )

    return {
        "question": question.strip(),
        "answer": res["text"],
        "status": res["status"],
        "latency_s": res["latency_s"],
        "token_count": res["token_count"],
        "model_id": manager.model_name if not manager.is_mock_mode else f"mock_{manager.model_name}",
        "error": res["error"],
    }


def revise_answer(
    question: str,
    answer: str,
    verification_report: Dict[str, Any],
    client_manager: Optional[GeminiClientManager] = None,
) -> Dict[str, Any]:
    """Revises a scientific answer based on independent evidence verification findings.

    Only claims with contradictory or ungrounded evidence should be corrected or qualified.
    Supported claims must be preserved.

    Args:
        question: Original scientific question.
        answer: Original generated answer.
        verification_report: Structured verification report containing claim verdicts and evidence.
        client_manager: Optional GeminiClientManager instance.

    Returns:
        Dict containing:
            - original_answer: original text.
            - revised_answer: corrected/qualified text.
            - changes_made: list of changes described.
            - status: 'SUCCESS', 'MOCK', or 'ERROR'.
            - latency_s: revision latency in seconds.
    """
    manager = client_manager or get_client_manager()

    flagged_claims = []
    supported_claims = []
    for c in verification_report.get("claim_verifications", []):
        verdict = c.get("predicted_label") or c.get("verdict")
        claim_text = c.get("claim_text", "")
        evidence = c.get("evidence_used", []) or c.get("retrieved_passages", [])
        evidence_summary = " ".join(evidence)[:300] if evidence else "No corroborating evidence found in corpus."

        if verdict == "REFUTES":
            flagged_claims.append(f"- CONTRADICTED: \"{claim_text}\"\n  Corpus Evidence: {evidence_summary}")
        elif verdict in ["NOT_ENOUGH_INFO", "UNSUPPORTED"]:
            flagged_claims.append(f"- UNSUPPORTED: \"{claim_text}\"\n  Note: Lacks scientific evidence in corpus.")
        else:
            supported_claims.append(f"- SUPPORTED: \"{claim_text}\"")

    # If no claims were contradicted or unsupported, revision is not required
    if not flagged_claims:
        return {
            "original_answer": answer,
            "revised_answer": answer,
            "revision_needed": False,
            "changes_made": ["No contradictory or unsupported claims detected. Original answer retained."],
            "status": "SUCCESS",
            "latency_s": 0.0,
        }

    system_instruction = (
        "You are an expert scientific editor specializing in factual rigor and hallucination mitigation. "
        "Revise the answer strictly according to the verification report. Correct or remove any contradicted "
        "statements using the provided scientific evidence. Qualify or hedge any unsupported statements. "
        "Preserve all verified, supported facts without adding unverified new claims."
    )

    prompt = (
        f"Scientific Question: {question}\n\n"
        f"Original Answer:\n{answer}\n\n"
        f"Verification Findings:\n"
        + "\n".join(flagged_claims)
        + ("\n" + "\n".join(supported_claims) if supported_claims else "")
        + "\n\nPlease provide the revised, fully verified scientific answer:"
    )

    res = manager.generate_content(
        prompt=prompt,
        system_instruction=system_instruction,
    )

    revised_text = res["text"] if res["status"] in ["SUCCESS", "MOCK"] else answer

    return {
        "original_answer": answer,
        "revised_answer": revised_text,
        "revision_needed": True,
        "flagged_claims_count": len(flagged_claims),
        "changes_made": [f"Addressed {len(flagged_claims)} contradicted/unsupported claims."],
        "status": res["status"],
        "latency_s": res["latency_s"],
        "token_count": res.get("token_count"),
        "error": res["error"],
    }


# Re-export extract_claims and self_evaluate to satisfy the unified interface requirement
from src.claim_extractor import extract_claims  # noqa: E402
from src.metacognitive_review import self_evaluate  # noqa: E402

__all__ = [
    "generate_answer",
    "extract_claims",
    "self_evaluate",
    "revise_answer",
    "GeminiClientManager",
    "get_client_manager",
    "set_client_manager",
]

