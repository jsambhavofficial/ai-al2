"""End-to-end scientific hallucination detection and mitigation pipeline (Phase 3).

Orchestrates the complete 11-step verification and mitigation workflow:
1. Scientific question input
2. Initial answer generation (Gemini)
3. Atomic factual claim decomposition
4. Scientific evidence retrieval from 5,183 SciFact abstracts (BM25)
5. Metacognitive self-evaluation
6. Independent claim verification (Trained Verifier / NLI)
7. Interpretable risk scoring and policy evaluation
8. Evidence-justified answer revision (bounded max revisions)
9. Re-extraction of atomic claims from revised answer
10. Re-retrieval and re-verification of revised claims
11. Structured verification report generation with provenance traceability
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional

from src.answer_generator import (
    GeminiClientManager,
    generate_answer,
    get_client_manager,
    revise_answer,
)
from src.claim_extractor import extract_claims
from src.evidence_retriever import get_evidence_retriever
from src.evidence_verifier import verify_claim
from src.metacognitive_review import self_assess_claims, self_evaluate
from src.risk_scoring import calculate_risk_score
from src.semantic_consistency import claim_consistency

logger = logging.getLogger("ScientificPipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class ScientificHallucinationPipeline:
    """Full end-to-end scientific question answering with hallucination mitigation."""

    def __init__(
        self,
        verifier_model: str = "auto",
        max_revisions: int = 1,
        retrieval_top_k: int = 3,
        client_manager: Optional[GeminiClientManager] = None,
        use_improved: Optional[bool] = None,
        use_consistency: bool = False,
        consistency_samples: int = 4,
    ):
        self.verifier_model = verifier_model
        self.max_revisions = max(0, int(max_revisions))
        self.retrieval_top_k = retrieval_top_k
        self.client_manager = client_manager or get_client_manager()
        self.retriever = get_evidence_retriever()  # legacy BM25 retriever (kept: used for 'nli'/'baseline' and as fallback)
        # Improved engine (hybrid learned retrieval + learned verifier + conformal gate): used for 'auto'/'improved' unless
        # disabled; 'nli' and 'baseline' always use the legacy components. Loaded lazily on first use.
        if use_improved is None:
            use_improved = verifier_model == "improved" or (
                verifier_model == "auto" and os.getenv("USE_IMPROVED_ENGINE", "1") != "0"
            )
        self.use_improved = bool(use_improved)
        self._engine = None
        self._engine_failed = False
        # Optional resampling self-consistency (costs 2*consistency_samples extra Gemini calls per question).
        self.use_consistency = bool(use_consistency)
        self.consistency_samples = int(consistency_samples)

    def _get_engine(self):
        """Returns the improved engine, or None (-> legacy path) if disabled or unavailable."""
        if not self.use_improved or self._engine_failed:
            return None
        if self._engine is None:
            try:
                from src.improved_engine import get_improved_engine
                self._engine = get_improved_engine()
            except Exception as e:  # missing data, incompatible artifacts with autotrain disabled, ...
                logger.warning(f"Improved engine unavailable ({e}); falling back to the legacy verifier.")
                self._engine_failed = True
                return None
        return self._engine

    def run(self, question: str) -> Dict[str, Any]:
        """Executes full hallucination detection and mitigation pipeline.

        Args:
            question: User scientific question or inquiry.

        Returns:
            Dict containing initial & final answers, claim-level verification cards,
            evidence passages with source IDs, risk assessments, revision log, and runtime metrics.
        """
        start_time = time.time()
        logger.info(f"Initiating pipeline for query: '{question[:80]}...'")

        # 1. Input validation
        if not question or not question.strip():
            return {
                "question": "",
                "initial_answer": "",
                "final_answer": "",
                "status": "INPUT_ERROR",
                "error": "Question cannot be empty or whitespace.",
                "total_latency_s": 0.0,
                "initial_claims": [],
                "final_claims": [],
                "claim_verifications": [],
                "risk_assessment": {
                    "composite_risk_score": 0.0,
                    "qualitative_risk_level": "LOW",
                    "action_recommendation": "ACCEPT",
                },
                "was_revised": False,
            }

        clean_question = question.strip()

        # 2. Initial answer generation
        gen_res = generate_answer(clean_question, client_manager=self.client_manager)
        initial_answer = gen_res.get("answer", "")
        if not initial_answer:
            return {
                "question": clean_question,
                "initial_answer": "",
                "final_answer": "",
                "status": "ERROR",
                "error": gen_res.get("error") or "Failed to generate initial answer.",
                "total_latency_s": round(time.time() - start_time, 3),
                "initial_claims": [],
                "final_claims": [],
                "claim_verifications": [],
                "was_revised": False,
            }

        # 3. Decompose initial answer into atomic claims
        initial_claims = extract_claims(initial_answer, client_manager=self.client_manager)
        logger.info(f"Extracted {len(initial_claims)} atomic claims from initial answer.")

        # 4 & 6. Retrieve evidence & independently verify each claim
        claim_verifications, all_retrieved_evidence = self._verify_claims_batch(initial_claims)

        # 4b. Optional: resampling self-consistency of each claim (semantic-entropy style)
        if self.use_consistency:
            consistency = claim_consistency(initial_claims, clean_question, self.client_manager, self.consistency_samples)
            for cv in claim_verifications:
                info = consistency.get(cv.get("claim_id"))
                if info:
                    cv["self_consistency"] = info["consistency"]
                    cv["self_consistency_entropy_bits"] = info["entropy_bits"]

        # 4c. Claim-level metacognition: the model's own per-claim confidence, asked WITHOUT evidence (empty in mock mode)
        # Set env SELF_ASSESS=0 to skip this extra Gemini call (the signal does not change the score unless SELF_CONFIDENCE_WEIGHT > 0)
        self_conf = {} if os.getenv("SELF_ASSESS", "1") == "0" else self_assess_claims(clean_question, initial_claims, self.client_manager)
        for cv in claim_verifications:
            info = self_conf.get(cv.get("claim_id"))
            if info:
                cv["self_confidence"] = info["self_confidence"]

        # 5. Metacognitive self-evaluation
        meta_review = self_evaluate(
            question=clean_question,
            answer=initial_answer,
            evidence=all_retrieved_evidence,
            client_manager=self.client_manager,
        )

        # 7. Risk scoring and policy evaluation
        initial_risk = calculate_risk_score(
            claim_verifications=claim_verifications,
            metacognitive_review=meta_review,
        )

        # Like-for-like baseline: the initial score above includes the review's +/- adjustment but the post-revision score
        # (below) is computed without it, so compare final risk with THIS value, not with initial_risk, when judging a revision.
        initial_risk_no_review = calculate_risk_score(claim_verifications=claim_verifications, metacognitive_review=None)

        final_answer = initial_answer
        final_claims = initial_claims
        final_verifications = claim_verifications
        final_risk = initial_risk
        was_revised = False
        revision_log = []

        # 8. Conditional revision: revise only if justified by risk policy
        if (
            self.max_revisions > 0
            and initial_risk.get("action_recommendation") == "REVISE_REQUIRED"
        ):
            logger.info("Risk assessment triggered revision requirement. Initiating evidence-guided revision...")
            rev_res = revise_answer(
                question=clean_question,
                answer=initial_answer,
                verification_report={"claim_verifications": claim_verifications},
                client_manager=self.client_manager,
            )
            revised_text = rev_res.get("revised_answer", "")
            if revised_text and revised_text != initial_answer:
                was_revised = True
                final_answer = revised_text
                revision_log.extend(rev_res.get("changes_made", ["Answer revised according to verified evidence."]))

                # 9. Re-extract claims from revised answer
                final_claims = extract_claims(final_answer, client_manager=self.client_manager)

                # 10. Re-verify revised claims
                final_verifications, final_evidence = self._verify_claims_batch(final_claims)

                # Re-evaluate risk for revised answer
                final_risk = calculate_risk_score(
                    claim_verifications=final_verifications,
                    metacognitive_review=None,  # Primary verifier evidence takes precedence
                )
                logger.info(
                    f"Post-revision risk score: {final_risk.get('composite_risk_score')} "
                    f"({final_risk.get('qualitative_risk_level')})"
                )

        total_latency = round(time.time() - start_time, 3)

        return {
            "question": clean_question,
            "initial_answer": initial_answer,
            "final_answer": final_answer,
            "was_revised": was_revised,
            "revision_history": {
                "num_revisions": 1 if was_revised else 0,
                "max_revisions": self.max_revisions,
                "changes_made": revision_log,
                "initial_risk_score": initial_risk.get("composite_risk_score"),
                "final_risk_score": final_risk.get("composite_risk_score"),
                "initial_risk_score_without_review": initial_risk_no_review.get("composite_risk_score"),
                "risk_change_like_for_like": (
                    round(final_risk.get("composite_risk_score", 0.0) - initial_risk_no_review.get("composite_risk_score", 0.0), 3)
                    if was_revised else 0.0
                ),
            },
            "initial_claims": initial_claims,
            "final_claims": final_claims,
            "claim_verifications": final_verifications,
            "initial_risk_assessment": initial_risk,
            "final_risk_assessment": final_risk,
            "metacognitive_review": meta_review,
            "provenance": {
                "retrieval_corpus": "SciFact Official Release (5,183 peer-reviewed biomedical abstracts)",
                "corpus_boundary_warning": (
                    "Evidence is retrieved strictly from the SciFact abstract corpus. "
                    "Claims outside biomedical literature may receive 'INSUFFICIENT_EVIDENCE'."
                ),
                "verifier_model_used": (
                    final_verifications[0].get("model_version", self.verifier_model)
                    if final_verifications else self.verifier_model
                ),
            },
            "metrics": {
                "total_latency_s": total_latency,
                "gen_latency_s": gen_res.get("latency_s", 0.0),
                "tokens_generated": gen_res.get("token_count"),
                "status": "SUCCESS" if gen_res.get("status") in ["SUCCESS", "MOCK"] else "PARTIAL_SUCCESS",
            },
            "status": "SUCCESS",
        }

    def _verify_claims_batch(
        self,
        claims: List[Dict[str, Any]],
    ) -> (List[Dict[str, Any]], List[Dict[str, Any]]):
        """Retrieves evidence and verifies a list of claims independently."""
        verifications = []
        all_retrieved = []
        engine = self._get_engine()

        for c in claims:
            c_text = c.get("claim_text", "")
            c_id = c.get("claim_id", 1)

            if engine is not None:
                res = engine.verify(c_text, top_k=self.retrieval_top_k)
                all_retrieved.extend(res.get("retrieved_documents", []))
                verifications.append({
                    "claim_id": c_id,
                    "claim_text": c_text,
                    "predicted_label": res.get("predicted_label"),
                    "confidence": res.get("confidence"),
                    "class_probabilities": res.get("class_probabilities"),
                    "retrieval_status": res.get("retrieval_status"),
                    "retrieved_documents": res.get("retrieved_documents", []),
                    "evidence_used": res.get("evidence_used", []),
                    "model_version": res.get("model_version"),
                    "warnings": res.get("warnings", []),
                    "conformal": res.get("conformal"),
                    "out_of_scope": bool(res.get("out_of_scope", False)),
                })
                continue

            # Step 4: Evidence retrieval via BM25
            retrieval_res = self.retriever.retrieve(c_text, top_k=self.retrieval_top_k)
            retrieved_docs = retrieval_res.get("retrieved_documents", [])
            evidence_passages = retrieval_res.get("evidence_passages", [])
            retrieval_status = retrieval_res.get("status", "INSUFFICIENT_EVIDENCE")

            all_retrieved.extend(retrieved_docs)

            # Step 6: Independent verification
            verify_res = verify_claim(
                claim=c_text,
                evidence=evidence_passages,
                model_name=self.verifier_model,
            )

            verifications.append({
                "claim_id": c_id,
                "claim_text": c_text,
                "predicted_label": verify_res.get("predicted_label"),
                "confidence": verify_res.get("confidence"),
                "class_probabilities": verify_res.get("class_probabilities"),
                "retrieval_status": retrieval_status,
                "retrieved_documents": retrieved_docs,
                "evidence_used": verify_res.get("evidence_used", []),
                "model_version": verify_res.get("model_version"),
                "warnings": verify_res.get("warnings", []),
            })

        return verifications, all_retrieved
