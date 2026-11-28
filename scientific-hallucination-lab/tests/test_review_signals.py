"""Tests for the claim-level self-assessment, the review-vs-score rules and the like-for-like risk comparison."""

import json

import pytest

from src import pipeline as pipeline_mod
from src.metacognitive_review import self_assess_claims
from src.risk_scoring import assess_claim_risk, calculate_risk_score

CLAIMS = [{"claim_id": 1, "claim_text": "a"}, {"claim_id": 2, "claim_text": "b"}, {"claim_id": 3, "claim_text": "c"}]


class _Client:
    is_mock_mode = False
    model_name = "fake"

    def __init__(self, ids, texts=None):
        self.ids = ids
        self.texts = texts

    def generate_content(self, prompt, system_instruction=None, response_mime_type=None, **kw):
        if self.texts is not None:
            return {"status": "SUCCESS", "text": self.texts, "latency_s": 0.0, "token_count": 1, "error": None}
        body = {"claims": [{"claim_id": i, "self_confidence": 90 + k, "reason": "r"} for k, i in enumerate(self.ids)]}
        return {"status": "SUCCESS", "text": json.dumps(body), "latency_s": 0.0, "token_count": 1, "error": None}


@pytest.mark.parametrize("ids", [[1, 2, 3], ["1", "2", "3"], ["C1", "C2", "C3"], ["claim 1", "claim 2", "claim 3"]])
def test_self_assess_matches_ids_in_any_format(ids):
    out = self_assess_claims("q", CLAIMS, _Client(ids))
    assert sorted(out) == [1, 2, 3]  # keyed by OUR ids, whatever format the model used
    assert [out[i]["self_confidence"] for i in (1, 2, 3)] == [90.0, 91.0, 92.0]


def test_self_assess_positional_fallback_and_no_signal_cases():
    out = self_assess_claims("q", CLAIMS, _Client(["x", "y", "z"]))  # no usable ids, same count -> by position
    assert [out[i]["self_confidence"] for i in (1, 2, 3)] == [90.0, 91.0, 92.0]
    assert self_assess_claims("q", CLAIMS, _Client(["x", "y"])) == {}  # no ids and different count -> no signal, never a guess
    assert self_assess_claims("q", CLAIMS, _Client([], texts="not json")) == {}
    assert self_assess_claims("q", [], _Client([1])) == {}


def _cvs():
    doc = [{"doc_id": 1}]
    return [
        {"claim_id": 1, "claim_text": "x", "predicted_label": "SUPPORTS", "confidence": 0.9, "retrieval_status": "SUCCESS", "retrieved_documents": doc},
        {"claim_id": 2, "claim_text": "y", "predicted_label": "NOT_ENOUGH_INFO", "confidence": 0.8, "retrieval_status": "SUCCESS", "retrieved_documents": doc},
    ]


def test_heuristic_review_never_moves_the_score_but_llm_review_does():
    base = calculate_risk_score(_cvs(), None)["composite_risk_score"]
    heur = {"is_llm_generated": False, "epistemic_confidence": "LOW", "unsupported_claims": ["y"], "contradictions_found": []}
    low = {"is_llm_generated": True, "epistemic_confidence": "LOW", "unsupported_claims": [], "contradictions_found": []}
    high = {"is_llm_generated": True, "epistemic_confidence": "HIGH", "unsupported_claims": [], "contradictions_found": []}
    assert calculate_risk_score(_cvs(), heur)["composite_risk_score"] == base
    assert calculate_risk_score(_cvs(), low)["composite_risk_score"] == pytest.approx(base + 0.08)
    assert calculate_risk_score(_cvs(), high)["composite_risk_score"] == pytest.approx(base - 0.05)


def test_self_confidence_is_recorded_but_changes_nothing_by_default():
    cv = dict(_cvs()[1], self_confidence=95.0)
    a = assess_claim_risk(cv)
    assert a["category"] == "UNSUPPORTED" and a["confident_but_unsupported"] is True
    assert a["risk_weight"] == 0.6  # SELF_CONFIDENCE_WEIGHT defaults to 0: flagged, not scored


class _Fake:
    is_mock_mode = False
    model_name = "fake"

    def generate_content(self, prompt, system_instruction=None, response_mime_type=None, **kw):
        if "Extract atomic scientific claims" in prompt:
            t = json.dumps({"claims": [{"claim_id": 1, "claim_text": "x", "source_sentence": "x", "sentence_idx": 0}]})
        elif "metacognitive review" in prompt:
            t = json.dumps({"internal_consistency": "ok", "unsupported_claims": [], "contradictions_found": [], "epistemic_confidence": "LOW", "critique": "c", "suggested_modifications": []})
        elif "Claims you previously asserted" in prompt:
            t = json.dumps({"claims": [{"claim_id": "1", "self_confidence": 90, "reason": "r"}]})
        elif "revised, fully verified" in prompt:
            t = "a reworded answer whose claims are all unchanged"
        else:
            t = "an answer that changes nothing"
        return {"status": "SUCCESS", "text": t, "latency_s": 0.0, "token_count": 1, "error": None}


def test_revision_that_changes_nothing_shows_zero_like_for_like_risk_change(monkeypatch):
    monkeypatch.setattr(pipeline_mod, "get_evidence_retriever", lambda: None)
    p = pipeline_mod.ScientificHallucinationPipeline(client_manager=_Fake(), use_improved=False)
    doc = [{"doc_id": 1, "selected_passage": "p"}]
    verif = [{"claim_id": 1, "claim_text": "x", "predicted_label": "NOT_ENOUGH_INFO", "confidence": 0.8, "retrieval_status": "SUCCESS",
              "retrieved_documents": doc, "evidence_used": ["p"], "model_version": "t", "warnings": []}]
    monkeypatch.setattr(p, "_verify_claims_batch", lambda claims: ([dict(v) for v in verif], doc))
    r = p.run("q")
    h = r["revision_history"]
    assert r["was_revised"] is True
    assert r["initial_risk_assessment"]["evaluated_claims"][0]["self_confidence"] == 90.0  # model's "1" matched to claim id 1
    # the old-style comparison would claim an improvement caused only by dropping the review's +0.08:
    assert h["initial_risk_score"] - h["final_risk_score"] == pytest.approx(0.08)
    assert h["risk_change_like_for_like"] == 0.0 and h["initial_risk_score_without_review"] == h["final_risk_score"]
