"""Tests for claim-level metacognition: self_assess_claims, risk_scoring flags/weight, experiments/evaluate_self_confidence.py.
No network, no real Gemini."""

import json

import numpy as np

from experiments.evaluate_self_confidence import analyze, batch_key, ece
from src import risk_scoring as rs
from src.metacognitive_review import parse_self_assessment, self_assess_claims

CLAIMS = [{"claim_id": 1, "claim_text": "A"}, {"claim_id": 2, "claim_text": "B"}]
GOOD = json.dumps({"claims": [{"claim_id": 1, "self_confidence": 95, "reason": "x"}, {"claim_id": 2, "self_confidence": 20, "reason": "y"}]})


class _Client:
    def __init__(self, text=GOOD, status="SUCCESS", mock=False):
        self.text, self.status, self.is_mock_mode = text, status, mock

    def generate_content(self, **kw):
        return {"status": self.status, "text": self.text, "latency_s": 0}


def _cv(i, label, conf, selfc):
    return {"claim_id": i, "claim_text": "t", "predicted_label": label, "confidence": conf, "retrieval_status": "SUCCESS",
            "retrieved_documents": [1], "self_confidence": selfc}


def test_parse_good_fenced_and_bad():
    assert parse_self_assessment(GOOD)[1]["self_confidence"] == 95.0
    assert parse_self_assessment("```json\n" + GOOD + "\n```")[2]["self_confidence"] == 20.0
    assert parse_self_assessment("not json") is None
    assert parse_self_assessment(json.dumps({"claims": []})) is None


def test_confidence_is_clamped():
    r = parse_self_assessment(json.dumps({"claims": [{"claim_id": 1, "self_confidence": 250}]}))
    assert r[1]["self_confidence"] == 100.0


def test_self_assess_returns_nothing_in_mock_mode_or_on_failure():
    assert self_assess_claims("q", CLAIMS, _Client(mock=True)) == {}
    assert self_assess_claims("q", CLAIMS, _Client(status="ERROR")) == {}
    assert self_assess_claims("q", CLAIMS, _Client(text="garbage")) == {}
    assert self_assess_claims("q", [], _Client()) == {}
    assert set(self_assess_claims("q", CLAIMS, _Client())) == {1, 2}


def test_flags_and_default_weight_does_not_change_score():
    vs = [_cv(1, "NOT_ENOUGH_INFO", 0.3, 95), _cv(2, "SUPPORTS", 0.9, 20), _cv(3, "SUPPORTS", 0.9, 90)]
    old = rs.SELF_CONFIDENCE_WEIGHT
    try:
        rs.SELF_CONFIDENCE_WEIGHT = 0.0
        r0 = rs.calculate_risk_score(vs)
        flags = {a["claim_id"]: (a["confident_but_unsupported"], a["unsure_but_supported"]) for a in r0["evaluated_claims"]}
        assert flags == {1: (True, False), 2: (False, True), 3: (False, False)}
        assert r0["confident_but_unsupported_claims"] == 1
        no_signal = [{k: v for k, v in c.items() if k != "self_confidence"} for c in vs]
        assert r0["composite_risk_score"] == rs.calculate_risk_score(no_signal)["composite_risk_score"]
        rs.SELF_CONFIDENCE_WEIGHT = 0.15
        assert rs.calculate_risk_score(vs)["composite_risk_score"] > r0["composite_risk_score"]
    finally:
        rs.SELF_CONFIDENCE_WEIGHT = old


def test_heuristic_review_does_not_move_score_but_llm_review_does():
    vs = [_cv(1, "SUPPORTS", 0.9, None)]
    base = rs.calculate_risk_score(vs)["composite_risk_score"]
    assert rs.calculate_risk_score(vs, {"is_llm_generated": False, "epistemic_confidence": "LOW"})["composite_risk_score"] == base
    assert rs.calculate_risk_score(vs, {"is_llm_generated": True, "epistemic_confidence": "LOW"})["composite_risk_score"] > base


def _rows(informative, n=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        false = i % 2 == 0
        selfc = (30 if false else 85) + rng.normal(0, 8) if informative else rng.uniform(0, 100)
        rows.append({"gold": "FALSE" if false else "TRUE", "self_confidence": float(np.clip(selfc, 0, 100)),
                     "p_supports": float(np.clip(rng.normal(0.4 if false else 0.6, 0.25), 0, 1))})
    return rows


def test_analyze_detects_informative_signal_and_not_noise():
    good, noise = analyze(_rows(True), n_boot=200), analyze(_rows(False), n_boot=200)
    assert good["auroc_self_confidence"]["auroc"] > 0.9
    assert good["gain_of_both_over_verifier"]["ci95"][0] > 0 and "0.15" in good["recommendation"]
    assert noise["auroc_self_confidence"]["ci95"][0] < 0.65
    assert noise["gain_of_both_over_verifier"]["ci95"][0] <= 0 and "0.0" in noise["recommendation"]


def test_analyze_refuses_tiny_samples():
    out = analyze(_rows(True, n=10))
    assert "note" in out and "auroc_verifier" not in out


def test_ece_and_batch_key():
    assert ece(np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 1, 0, 0])) == 0.0
    assert ece(np.array([0.9, 0.9]), np.array([0, 0])) == 0.9
    a, b = [{"id": 1}, {"id": 2}], [{"id": 1}, {"id": 3}]
    assert batch_key(a) == batch_key(list(a)) and batch_key(a) != batch_key(b)
