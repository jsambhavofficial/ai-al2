"""Tests for experiments/answer_level_benchmark.py (no network, no sleeping, no real Gemini)."""

import json

import numpy as np
import pytest

from experiments.answer_level_benchmark import (
    CachedLLM, QuotaExhausted, _review_risk, analyze, arm_summary, detection_signals, paired_mitigation, parse_answer,
    parse_questions, parse_review, planned_keys, select_questions,
)


def _ok(verdict="TRUE", conf=80):
    return {"status": "SUCCESS", "error": None, "text": json.dumps({"verdict": verdict, "confidence": conf, "explanation": "x"})}


class _Client:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def generate_content(self, **kw):
        self.calls += 1
        return self.replies[min(self.calls - 1, len(self.replies) - 1)]


def _llm(client, tmp_path, cap=100):
    slept = []
    return CachedLLM(client, tmp_path / "cache.jsonl", rpm=0, daily_cap=cap, sleep=slept.append), slept


def test_parse_answer_variants():
    assert parse_answer('{"verdict": "true", "confidence": 140, "explanation": "e"}')["confidence"] == 100.0
    assert parse_answer('```json\n{"verdict": "FALSE", "confidence": 30}\n```')["verdict"] == "FALSE"
    assert parse_answer("not json") is None and parse_answer('{"verdict": "MAYBE"}') is None


def test_cache_makes_reruns_free_and_resumable(tmp_path):
    c = _Client([_ok()])
    llm, _ = _llm(c, tmp_path)
    llm.call("A:1", "p"); llm.call("A:1", "p")
    assert c.calls == 1
    c2 = _Client([_ok()])
    llm2, _ = _llm(c2, tmp_path)  # new process, same cache file
    assert llm2.call("A:1", "p")["verdict"] == "TRUE" and c2.calls == 0


def test_daily_cap_stops_cleanly_and_keeps_progress(tmp_path):
    llm, _ = _llm(_Client([_ok()]), tmp_path, cap=2)
    llm.call("A:1", "p"); llm.call("A:2", "p")
    with pytest.raises(QuotaExhausted):
        llm.call("A:3", "p")
    assert set(llm.cache) == {"A:1", "A:2"}


def test_quota_error_waits_once_then_stops(tmp_path):
    err = {"status": "ERROR", "error": "429 RESOURCE_EXHAUSTED: quota", "text": ""}
    llm, slept = _llm(_Client([err]), tmp_path)
    with pytest.raises(QuotaExhausted):
        llm.call("A:1", "p")
    assert 65 in slept  # waited out a possible per-minute limit before giving up


def test_unparsable_reply_is_retried(tmp_path):
    c = _Client([{"status": "SUCCESS", "error": None, "text": "oops"}, _ok("FALSE", 55)])
    llm, _ = _llm(c, tmp_path)
    assert llm.call("A:1", "p")["verdict"] == "FALSE" and c.calls == 2


def _row(gold, a, d1=None, eng=None, conf=80, samples=None):
    r = {"id": 0, "claim": "c", "gold": gold, "A": {"verdict": a, "confidence": conf}}
    if d1:
        r["D1"] = {"verdict": d1, "confidence": 70}
    if eng:
        r["engine"] = {"label": eng, "probs": {"SUPPORTS": 0.8 if eng == "SUPPORTS" else 0.1, "REFUTES": 0.8 if eng == "REFUTES" else 0.1, "NOT_ENOUGH_INFO": 0.1}}
    if samples:
        r["samples"] = [{"verdict": s, "confidence": 50} for s in samples]
    return r


def test_arm_summary_and_mitigation_counts():
    rows = [_row("TRUE", "FALSE", "TRUE"), _row("TRUE", "TRUE", "FALSE"), _row("FALSE", "FALSE", "FALSE"), _row("FALSE", "TRUE", "UNSURE"), _row("TRUE", "UNSURE", "TRUE")]
    a = arm_summary(rows, "A")
    assert (a["n"], a["answered"], a["abstained"], a["correct"], a["hallucinated"]) == (5, 4, 1, 2, 2)
    m = paired_mitigation(rows, "A", "D1")
    assert m["fixed"] == 1 and m["broken"] == 1 and m["net_fixed"] == 0  # wrong->right once; right->wrong once (UNSURE is not 'broken')


def test_detection_finds_informative_signal_and_rejects_uninformative():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        wrong = i % 3 == 0
        rows.append(_row("TRUE", "FALSE" if wrong else "TRUE", conf=int(rng.integers(20, 45)) if wrong else int(rng.integers(70, 95)), eng="SUPPORTS"))
    det = detection_signals(rows)
    assert det["stated_confidence_(low=risky)"]["auroc"] > 0.95
    assert detection_signals([_row("TRUE", "TRUE")] * 3) == {"stated_confidence_(low=risky)": None, "evidence_disagreement": None}


def test_analyze_runs_on_partial_data_without_samples_or_engine():
    out = analyze([_row("TRUE", "TRUE")] * 12 + [_row("TRUE", "FALSE")] * 4)
    assert out["arms"]["A"]["n"] == 16 and out["arms"]["D1"]["n"] == 0 and out["arms"]["D2"]["n"] == 0


def test_question_selection_is_deterministic_and_stratified():
    a, b = select_questions(40, seed=0), select_questions(40, seed=0)
    assert a == b and 38 <= len(a) <= 42
    assert {q["gold"] for q in a} == {"TRUE", "FALSE"} and len({q["id"] for q in a}) == len(a)
    assert select_questions(10_000)  # asking for more than exist is capped, not an error


# ------------------------------------------------------------------ metacognitive / CoVe / RARR arms
def test_parse_review_and_questions():
    r = parse_review('{"final_verdict": "false", "epistemic_confidence": "low", "confidence": 40, "issues": ["a", "b"]}')
    assert r["verdict"] == "FALSE" and r["epistemic_confidence"] == "LOW" and r["n_issues"] == 2
    assert "epistemic_confidence" not in parse_review('{"final_verdict": "TRUE", "epistemic_confidence": "maybe", "confidence": 90}')
    assert parse_review('{"verdict": "TRUE", "confidence": 90}') is None  # wrong key for a review
    assert parse_questions('{"questions": ["Q1?", "Q2?"]}') == {"questions": ["Q1?", "Q2?"]}
    assert parse_questions('{"questions": []}') is None and parse_questions("nope") is None


def test_custom_parser_is_cached_and_peekable(tmp_path):
    q = {"status": "SUCCESS", "error": None, "text": json.dumps({"questions": ["a?", "b?", "c?"]})}
    c = _Client([q])
    llm, _ = _llm(c, tmp_path)
    assert llm.call("COVE_Q:1", "p", parser=parse_questions)["questions"][0] == "a?"
    assert llm.peek("COVE_Q:1") is not None and llm.peek("COVE_Q:2") is None and c.calls == 1


def test_call_planning_counts():
    qs = [{"id": 1, "claim": "a", "gold": "TRUE"}, {"id": 2, "claim": "b", "gold": "FALSE"}]
    assert len(planned_keys(qs, ["A", "D1"], 0, 3)) == 4
    assert len(planned_keys(qs, ["A", "D1", "M0", "M1", "RARR", "COVE"], 0, 3)) == 2 * 7  # A,D1,M0,M1,RARR + 2 for CoVe
    assert len(planned_keys(qs, ["A"], 1, 3)) == 2 + 3  # resampling only for the first question
    assert len(set(planned_keys(qs, ["A", "D1", "M0", "M1", "RARR", "COVE"], 2, 3))) == 2 * 7 + 6  # no duplicate keys


def test_review_risk_orders_low_confidence_above_high():
    assert _review_risk({"epistemic_confidence": "LOW", "confidence": 40}) > _review_risk({"epistemic_confidence": "HIGH", "confidence": 40})
    assert _review_risk({"epistemic_confidence": "HIGH", "confidence": 30}) > _review_risk({"epistemic_confidence": "HIGH", "confidence": 90})
    assert _review_risk(None) is None


def test_analysis_includes_every_arm_and_metacognitive_signals():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(40):
        wrong = i % 3 == 0
        r = _row("TRUE", "FALSE" if wrong else "TRUE", d1="TRUE", eng="SUPPORTS", conf=int(rng.integers(30, 55)) if wrong else int(rng.integers(65, 95)))
        r["M0"] = {"verdict": "TRUE" if wrong else "TRUE", "confidence": 50.0 if wrong else 85.0, "epistemic_confidence": "LOW" if wrong else "HIGH"}
        r["M1"] = {"verdict": "TRUE", "confidence": 60.0 if wrong else 90.0, "epistemic_confidence": "LOW" if wrong else "HIGH"}
        r["RARR"] = {"verdict": "TRUE", "confidence": 70.0}
        r["COVE"] = {"verdict": "FALSE" if wrong else "TRUE", "confidence": 60.0}
        rows.append(r)
    out = analyze(rows)
    assert all(out["arms"][a]["n"] == 40 for a in ("A", "D1", "M0", "M1", "RARR", "COVE", "D2"))
    assert set(out["mitigation_vs_A"]) == {"M0", "M1", "D1", "RARR", "COVE", "D2"}
    assert out["mitigation_vs_A"]["M1"]["fixed"] == 14 and out["mitigation_vs_A"]["M1"]["broken"] == 0
    det = out["detection_of_A_errors"]
    assert det["metacog_review_with_evidence_risk"]["auroc"] > 0.95 and det["rarr_changed_verdict"]["auroc"] > 0.95
    assert "combined_with_metacognition_(cross-validated)" in det
    assert "self_consistency_(subset)" not in det  # no resampled answers in these rows
