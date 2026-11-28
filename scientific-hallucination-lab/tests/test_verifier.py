"""Tests for verifier models, inference contracts, input validation, and fallback mechanisms."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.config import (
    BASELINE_MODEL_DIR,
    CANONICAL_LABELS,
    LABEL_NOT_ENOUGH_INFO,
    LABEL_REFUTE,
    LABEL_SUPPORT,
    RAW_TO_CANONICAL_LABEL_MAP,
    VERIFIER_MODEL_DIR,
)
from src.evidence_verifier import (
    get_baseline_pipeline,
    verify_claim,
)
from src.preprocessing import normalize_scientific_text
from src.train_baseline import load_baseline_pipeline, predict_with_baseline
from src.train_verifier import NLI_INDEX_TO_CANONICAL


def test_label_mapping_consistency():
    """Verifies that all raw SciFact labels map to valid canonical classes."""
    assert RAW_TO_CANONICAL_LABEL_MAP["SUPPORT"] == LABEL_SUPPORT
    assert RAW_TO_CANONICAL_LABEL_MAP["CONTRADICT"] == LABEL_REFUTE
    assert RAW_TO_CANONICAL_LABEL_MAP["NOT_ENOUGH_INFO"] == LABEL_NOT_ENOUGH_INFO

    for mapped in RAW_TO_CANONICAL_LABEL_MAP.values():
        assert mapped in CANONICAL_LABELS


def test_nli_index_to_canonical_mapping():
    """Verifies mapping from Cross-Encoder NLI classes to SciFact canonical labels."""
    assert NLI_INDEX_TO_CANONICAL[0] == LABEL_REFUTE  # contradiction
    assert NLI_INDEX_TO_CANONICAL[1] == LABEL_SUPPORT  # entailment
    assert NLI_INDEX_TO_CANONICAL[2] == LABEL_NOT_ENOUGH_INFO  # neutral


def test_scientific_text_normalization():
    """Verifies whitespace normalization preserves critical scientific terms and symbols."""
    raw = "  0-dimensional  biomaterials  lack   inductive \n properties.  "
    cleaned = normalize_scientific_text(raw)
    assert cleaned == "0-dimensional biomaterials lack inductive properties."
    assert "0-dimensional" in cleaned
    assert "lack" in cleaned


def test_baseline_model_save_load_roundtrip():
    """Verifies that the trained baseline pipeline can be loaded from disk and produces valid predictions."""
    pipeline = load_baseline_pipeline(BASELINE_MODEL_DIR)
    assert pipeline is not None

    sample_claim = "Aspirin reduces platelet aggregation."
    sample_evidence = ["Aspirin irreversibly inhibits cyclooxygenase in platelets."]

    result = predict_with_baseline(pipeline, sample_claim, sample_evidence)
    assert result["status"] == "SUCCESS"
    assert result["predicted_label"] in CANONICAL_LABELS
    assert 0.0 <= result["confidence"] <= 1.0
    for lbl in CANONICAL_LABELS:
        assert lbl in result["class_probabilities"]


def test_verify_claim_contract_empty_claim():
    """Verifies input error handling for empty or None claim strings."""
    res_empty = verify_claim(claim="", evidence=["Valid evidence text."])
    assert res_empty["status"] == "INPUT_ERROR"
    assert res_empty["predicted_label"] == LABEL_NOT_ENOUGH_INFO
    assert len(res_empty["warnings"]) > 0

    res_none = verify_claim(claim=None, evidence=["Valid evidence text."])
    assert res_none["status"] == "INPUT_ERROR"
    assert res_none["predicted_label"] == LABEL_NOT_ENOUGH_INFO


def test_verify_claim_contract_empty_evidence():
    """Verifies handling for empty or whitespace-only evidence lists."""
    res_empty = verify_claim(
        claim="Aspirin reduces platelet aggregation.",
        evidence=[],
    )
    assert res_empty["status"] == "INSUFFICIENT_EVIDENCE"
    assert res_empty["predicted_label"] == LABEL_NOT_ENOUGH_INFO
    assert res_empty["confidence"] == 1.0

    res_ws = verify_claim(
        claim="Aspirin reduces platelet aggregation.",
        evidence=["   ", "\n\t"],
    )
    assert res_ws["status"] == "INSUFFICIENT_EVIDENCE"
    assert res_ws["predicted_label"] == LABEL_NOT_ENOUGH_INFO


def test_verify_claim_required_keys():
    """Verifies that verify_claim returns all mandatory contract fields."""
    result = verify_claim(
        claim="Melanoma treatment with PD-1 inhibitors exhibits high response rates.",
        evidence=["Clinical trial results indicated significant tumor regression."],
        model_name="baseline",
    )
    required_keys = [
        "predicted_label",
        "confidence",
        "class_probabilities",
        "evidence_used",
        "model_version",
        "status",
        "warnings",
    ]
    for key in required_keys:
        assert key in result

    assert result["predicted_label"] in CANONICAL_LABELS
    assert 0.0 <= result["confidence"] <= 1.0


def test_inference_on_unseen_examples():
    """Verifies baseline inference behavior on novel scientific claim-evidence pairs."""
    # Test supported pair
    sup_res = verify_claim(
        claim="Beta blockers decrease heart rate.",
        evidence=["Administration of beta blockers demonstrated marked reduction in resting heart rate."],
        model_name="baseline",
    )
    assert sup_res["status"] == "SUCCESS"
    assert sup_res["predicted_label"] in CANONICAL_LABELS

    # Test insufficient evidence pair
    no_info_res = verify_claim(
        claim="Beta blockers decrease heart rate.",
        evidence=[],
        model_name="baseline",
    )
    assert no_info_res["status"] == "INSUFFICIENT_EVIDENCE"
    assert no_info_res["predicted_label"] == LABEL_NOT_ENOUGH_INFO


def test_graceful_fallback_when_nli_fails():
    """Verifies that verify_claim falls back gracefully to baseline if NLI verifier raises an exception."""
    with patch("src.evidence_verifier.get_nli_verifier", side_effect=RuntimeError("Simulated CUDA OOM or network error")):
        result = verify_claim(
            claim="Statins reduce cardiovascular events.",
            evidence=["Randomized trials show statins lower LDL cholesterol and myocardial infarction rates."],
            model_name="auto",
        )
        assert result["status"] == "SUCCESS"
        assert result["predicted_label"] in CANONICAL_LABELS
        # Must record fallback warning
        assert any("fell back to baseline" in w for w in result["warnings"])


def test_training_split_isolation_verification():
    """Verifies that baseline training config documents strict training partition usage."""
    config_file = BASELINE_MODEL_DIR / "config.json"
    assert config_file.exists(), "Baseline config.json missing!"

    with open(config_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    assert "train_processed.jsonl" in cfg["train_file"]
    assert "dev_processed.jsonl" in cfg["dev_file"]
    assert "claims_test.jsonl" not in cfg["train_file"]
