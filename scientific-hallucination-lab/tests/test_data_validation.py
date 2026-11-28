"""Tests for SciFact dataset audit, schema enforcement, referential integrity, and edge cases.

Covers all 12 test requirements:
1. Valid JSONL records
2. Malformed JSONL records
3. Empty files
4. Missing required files
5. Duplicate IDs
6. Invalid labels
7. Missing corpus references
8. Duplicate records
9. Unlabeled official test examples
10. Split overlap
11. Correct exit codes
12. Repeatable execution without changing the source files
"""

import json
import subprocess
import sys
from pathlib import Path
import pytest
from pydantic import ValidationError

from src.data_validation import (
    CorpusRecordModel,
    DataValidator,
    EvidenceInstanceModel,
    LabeledClaimRecordModel,
    UnlabeledClaimRecordModel,
    discover_scifact_folders,
)


@pytest.fixture
def mock_dataset_dir(tmp_path):
    """Creates a temporary valid SciFact dataset structure."""
    data_dir = tmp_path / "valid_data"
    data_dir.mkdir()

    corpus_file = data_dir / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps({
            "doc_id": 100,
            "title": "Biomaterial inductive properties",
            "abstract": ["0D nanomaterials induce osteogenesis.", "Quantum dots enhance mineralization."],
            "structured": False,
        }) + "\n",
        encoding="utf-8",
    )

    train_file = data_dir / "claims_train.jsonl"
    train_file.write_text(
        json.dumps({
            "id": 1,
            "claim": "0D biomaterials induce bone growth.",
            "evidence": {
                "100": [{"sentences": [0], "label": "SUPPORT"}]
            },
            "cited_doc_ids": [100],
        }) + "\n",
        encoding="utf-8",
    )

    dev_file = data_dir / "claims_dev.jsonl"
    dev_file.write_text(
        json.dumps({
            "id": 2,
            "claim": "Quantum dots inhibit cell growth.",
            "evidence": {
                "100": [{"sentences": [1], "label": "CONTRADICT"}]
            },
            "cited_doc_ids": [100],
        }) + "\n",
        encoding="utf-8",
    )

    test_file = data_dir / "claims_test.jsonl"
    test_file.write_text(
        json.dumps({
            "id": 3,
            "claim": "Unlabeled claim for leaderboard test.",
            "cited_doc_ids": [100],
        }) + "\n",
        encoding="utf-8",
    )

    return {
        "dir": data_dir,
        "corpus": corpus_file,
        "train": train_file,
        "dev": dev_file,
        "test": test_file,
    }


# ==============================================================================
# 1. Valid JSONL Records
# ==============================================================================

def test_valid_jsonl_records(mock_dataset_dir, tmp_path):
    """Verifies that correctly structured records pass validation."""
    validator = DataValidator(
        corpus_file=mock_dataset_dir["corpus"],
        train_file=mock_dataset_dir["train"],
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    res = validator.validate_all()
    assert res["parsing_details"]["corpus"]["invalid_records_count"] == 0
    assert res["parsing_details"]["train"]["invalid_records_count"] == 0
    assert res["parsing_details"]["dev"]["invalid_records_count"] == 0
    assert res["parsing_details"]["test"]["invalid_records_count"] == 0


# ==============================================================================
# 2. Malformed JSONL Records
# ==============================================================================

def test_malformed_jsonl_records(mock_dataset_dir, tmp_path):
    """Verifies that broken/malformed JSON lines are detected with exact line errors."""
    bad_train = tmp_path / "bad_train.jsonl"
    bad_train.write_text(
        '{"id": 1, "claim": "valid line", "evidence": {}, "cited_doc_ids": []}\n'
        '{"id": 2, BROKEN_JSON\n'
        '{"id": 3, "claim": "another valid", "evidence": {}, "cited_doc_ids": []}\n',
        encoding="utf-8",
    )

    validator = DataValidator(
        corpus_file=mock_dataset_dir["corpus"],
        train_file=bad_train,
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    parse_res = validator.parse_file_records(bad_train)
    assert parse_res["valid_records_count"] == 2
    assert parse_res["invalid_records_count"] == 1
    assert any("Line 2" in err for err in parse_res["malformed_errors"])


# ==============================================================================
# 3. Empty Files
# ==============================================================================

def test_empty_files_detection(mock_dataset_dir, tmp_path):
    """Verifies that 0-byte empty files are flagged as critical errors."""
    empty_corpus = tmp_path / "empty_corpus.jsonl"
    empty_corpus.write_text("", encoding="utf-8")

    validator = DataValidator(
        corpus_file=empty_corpus,
        train_file=mock_dataset_dir["train"],
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    res = validator.validate_all()
    assert res["audit_metadata"]["overall_status"] == "FAIL"
    assert any("empty (0 bytes)" in err for err in res["critical_errors"])


# ==============================================================================
# 4. Missing Required Files
# ==============================================================================

def test_missing_required_files(mock_dataset_dir, tmp_path):
    """Verifies that missing required files are flagged as critical errors."""
    missing_file = tmp_path / "nonexistent_train.jsonl"

    validator = DataValidator(
        corpus_file=mock_dataset_dir["corpus"],
        train_file=missing_file,
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    res = validator.validate_all()
    assert res["audit_metadata"]["overall_status"] == "FAIL"
    assert any("missing: claims_train.jsonl" in err for err in res["critical_errors"])


# ==============================================================================
# 5. Duplicate IDs
# ==============================================================================

def test_duplicate_ids_detection(mock_dataset_dir, tmp_path):
    """Verifies that duplicate claim IDs within a split are detected."""
    dup_file = tmp_path / "dup_train.jsonl"
    dup_file.write_text(
        json.dumps({"id": 10, "claim": "Claim A", "evidence": {}, "cited_doc_ids": []}) + "\n" +
        json.dumps({"id": 10, "claim": "Claim B with same ID", "evidence": {}, "cited_doc_ids": []}) + "\n",
        encoding="utf-8",
    )

    validator = DataValidator(
        corpus_file=mock_dataset_dir["corpus"],
        train_file=dup_file,
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    parse_res = validator.parse_file_records(dup_file)
    assert 10 in parse_res["duplicate_ids"]


# ==============================================================================
# 6. Invalid Labels
# ==============================================================================

def test_invalid_labels_detection(mock_dataset_dir, tmp_path):
    """Verifies that labels outside official vocabulary (SUPPORT/CONTRADICT) are flagged."""
    invalid_label_file = tmp_path / "invalid_labels.jsonl"
    invalid_label_file.write_text(
        json.dumps({
            "id": 1,
            "claim": "Claim with illegal label",
            "evidence": {
                "100": [{"sentences": [0], "label": "MAYBE_TRUE"}]
            },
            "cited_doc_ids": [100],
        }) + "\n",
        encoding="utf-8",
    )

    validator = DataValidator(
        corpus_file=mock_dataset_dir["corpus"],
        train_file=invalid_label_file,
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    records = validator.parse_file_records(invalid_label_file)["records"]
    validator.corpus_data = {100: {"abstract": ["Sentence 0", "Sentence 1"]}}
    integ = validator.check_referential_integrity("train", records)

    assert integ["integrity_passed"] is False
    assert "MAYBE_TRUE" in integ["unrecognized_labels"]


# ==============================================================================
# 7. Missing Corpus References
# ==============================================================================

def test_missing_corpus_reference_detection(mock_dataset_dir, tmp_path):
    """Verifies that evidence referencing non-existent doc_ids is flagged."""
    bad_ref_file = tmp_path / "bad_ref.jsonl"
    bad_ref_file.write_text(
        json.dumps({
            "id": 1,
            "claim": "Claim citing missing document",
            "evidence": {
                "999999": [{"sentences": [0], "label": "SUPPORT"}]
            },
            "cited_doc_ids": [999999],
        }) + "\n",
        encoding="utf-8",
    )

    validator = DataValidator(
        corpus_file=mock_dataset_dir["corpus"],
        train_file=bad_ref_file,
        dev_file=mock_dataset_dir["dev"],
        test_file=mock_dataset_dir["test"],
        output_dir=tmp_path / "reports",
    )
    validator.corpus_data = {100: {"abstract": ["Sentence 0"]}}
    records = validator.parse_file_records(bad_ref_file)["records"]
    integ = validator.check_referential_integrity("train", records)

    assert integ["integrity_passed"] is False
    assert 999999 in integ["missing_evidence_docs"]


# ==============================================================================
# 8. Duplicate Records
# ==============================================================================

def test_duplicate_records_detection(mock_dataset_dir, tmp_path):
    """Verifies exact duplicate claim texts are counted."""
    dup_text_file = tmp_path / "dup_texts.jsonl"
    dup_text_file.write_text(
        json.dumps({"id": 1, "claim": "Identical claim text", "evidence": {}, "cited_doc_ids": []}) + "\n" +
        json.dumps({"id": 2, "claim": "Identical claim text", "evidence": {}, "cited_doc_ids": []}) + "\n",
        encoding="utf-8",
    )

    validator = DataValidator()
    parse_res = validator.parse_file_records(dup_text_file)
    assert len(parse_res["duplicate_texts"]) == 1
    assert "identical claim text" in parse_res["duplicate_texts"]


# ==============================================================================
# 9. Unlabeled Official Test Examples
# ==============================================================================

def test_unlabeled_official_test_examples_accepted(mock_dataset_dir, tmp_path):
    """Verifies test set without evidence annotations is accepted as valid official format."""
    test_recs = [
        {"id": 1001, "claim": "Test claim 1", "cited_doc_ids": [100]},
        {"id": 1002, "claim": "Test claim 2"},
    ]
    test_file = tmp_path / "claims_test.jsonl"
    test_file.write_text("\n".join(json.dumps(r) for r in test_recs) + "\n", encoding="utf-8")

    validator = DataValidator()
    parse_res = validator.parse_file_records(test_file, is_test=True)
    assert parse_res["valid_records_count"] == 2
    assert parse_res["invalid_records_count"] == 0


# ==============================================================================
# 10. Split Overlap
# ==============================================================================

def test_split_id_overlap_detection(mock_dataset_dir, tmp_path):
    """Verifies that ID overlap between train and dev splits is flagged."""
    train_file = tmp_path / "train.jsonl"
    dev_file = tmp_path / "dev.jsonl"

    train_file.write_text(json.dumps({"id": 42, "claim": "Train claim", "evidence": {}, "cited_doc_ids": []}) + "\n")
    dev_file.write_text(json.dumps({"id": 42, "claim": "Dev claim same ID", "evidence": {}, "cited_doc_ids": []}) + "\n")

    validator = DataValidator()
    validator.splits_data = {
        "train": [{"id": 42, "claim": "Train claim"}],
        "dev": [{"id": 42, "claim": "Dev claim same ID"}],
        "test": [],
    }
    leakage = validator.check_cross_split_leakage()
    assert leakage["leakage_passed"] is False
    assert 42 in leakage["id_overlaps"]["train_vs_dev"]


# ==============================================================================
# 11. Correct Exit Codes
# ==============================================================================

def test_script_exit_codes_on_failure(tmp_path):
    """Verifies audit script returns non-zero exit code on critical failure."""
    cmd = [
        sys.executable,
        "-m",
        "src.data_validation",
        "--data-dir",
        str(tmp_path / "nonexistent_dir"),
        "--output-dir",
        str(tmp_path / "reports"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode != 0



# ==============================================================================
# 12. Repeatable Execution Without Modifying Source Files
# ==============================================================================

def test_repeatable_execution_preserves_files():
    """Verifies that running audit multiple times produces consistent results without altering data."""
    validator = DataValidator()

    # Capture initial stat of files
    initial_corpus_mtime = validator.corpus_file.stat().st_mtime
    initial_train_mtime = validator.train_file.stat().st_mtime

    res1 = validator.validate_all()
    res2 = validator.validate_all()

    assert res1["overall_status"] == res2["overall_status"]
    assert res1["audit_metadata"]["overall_status"] == res2["audit_metadata"]["overall_status"]
    assert res1["record_counts"] == res2["record_counts"]


    # Files must not be touched or modified
    assert validator.corpus_file.stat().st_mtime == initial_corpus_mtime
    assert validator.train_file.stat().st_mtime == initial_train_mtime
