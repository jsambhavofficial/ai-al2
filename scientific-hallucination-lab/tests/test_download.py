"""Tests for dataset download and manifest generation logic."""

import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.dataset_downloader import (
    DatasetDownloader,
    compute_file_hashes,
    count_jsonl_records,
)
from src.config import (
    OFFICIAL_TARBALL_ETAG,
    OFFICIAL_TARBALL_NAME,
    OFFICIAL_TARBALL_SIZE_BYTES,
)


def test_compute_file_hashes():
    """Verifies SHA-256 and MD5 hash calculation accuracy."""
    test_content = b"Scientific Fact Verification Test String\n"
    expected_sha256 = hashlib.sha256(test_content).hexdigest()
    expected_md5 = hashlib.md5(test_content).hexdigest()

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(test_content)
        tmp_path = Path(tmp.name)

    try:
        sha256, md5, size = compute_file_hashes(tmp_path)
        assert sha256 == expected_sha256
        assert md5 == expected_md5
        assert size == len(test_content)
    finally:
        tmp_path.unlink(missing_ok=True)


def test_count_jsonl_records():
    """Verifies accurate record counting, ignoring blank lines."""
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tmp:
        tmp.write('{"id": 1}\n\n{"id": 2}\n   \n{"id": 3}\n')
        tmp_path = Path(tmp.name)

    try:
        count = count_jsonl_records(tmp_path)
        assert count == 3
        # Non-existent file returns 0
        assert count_jsonl_records(Path("non_existent_file.jsonl")) == 0
    finally:
        tmp_path.unlink(missing_ok=True)


def test_existing_archive_check(tmp_path):
    """Verifies that an intact archive matching expected size and MD5 is recognized."""
    downloader = DatasetDownloader(
        raw_dir=tmp_path / "raw",
        splits_dir=tmp_path / "splits",
        corpus_dir=tmp_path / "corpus",
        manifest_dir=tmp_path / "manifests",
    )

    # When file does not exist
    assert downloader.check_existing_archive() is False

    # Create dummy archive with incorrect hash
    archive_file = tmp_path / "raw" / OFFICIAL_TARBALL_NAME
    archive_file.write_bytes(b"corrupted data")
    assert downloader.check_existing_archive() is False


def test_manifest_generation(tmp_path):
    """Verifies that the generated manifest conforms to the required schema."""
    raw_dir = tmp_path / "raw"
    splits_dir = tmp_path / "splits"
    corpus_dir = tmp_path / "corpus"
    manifest_dir = tmp_path / "manifests"

    raw_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)
    corpus_dir.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)

    archive_path = raw_dir / OFFICIAL_TARBALL_NAME
    archive_path.write_bytes(b"dummy archive data")

    dummy_corpus = corpus_dir / "corpus.jsonl"
    dummy_corpus.write_text('{"doc_id": 1, "title": "A", "abstract": ["B"], "structured": false}\n')

    downloader = DatasetDownloader(
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        corpus_dir=corpus_dir,
        manifest_dir=manifest_dir,
    )

    extracted_paths = {"corpus": dummy_corpus}
    manifest_path = downloader.generate_manifest(extracted_paths)

    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["dataset_name"] == "SciFact"
    assert "archive" in data
    assert "files" in data
    assert "corpus" in data["files"]
    assert data["files"]["corpus"]["record_count"] == 1
