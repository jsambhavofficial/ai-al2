"""Scientific claim dataset downloader module.

Downloads the official SciFact dataset release archive from Allen Institute for AI (AI2),
verifies its cryptographic checksum and size, unpacks the scientific corpus and claim splits,
and generates a machine-readable manifest documenting file integrity and provenance.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    CORPUS_DIR,
    DATA_DIR,
    EXPECTED_CORE_FILES,
    EXPECTED_COUNTS,
    MANIFESTS_DIR,
    OFFICIAL_TARBALL_ETAG,
    OFFICIAL_TARBALL_NAME,
    OFFICIAL_TARBALL_SIZE_BYTES,
    RAW_DATA_DIR,
    SCIFACT_GITHUB_URL,
    SCIFACT_HUGGINGFACE_URL,
    SCIFACT_OFFICIAL_TARBALL_URL,
    SPLITS_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("DatasetDownloader")


def compute_file_hashes(file_path: Path) -> Tuple[str, str, int]:
    """Computes SHA-256 and MD5 hashes alongside file size in bytes.

    Args:
        file_path: Absolute path to the file.

    Returns:
        Tuple of (sha256_hex, md5_hex, file_size_bytes)
    """
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0

    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
            md5.update(chunk)
            size += len(chunk)

    return sha256.hexdigest(), md5.hexdigest(), size


def count_jsonl_records(file_path: Path) -> int:
    """Counts non-empty lines in a JSONL file."""
    if not file_path.exists():
        return 0
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


class DatasetDownloader:
    """Manages robust streaming download and unpacking of the official SciFact release."""

    def __init__(
        self,
        tarball_url: str = SCIFACT_OFFICIAL_TARBALL_URL,
        raw_dir: Path = RAW_DATA_DIR,
        splits_dir: Path = SPLITS_DIR,
        corpus_dir: Path = CORPUS_DIR,
        manifest_dir: Path = MANIFESTS_DIR,
    ):
        self.tarball_url = tarball_url
        self.raw_dir = Path(raw_dir)
        self.splits_dir = Path(splits_dir)
        self.corpus_dir = Path(corpus_dir)
        self.manifest_dir = Path(manifest_dir)

        # Ensure target directories exist
        for d in [self.raw_dir, self.splits_dir, self.corpus_dir, self.manifest_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.archive_path = self.raw_dir / OFFICIAL_TARBALL_NAME

    def check_existing_archive(self) -> bool:
        """Checks if a valid, uncorrupted official archive already exists."""
        if not self.archive_path.exists():
            return False

        _, md5, size = compute_file_hashes(self.archive_path)
        if size == OFFICIAL_TARBALL_SIZE_BYTES and md5 == OFFICIAL_TARBALL_ETAG:
            logger.info(
                f"Valid archive already exists at {self.archive_path} (size={size}, md5={md5}). "
                "Preserving existing download."
            )
            return True

        logger.warning(
            f"Existing archive at {self.archive_path} has size={size} (expected {OFFICIAL_TARBALL_SIZE_BYTES}) "
            f"or md5={md5} (expected {OFFICIAL_TARBALL_ETAG}). Re-download required."
        )
        return False

    def download_archive(
        self,
        max_retries: int = 5,
        backoff_factor: float = 1.5,
        timeout: int = 30,
    ) -> Path:
        """Downloads the official SciFact dataset archive with streaming, retry, and atomic write.

        Args:
            max_retries: Maximum number of retry attempts for transient errors.
            backoff_factor: Multiplier for exponential backoff delay.
            timeout: Network request timeout in seconds.

        Returns:
            Path to the downloaded and verified archive.
        """
        if self.check_existing_archive():
            return self.archive_path

        temp_path = self.raw_dir / f"{OFFICIAL_TARBALL_NAME}.tmp"
        logger.info(f"Initiating streaming download from: {self.tarball_url}")

        attempt = 0
        success = False

        while attempt < max_retries and not success:
            attempt += 1
            headers = {"User-Agent": "Scientific-Hallucination-Lab-Downloader/1.0"}
            mode = "wb"
            start_byte = 0

            # Check if partial download can be resumed
            if temp_path.exists():
                existing_size = temp_path.stat().st_size
                if 0 < existing_size < OFFICIAL_TARBALL_SIZE_BYTES:
                    headers["Range"] = f"bytes={existing_size}-"
                    mode = "ab"
                    start_byte = existing_size
                    logger.info(f"Attempting download resumption from byte {start_byte}...")

            try:
                with requests.get(
                    self.tarball_url,
                    headers=headers,
                    stream=True,
                    timeout=timeout,
                ) as response:
                    # If server returned 416 (Range Not Satisfiable) or doesn't support Range, start over
                    if response.status_code == 416 or (
                        start_byte > 0 and response.status_code != 206
                    ):
                        logger.warning("Range request not accepted; restarting download from beginning.")
                        mode = "wb"
                        start_byte = 0
                        temp_path.unlink(missing_ok=True)
                        response = requests.get(
                            self.tarball_url,
                            headers={"User-Agent": "Scientific-Hallucination-Lab-Downloader/1.0"},
                            stream=True,
                            timeout=timeout,
                        )

                    response.raise_for_status()

                    total_expected = response.headers.get("Content-Length")
                    if total_expected:
                        total_expected = int(total_expected) + start_byte

                    downloaded = start_byte
                    with open(temp_path, mode) as f:
                        for chunk in response.iter_content(chunk_size=64 * 1024):
                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)

                # Verify integrity of downloaded file
                _, actual_md5, actual_size = compute_file_hashes(temp_path)
                if (
                    OFFICIAL_TARBALL_SIZE_BYTES
                    and actual_size != OFFICIAL_TARBALL_SIZE_BYTES
                ):
                    raise ValueError(
                        f"Downloaded size mismatch: got {actual_size} bytes, "
                        f"expected {OFFICIAL_TARBALL_SIZE_BYTES} bytes."
                    )

                if OFFICIAL_TARBALL_ETAG and actual_md5 != OFFICIAL_TARBALL_ETAG:
                    raise ValueError(
                        f"Downloaded MD5 mismatch: got {actual_md5}, "
                        f"expected {OFFICIAL_TARBALL_ETAG}."
                    )

                # Atomically rename temporary file to target path
                if self.archive_path.exists():
                    self.archive_path.unlink()
                temp_path.replace(self.archive_path)
                success = True
                logger.info(
                    f"Successfully downloaded and verified archive at: {self.archive_path}"
                )

            except Exception as e:
                logger.error(
                    f"Download attempt {attempt}/{max_retries} failed: {e}"
                )
                if attempt >= max_retries:
                    temp_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Failed to download SciFact dataset after {max_retries} attempts from "
                        f"{self.tarball_url}. Underlying error: {e}"
                    ) from e
                sleep_time = backoff_factor * (2 ** (attempt - 1))
                logger.info(f"Retrying in {sleep_time:.1f} seconds...")
                time.sleep(sleep_time)

        return self.archive_path

    def unpack_and_distribute(self) -> Dict[str, Path]:
        """Safely unpacks the official archive, preserving raw data and populating splits/corpus.

        Returns:
            Dictionary mapping semantic names to extracted file paths.
        """
        if not self.archive_path.exists():
            raise FileNotFoundError(
                f"Archive {self.archive_path} not found. Run download_archive() first."
            )

        extracted_paths: Dict[str, Path] = {}
        logger.info(f"Extracting official SciFact archive: {self.archive_path}")

        # Extract everything into data/raw/data/ for pristine provenance preservation
        raw_extract_root = self.raw_dir / "extracted"
        raw_extract_root.mkdir(parents=True, exist_ok=True)

        with tarfile.open(self.archive_path, "r:gz") as tar:
            # Prevent zip-slip directory traversal
            for member in tar.getmembers():
                dest_path = (raw_extract_root / member.name).resolve()
                if not str(dest_path).startswith(str(raw_extract_root.resolve())):
                    raise SecurityError(
                        f"Potential directory traversal in archive member: {member.name}"
                    )
            tar.extractall(path=raw_extract_root)

        # Map core files into designated data directories
        # 1. Corpus -> data/corpus/corpus.jsonl
        source_corpus = raw_extract_root / "data" / "corpus.jsonl"
        target_corpus = self.corpus_dir / "corpus.jsonl"
        shutil.copy2(source_corpus, target_corpus)
        extracted_paths["corpus"] = target_corpus

        # 2. Splits -> data/splits/claims_train.jsonl, claims_dev.jsonl, claims_test.jsonl
        for split_key in ["claims_train", "claims_dev", "claims_test"]:
            source_split = raw_extract_root / "data" / f"{split_key}.jsonl"
            target_split = self.splits_dir / f"{split_key}.jsonl"
            shutil.copy2(source_split, target_split)
            extracted_paths[split_key] = target_split

        # 3. Cross validation folds -> data/splits/cross_validation/fold_X/...
        cv_source_dir = raw_extract_root / "data" / "cross_validation"
        if cv_source_dir.exists():
            cv_target_dir = self.splits_dir / "cross_validation"
            cv_target_dir.mkdir(parents=True, exist_ok=True)
            for fold_dir in cv_source_dir.iterdir():
                if fold_dir.is_dir() and not fold_dir.name.startswith("."):
                    target_fold = cv_target_dir / fold_dir.name
                    target_fold.mkdir(parents=True, exist_ok=True)
                    for fold_file in fold_dir.iterdir():
                        if fold_file.is_file() and fold_file.suffix == ".jsonl":
                            dest_fold_file = target_fold / fold_file.name
                            shutil.copy2(fold_file, dest_fold_file)
                            extracted_paths[f"cv_{fold_dir.name}_{fold_file.stem}"] = dest_fold_file

        logger.info(f"Unpacked and distributed {len(extracted_paths)} files successfully.")
        return extracted_paths

    def generate_manifest(self, extracted_paths: Dict[str, Path]) -> Path:
        """Generates a comprehensive dataset manifest recording provenance, sizes, counts, and checksums.

        Args:
            extracted_paths: Dictionary of extracted file paths.

        Returns:
            Path to the saved manifest.json.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        base_data_dir = self.raw_dir.parent
        try:
            archive_rel = str(self.archive_path.relative_to(base_data_dir))
        except ValueError:
            archive_rel = self.archive_path.name

        manifest: Dict[str, Any] = {
            "dataset_name": "SciFact",
            "paper_title": "Fact or Fiction: Verifying Scientific Claims",
            "paper_citation": "Wadden et al., EMNLP 2020",
            "official_urls": {
                "tarball": self.tarball_url,
                "github": SCIFACT_GITHUB_URL,
                "huggingface": SCIFACT_HUGGINGFACE_URL,
            },
            "generated_at_utc": now_utc,
            "archive": {
                "filename": OFFICIAL_TARBALL_NAME,
                "relative_path": archive_rel,
                "size_bytes": self.archive_path.stat().st_size,
                "expected_size_bytes": OFFICIAL_TARBALL_SIZE_BYTES,
                "md5": compute_file_hashes(self.archive_path)[1],
                "expected_md5": OFFICIAL_TARBALL_ETAG,
                "sha256": compute_file_hashes(self.archive_path)[0],
                "verified": (
                    self.archive_path.stat().st_size == OFFICIAL_TARBALL_SIZE_BYTES
                    and compute_file_hashes(self.archive_path)[1] == OFFICIAL_TARBALL_ETAG
                ),
            },
            "files": {},
            "status": "READY",
        }

        all_verified = manifest["archive"]["verified"]

        for key, file_path in extracted_paths.items():
            sha256, md5, size = compute_file_hashes(file_path)
            record_count = count_jsonl_records(file_path)

            expected_count = EXPECTED_COUNTS.get(key)
            count_matches = True if expected_count is None else (record_count == expected_count)
            if not count_matches:
                all_verified = False

            try:
                rel_path = str(file_path.relative_to(base_data_dir))
            except ValueError:
                rel_path = file_path.name

            manifest["files"][key] = {
                "relative_path": rel_path,
                "size_bytes": size,
                "record_count": record_count,
                "expected_record_count": expected_count,
                "sha256": sha256,
                "md5": md5,
                "verified": count_matches and size > 0,
            }

        manifest["all_verified"] = all_verified
        manifest_path = self.manifest_dir / "manifest.json"

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Saved dataset manifest to {manifest_path}")
        return manifest_path

    def run(self) -> Path:
        """Executes full download, extraction, and manifest creation pipeline."""
        self.download_archive()
        extracted_paths = self.unpack_and_distribute()
        manifest_path = self.generate_manifest(extracted_paths)
        return manifest_path


def main():
    downloader = DatasetDownloader()
    manifest_path = downloader.run()
    print(f"\nSciFact dataset download complete. Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
