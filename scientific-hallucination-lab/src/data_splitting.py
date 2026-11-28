"""Data splitting and partition isolation module.

Maintains strict separation between training, development, and test splits.
Provides loaders for official SciFact splits and 5-fold cross-validation partitions,
and validates isolation to prevent data leakage during model training.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from src.config import EXPECTED_CV_FOLDS, RANDOM_SEED, SPLITS_DIR

logger = logging.getLogger("DataSplitting")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class SciFactSplitManager:
    """Manages official splits and cross-validation folds with leak prevention."""

    def __init__(self, splits_dir: Path = SPLITS_DIR, seed: int = RANDOM_SEED):
        self.splits_dir = Path(splits_dir)
        self.cv_dir = self.splits_dir / "cross_validation"
        self.seed = seed

    def load_split_records(self, split_name: str) -> List[Dict[str, Any]]:
        """Loads records for 'train', 'dev', or 'test' from official files."""
        file_path = self.splits_dir / f"claims_{split_name}.jsonl"
        if not file_path.exists():
            raise FileNotFoundError(f"Split file does not exist: {file_path}")

        records = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def load_cv_fold(self, fold_index: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Loads train and dev records for an official cross-validation fold (1 to 5).

        Args:
            fold_index: Integer between 1 and 5.

        Returns:
            Tuple of (train_records, dev_records).
        """
        if fold_index < 1 or fold_index > 5:
            raise ValueError(f"Fold index must be between 1 and 5, got {fold_index}")

        fold_dir = self.cv_dir / f"fold_{fold_index}"
        train_file = fold_dir / f"claims_train_{fold_index}.jsonl"
        dev_file = fold_dir / f"claims_dev_{fold_index}.jsonl"

        if not train_file.exists() or not dev_file.exists():
            raise FileNotFoundError(
                f"CV fold {fold_index} files not found in {fold_dir}."
            )

        train_records = []
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    train_records.append(json.loads(line))

        dev_records = []
        with open(dev_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dev_records.append(json.loads(line))

        return train_records, dev_records

    def iter_all_cv_folds(self) -> Iterator[Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """Yields (fold_index, train_records, dev_records) for all 5 official folds."""
        for fold_idx in range(1, 6):
            train_recs, dev_recs = self.load_cv_fold(fold_idx)
            yield fold_idx, train_recs, dev_recs

    def verify_split_isolation(
        self,
        train_recs: List[Dict[str, Any]],
        eval_recs: List[Dict[str, Any]],
        eval_name: str = "eval",
    ) -> Dict[str, Any]:
        """Validates that no claim IDs leak between train and evaluation partitions."""
        train_ids = {r["id"] for r in train_recs}
        eval_ids = {r["id"] for r in eval_recs}

        id_overlap = train_ids & eval_ids
        if id_overlap:
            raise ValueError(
                f"Data leakage detected! {len(id_overlap)} IDs shared between train and {eval_name}: {id_overlap}"
            )

        train_texts = {r["claim"].strip().lower() for r in train_recs}
        eval_texts = {r["claim"].strip().lower() for r in eval_recs}
        text_overlap = train_texts & eval_texts

        logger.info(
            f"Isolation verified for train vs {eval_name}: 0 shared IDs. "
            f"Shared normalized claim texts: {len(text_overlap)}."
        )

        return {
            "id_overlap_count": 0,
            "text_overlap_count": len(text_overlap),
            "text_overlap_samples": list(text_overlap)[:5],
            "isolated": True,
        }


def main():
    manager = SciFactSplitManager()
    train = manager.load_split_records("train")
    dev = manager.load_split_records("dev")
    test = manager.load_split_records("test")

    print(f"Loaded official splits: train={len(train)}, dev={len(dev)}, test={len(test)}")
    iso_dev = manager.verify_split_isolation(train, dev, "dev")
    iso_test = manager.verify_split_isolation(train, test, "test")
    print(f"Train-Dev Isolation: {iso_dev['isolated']}")
    print(f"Train-Test Isolation: {iso_test['isolated']}")


if __name__ == "__main__":
    main()
