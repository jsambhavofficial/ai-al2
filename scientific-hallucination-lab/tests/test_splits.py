"""Tests for split isolation, leak prevention, and cross-validation integrity."""

import pytest

from src.data_splitting import SciFactSplitManager


@pytest.fixture
def split_manager():
    return SciFactSplitManager()


def test_split_sizes(split_manager):
    """Verifies that loaded official splits match official benchmarks."""
    train = split_manager.load_split_records("train")
    dev = split_manager.load_split_records("dev")
    test = split_manager.load_split_records("test")

    assert len(train) == 809
    assert len(dev) == 300
    assert len(test) == 300


def test_strict_id_isolation(split_manager):
    """Verifies that no claim ID appears in more than one split."""
    train = split_manager.load_split_records("train")
    dev = split_manager.load_split_records("dev")
    test = split_manager.load_split_records("test")

    train_ids = {r["id"] for r in train}
    dev_ids = {r["id"] for r in dev}
    test_ids = {r["id"] for r in test}

    assert len(train_ids & dev_ids) == 0, "Leakage: Shared IDs between Train and Dev!"
    assert len(train_ids & test_ids) == 0, "Leakage: Shared IDs between Train and Test!"
    assert len(dev_ids & test_ids) == 0, "Leakage: Shared IDs between Dev and Test!"


def test_cv_folds_completeness_and_isolation(split_manager):
    """Verifies all 5 cross validation folds are present, non-empty, and isolated."""
    for fold_idx in range(1, 6):
        train_recs, dev_recs = split_manager.load_cv_fold(fold_idx)
        assert len(train_recs) in [887, 888]
        assert len(dev_recs) in [221, 222]
        # Total per fold must equal train (809) + dev (300) = 1109
        assert len(train_recs) + len(dev_recs) == 1109

        # Ensure no ID leakage within each fold
        train_ids = {r["id"] for r in train_recs}
        dev_ids = {r["id"] for r in dev_recs}
        assert len(train_ids & dev_ids) == 0, f"Leakage detected in fold {fold_idx}!"


def test_leakage_exception_raised_on_artificial_overlap(split_manager):
    """Tests that verify_split_isolation raises an exception if IDs overlap."""
    train = [{"id": 1, "claim": "Claim A"}, {"id": 2, "claim": "Claim B"}]
    leaked_dev = [{"id": 2, "claim": "Claim B"}, {"id": 3, "claim": "Claim C"}]

    with pytest.raises(ValueError, match="Data leakage detected"):
        split_manager.verify_split_isolation(train, leaked_dev, "leaked_dev")
