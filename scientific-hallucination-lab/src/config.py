"""Central configuration module for Scientific Hallucination Lab.

Defines repository paths, official data release metadata, verification checksums,
expected record counts, label schemas, and runtime settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

# Base project paths
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CORPUS_DIR = DATA_DIR / "corpus"
MANIFESTS_DIR = DATA_DIR / "manifests"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))
BASELINE_MODEL_DIR = MODELS_DIR / "baseline"
VERIFIER_MODEL_DIR = MODELS_DIR / "verifier"

REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT_DIR / "reports"))
AUDIT_REPORTS_DIR = REPORTS_DIR / "data_audit"
EVALUATION_REPORTS_DIR = REPORTS_DIR / "evaluation"

EXPERIMENTS_DIR = Path(os.getenv("EXPERIMENTS_DIR", ROOT_DIR / "experiments"))
EXPERIMENTS_CONFIGS_DIR = EXPERIMENTS_DIR / "configs"
EXPERIMENTS_RESULTS_DIR = EXPERIMENTS_DIR / "results"

TESTS_DIR = ROOT_DIR / "tests"

# Official SciFact release metadata
# Reference: Wadden et al., EMNLP 2020 ("Fact or Fiction: Verifying Scientific Claims")
# Official URL hosted on AllenAI AWS S3 bucket:
SCIFACT_OFFICIAL_TARBALL_URL = (
    "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
)
SCIFACT_GITHUB_URL = "https://github.com/allenai/scifact"
SCIFACT_HUGGINGFACE_URL = "https://huggingface.co/datasets/allenai/scifact"

# Release verification standards
OFFICIAL_TARBALL_ETAG = "cb7da4d8609e30f2c7483b61aa447f7e"
OFFICIAL_TARBALL_SIZE_BYTES = 3115079
OFFICIAL_TARBALL_NAME = "data.tar.gz"

# Expected files in the official release
EXPECTED_CORE_FILES = {
    "corpus": "data/corpus.jsonl",
    "claims_train": "data/claims_train.jsonl",
    "claims_dev": "data/claims_dev.jsonl",
    "claims_test": "data/claims_test.jsonl",
}

# Cross-validation folds provided in official release
EXPECTED_CV_FOLDS = [f"fold_{i}" for i in range(1, 6)]

# Expected statistics derived from official publication & release
EXPECTED_COUNTS = {
    "corpus": 5183,
    "claims_train": 809,
    "claims_dev": 300,
    "claims_test": 300,
    "total_claims": 1409,
    # Label breakdowns for training split (claim-level)
    "train_support_claims": 332,
    "train_contradict_claims": 173,
    "train_noinfo_claims": 304,
    # Label breakdowns for dev split (claim-level)
    "dev_support_claims": 124,
    "dev_contradict_claims": 64,
    "dev_noinfo_claims": 112,
    # Folds counts (887/222 for folds 1-4, 888/221 for fold 5)
    "cv_train_fold_1_to_4": 887,
    "cv_dev_fold_1_to_4": 222,
    "cv_train_fold_5": 888,
    "cv_dev_fold_5": 221,
}

# Label standardization schema
# SciFact annotations use: 'SUPPORT', 'CONTRADICT', with empty evidence representing 'NOT ENOUGH INFO'
LABEL_SUPPORT = "SUPPORTS"
LABEL_REFUTE = "REFUTES"
LABEL_NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"

CANONICAL_LABELS = [LABEL_SUPPORT, LABEL_REFUTE, LABEL_NOT_ENOUGH_INFO]

# Mapping from raw SciFact labels to canonical 3-way labels
RAW_TO_CANONICAL_LABEL_MAP = {
    "SUPPORT": LABEL_SUPPORT,
    "CONTRADICT": LABEL_REFUTE,
    "NOT_ENOUGH_INFO": LABEL_NOT_ENOUGH_INFO,
    "NOINFO": LABEL_NOT_ENOUGH_INFO,
}

# Inverse mapping for backward compatibility if needed
CANONICAL_TO_RAW_LABEL_MAP = {
    LABEL_SUPPORT: "SUPPORT",
    LABEL_REFUTE: "CONTRADICT",
    LABEL_NOT_ENOUGH_INFO: "NOT_ENOUGH_INFO",
}

# Runtime settings
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Gemini API configuration placeholders (Phase 3)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_GEMINI_MODEL = GEMINI_MODEL



