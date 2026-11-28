"""Baseline model training and evaluation module (Phase 2).

Implements a lightweight scientific claim verifier using TF-IDF n-gram feature extraction
and Logistic Regression. Fits strictly on training split pairs, tunes hyperparameters
on development split pairs, and saves all model artifacts, configurations, and metrics.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from src.config import (
    BASELINE_MODEL_DIR,
    CANONICAL_LABELS,
    LABEL_NOT_ENOUGH_INFO,
    LABEL_REFUTE,
    LABEL_SUPPORT,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)

logger = logging.getLogger("TrainBaseline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def format_claim_evidence_input(claim: str, evidence: str) -> str:
    """Formats claim and evidence texts into a single structured input sequence."""
    norm_claim = claim.strip() if claim else ""
    norm_evidence = evidence.strip() if evidence else ""
    return f"claim: {norm_claim} evidence: {norm_evidence}"


def load_pairs_from_processed(split_file: Path) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """Loads input strings and target labels from a processed JSONL file."""
    if not split_file.exists():
        raise FileNotFoundError(f"Processed split file not found: {split_file}")

    inputs: List[str] = []
    labels: List[str] = []
    metadata: List[Dict[str, Any]] = []

    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            claim_id = rec["id"]
            claim_text = rec["claim"]
            ev_pairs = rec.get("evidence_pairs", [])

            if not ev_pairs and rec.get("label") == LABEL_NOT_ENOUGH_INFO:
                formatted = format_claim_evidence_input(claim_text, "")
                inputs.append(formatted)
                labels.append(LABEL_NOT_ENOUGH_INFO)
                metadata.append({"claim_id": claim_id, "doc_id": None, "claim": claim_text})
            else:
                for pair in ev_pairs:
                    ev_text = pair.get("evidence_text", "")
                    lbl = pair.get("label", LABEL_NOT_ENOUGH_INFO)
                    formatted = format_claim_evidence_input(claim_text, ev_text)
                    inputs.append(formatted)
                    labels.append(lbl)
                    metadata.append({
                        "claim_id": claim_id,
                        "doc_id": pair.get("doc_id"),
                        "claim": claim_text,
                        "evidence_sentences": pair.get("evidence_sentences", []),
                    })

    return inputs, labels, metadata


class BaselineTrainer:
    """Trains, tunes, evaluates, and persists the TF-IDF + Logistic Regression baseline."""

    def __init__(
        self,
        train_file: Path = PROCESSED_DATA_DIR / "train_processed.jsonl",
        dev_file: Path = PROCESSED_DATA_DIR / "dev_processed.jsonl",
        output_dir: Path = BASELINE_MODEL_DIR,
        random_seed: int = RANDOM_SEED,
    ):
        self.train_file = Path(train_file)
        self.dev_file = Path(dev_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_seed = random_seed

        self.pipeline: Optional[Pipeline] = None
        self.best_params: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}

    def tune_and_train(self) -> Dict[str, Any]:
        """Performs hyperparameter search on dev split and fits best pipeline strictly on train."""
        logger.info("Loading training and development pairs...")
        X_train, y_train, train_meta = load_pairs_from_processed(self.train_file)
        X_dev, y_dev, dev_meta = load_pairs_from_processed(self.dev_file)

        logger.info(
            f"Loaded {len(X_train)} training pairs, {len(X_dev)} dev pairs. "
            f"Train classes: {dict(zip(*np.unique(y_train, return_counts=True)))}"
        )

        candidate_configs = [
            {"C": 0.5, "class_weight": "balanced", "sublinear_tf": True, "ngram_range": (1, 2), "max_features": 10000},
            {"C": 1.0, "class_weight": "balanced", "sublinear_tf": True, "ngram_range": (1, 2), "max_features": 10000},
            {"C": 2.0, "class_weight": "balanced", "sublinear_tf": True, "ngram_range": (1, 2), "max_features": 10000},
            {"C": 5.0, "class_weight": "balanced", "sublinear_tf": True, "ngram_range": (1, 2), "max_features": 10000},
            {"C": 1.0, "class_weight": None, "sublinear_tf": True, "ngram_range": (1, 2), "max_features": 10000},
            {"C": 2.0, "class_weight": None, "sublinear_tf": True, "ngram_range": (1, 2), "max_features": 10000},
        ]

        best_score = -1.0
        best_cfg = candidate_configs[0]

        logger.info("Evaluating candidate hyperparameters on development split...")
        tuning_results = []

        for cfg in candidate_configs:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range=cfg["ngram_range"],
                    max_features=cfg["max_features"],
                    sublinear_tf=cfg["sublinear_tf"],
                    token_pattern=r"(?u)\b[\w-]+\b",  # Retain hyphenated scientific terms
                )),
                ("clf", LogisticRegression(
                    C=cfg["C"],
                    class_weight=cfg["class_weight"],
                    max_iter=300,
                    random_state=self.random_seed,
                )),
            ])

            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_dev)
            macro_f1 = float(f1_score(y_dev, preds, average="macro", labels=CANONICAL_LABELS))
            tuning_results.append({"config": cfg, "dev_macro_f1": macro_f1})
            logger.info(f"Config C={cfg['C']}, weight={cfg['class_weight']} -> Dev Macro-F1: {macro_f1:.4f}")

            if macro_f1 > best_score:
                best_score = macro_f1
                best_cfg = cfg

        logger.info(f"Selected best config: {best_cfg} with Dev Macro-F1: {best_score:.4f}")
        self.best_params = best_cfg

        # Final fit on training data
        start_train_time = time.time()
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=best_cfg["ngram_range"],
                max_features=best_cfg["max_features"],
                sublinear_tf=best_cfg["sublinear_tf"],
                token_pattern=r"(?u)\b[\w-]+\b",
            )),
            ("clf", LogisticRegression(
                C=best_cfg["C"],
                class_weight=best_cfg["class_weight"],
                max_iter=500,
                random_state=self.random_seed,
            )),
        ])

        self.pipeline.fit(X_train, y_train)
        training_duration_s = time.time() - start_train_time

        # Comprehensive evaluation on development partition
        start_eval_time = time.time()
        preds = self.pipeline.predict(X_dev)
        probs = self.pipeline.predict_proba(X_dev)
        inference_duration_s = time.time() - start_eval_time

        acc = float(accuracy_score(y_dev, preds))
        macro_f1 = float(f1_score(y_dev, preds, average="macro", labels=CANONICAL_LABELS))
        weighted_f1 = float(f1_score(y_dev, preds, average="weighted", labels=CANONICAL_LABELS))

        precision, recall, f1, support = precision_recall_fscore_support(
            y_dev, preds, labels=CANONICAL_LABELS, zero_division=0
        )

        per_class_metrics = {}
        for idx, lbl in enumerate(CANONICAL_LABELS):
            per_class_metrics[lbl] = {
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }

        cm = confusion_matrix(y_dev, preds, labels=CANONICAL_LABELS).tolist()

        # Identify sample error cases for error analysis
        error_cases: List[Dict[str, Any]] = []
        correct_cases: List[Dict[str, Any]] = []

        for idx, (true_lbl, pred_lbl) in enumerate(zip(y_dev, preds)):
            case_info = {
                "claim_id": dev_meta[idx]["claim_id"],
                "claim": dev_meta[idx]["claim"],
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "confidence": round(float(np.max(probs[idx])), 4),
            }
            if true_lbl != pred_lbl and len(error_cases) < 15:
                error_cases.append(case_info)
            elif true_lbl == pred_lbl and len(correct_cases) < 10:
                correct_cases.append(case_info)

        self.metrics = {
            "model_type": "TF-IDF + Logistic Regression",
            "model_version": "baseline_v1",
            "evaluated_split": "dev",
            "split_size": len(X_dev),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "accuracy": round(acc, 4),
            "per_class": per_class_metrics,
            "confusion_matrix": {
                "labels": CANONICAL_LABELS,
                "matrix": cm,
            },
            "training_time_seconds": round(training_duration_s, 3),
            "inference_time_seconds": round(inference_duration_s, 3),
            "sample_errors": error_cases,
            "sample_correct": correct_cases,
            "hyperparameters": best_cfg,
            "tuning_history": tuning_results,
        }

        return self.metrics

    def save_artifacts(self) -> Dict[str, Path]:
        """Saves pipeline, label mapping, config, and dev metrics to models/baseline/."""
        if self.pipeline is None:
            raise RuntimeError("Pipeline must be trained before saving artifacts.")

        artifacts: Dict[str, Path] = {}

        # 1. Pipeline weights and vectorizer
        model_path = self.output_dir / "model.joblib"
        joblib.dump(self.pipeline, model_path)
        artifacts["model"] = model_path

        # 2. Label mapping
        label_map_path = self.output_dir / "label_mapping.json"
        label_data = {
            "canonical_labels": CANONICAL_LABELS,
            "label_to_index": {lbl: idx for idx, lbl in enumerate(CANONICAL_LABELS)},
            "index_to_label": {idx: lbl for idx, lbl in enumerate(CANONICAL_LABELS)},
        }
        with open(label_map_path, "w", encoding="utf-8") as f:
            json.dump(label_data, f, indent=2)
        artifacts["label_mapping"] = label_map_path

        # 3. Training config
        config_path = self.output_dir / "config.json"
        config_data = {
            "model_name": "tfidf_logistic_regression",
            "model_version": "baseline_v1",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": self.random_seed,
            "train_file": str(self.train_file),
            "dev_file": str(self.dev_file),
            "hyperparameters": self.best_params,
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)
        artifacts["config"] = config_path

        # 4. Metrics
        metrics_path = self.output_dir / "dev_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)
        artifacts["dev_metrics"] = metrics_path

        logger.info(f"Saved baseline artifacts to: {self.output_dir}")
        return artifacts


def load_baseline_pipeline(model_dir: Path = BASELINE_MODEL_DIR) -> Pipeline:
    """Loads saved baseline Pipeline from disk."""
    model_path = Path(model_dir) / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Baseline model not found at: {model_path}")
    return joblib.load(model_path)


def predict_with_baseline(
    pipeline: Pipeline,
    claim: str,
    evidence: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Inference function using trained baseline pipeline matching standardized contract."""
    if not claim or not claim.strip():
        return {
            "predicted_label": LABEL_NOT_ENOUGH_INFO,
            "confidence": 0.0,
            "class_probabilities": {lbl: 0.0 for lbl in CANONICAL_LABELS},
            "evidence_used": [],
            "model_version": "tfidf_logreg_baseline_v1",
            "status": "INPUT_ERROR",
            "warnings": ["Empty claim text provided."],
        }

    valid_evidence = [e.strip() for e in (evidence or []) if e and e.strip()]
    if not valid_evidence:
        return {
            "predicted_label": LABEL_NOT_ENOUGH_INFO,
            "confidence": 1.0,
            "class_probabilities": {
                LABEL_NOT_ENOUGH_INFO: 1.0,
                LABEL_SUPPORT: 0.0,
                LABEL_REFUTE: 0.0,
            },
            "evidence_used": [],
            "model_version": "tfidf_logreg_baseline_v1",
            "status": "INSUFFICIENT_EVIDENCE",
            "warnings": ["No candidate evidence provided."],
        }

    # Aggregate candidate evidence passages
    combined_evidence = " ".join(valid_evidence)
    formatted_input = format_claim_evidence_input(claim, combined_evidence)

    probs = pipeline.predict_proba([formatted_input])[0]
    classes = list(pipeline.classes_)

    prob_dict = {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(classes)}
    pred_label = str(pipeline.predict([formatted_input])[0])
    confidence = round(float(np.max(probs)), 4)

    return {
        "predicted_label": pred_label,
        "confidence": confidence,
        "class_probabilities": prob_dict,
        "evidence_used": valid_evidence,
        "model_version": "tfidf_logreg_baseline_v1",
        "status": "SUCCESS",
        "warnings": [],
    }


def main():
    trainer = BaselineTrainer()
    metrics = trainer.tune_and_train()
    artifacts = trainer.save_artifacts()

    print("\n=======================================================")
    print("Baseline Training & Dev Evaluation Complete")
    print(f"Model: {metrics['model_type']} ({metrics['model_version']})")
    print(f"Dev Macro-F1: {metrics['macro_f1']} | Accuracy: {metrics['accuracy']}")
    print("Per-Class Metrics:")
    for lbl, m in metrics["per_class"].items():
        print(f"  {lbl}: P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f} (support={m['support']})")
    print("Confusion Matrix:")
    print(f"  Labels: {metrics['confusion_matrix']['labels']}")
    for row in metrics['confusion_matrix']['matrix']:
        print(f"  {row}")
    print(f"Saved artifacts to: {BASELINE_MODEL_DIR}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
