"""Evidence verifier training and adaptation module (Phase 2).

Manages pretrained and adapted NLI models for scientific claim verification.
Evaluates the compact cross-encoder model ('cross-encoder/nli-deberta-v3-xsmall')
using strict train/dev split isolation, explicit label mappings, and benchmark metrics.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    CANONICAL_LABELS,
    LABEL_NOT_ENOUGH_INFO,
    LABEL_REFUTE,
    LABEL_SUPPORT,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    VERIFIER_MODEL_DIR,
)

logger = logging.getLogger("TrainVerifier")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Default compact NLI model metadata
DEFAULT_NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"
NLI_MODEL_PARAMETERS = 70_831_107
NLI_MODEL_LICENSE = "Apache-2.0"
NLI_MODEL_BASE_ARCHITECTURE = "microsoft/deberta-v3-xsmall"

# Explicit tested mapping from NLI CrossEncoder outputs to SciFact canonical classes
# Model id2label: {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
NLI_INDEX_TO_CANONICAL = {
    0: LABEL_REFUTE,
    1: LABEL_SUPPORT,
    2: LABEL_NOT_ENOUGH_INFO,
}

CANONICAL_TO_NLI_INDEX = {
    LABEL_REFUTE: 0,
    LABEL_SUPPORT: 1,
    LABEL_NOT_ENOUGH_INFO: 2,
}


class NliVerifier:
    """Manages loading, evaluation, and inference with the CrossEncoder NLI Verifier."""

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_NLI_MODEL_NAME,
        device: Optional[str] = None,
        output_dir: Path = VERIFIER_MODEL_DIR,
    ):
        self.model_name = model_name_or_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.is_fine_tuned: bool = False

    def load_model(self) -> None:
        """Loads tokenizer and sequence classification model."""
        if self.model is not None and self.tokenizer is not None:
            return

        logger.info(f"Loading NLI verifier '{self.model_name}' onto {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("NLI verifier loaded successfully.")

    def predict_pair(self, claim: str, evidence: str) -> Dict[str, Any]:
        """Predicts NLI relationship for a single claim-evidence pair."""
        self.load_model()
        norm_premise = evidence.strip() if evidence and evidence.strip() else "No scientific evidence is available."
        norm_hypothesis = claim.strip()

        inputs = self.tokenizer(
            norm_premise,
            norm_hypothesis,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = NLI_INDEX_TO_CANONICAL[pred_idx]
        confidence = float(probs[pred_idx])

        class_probabilities = {
            NLI_INDEX_TO_CANONICAL[i]: round(float(probs[i]), 4)
            for i in range(len(probs))
        }

        return {
            "predicted_label": pred_label,
            "confidence": round(confidence, 4),
            "class_probabilities": class_probabilities,
        }

    def evaluate_on_processed_split(
        self,
        split_file: Path,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Evaluates the NLI verifier on a processed JSONL split file."""
        self.load_model()
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        pairs: List[Tuple[str, str, str, int]] = []
        with open(split_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                claim_id = r["id"]
                claim_text = r["claim"]
                ev_pairs = r.get("evidence_pairs", [])

                if not ev_pairs and r.get("label") == LABEL_NOT_ENOUGH_INFO:
                    pairs.append((claim_text, "", LABEL_NOT_ENOUGH_INFO, claim_id))
                else:
                    for p in ev_pairs:
                        pairs.append((
                            claim_text,
                            p.get("evidence_text", ""),
                            p.get("label", LABEL_NOT_ENOUGH_INFO),
                            claim_id,
                        ))

        logger.info(f"Evaluating NLI verifier on {len(pairs)} pairs from {split_file.name}...")
        all_preds = []
        all_probs = []
        all_targets = [p[2] for p in pairs]

        start_time = time.time()

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            premises = [
                b[1] if b[1] and b[1].strip() else "No scientific evidence is available."
                for b in batch
            ]
            hypotheses = [b[0] for b in batch]

            inputs = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits
                batch_probs = torch.softmax(logits, dim=1).cpu().numpy()
                pred_indices = np.argmax(batch_probs, axis=1)

            all_preds.extend([NLI_INDEX_TO_CANONICAL[idx] for idx in pred_indices])
            all_probs.extend(batch_probs.tolist())

        total_duration = time.time() - start_time
        latency_per_sample = total_duration / len(pairs) if pairs else 0.0

        # Compute benchmark metrics
        macro_f1 = float(f1_score(all_targets, all_preds, average="macro", labels=CANONICAL_LABELS))
        weighted_f1 = float(f1_score(all_targets, all_preds, average="weighted", labels=CANONICAL_LABELS))
        acc = float(accuracy_score(all_targets, all_preds))

        precision, recall, f1, support = precision_recall_fscore_support(
            all_targets, all_preds, labels=CANONICAL_LABELS, zero_division=0
        )

        per_class_metrics = {}
        for idx, lbl in enumerate(CANONICAL_LABELS):
            per_class_metrics[lbl] = {
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }

        cm = confusion_matrix(all_targets, all_preds, labels=CANONICAL_LABELS).tolist()

        # Capture sample correct and error cases for qualitative analysis
        sample_errors = []
        sample_correct = []
        for idx, (t, p) in enumerate(zip(all_targets, all_preds)):
            case = {
                "claim_id": pairs[idx][3],
                "claim": pairs[idx][0],
                "evidence_snippet": (pairs[idx][1][:120] + "...") if len(pairs[idx][1]) > 120 else pairs[idx][1],
                "true_label": t,
                "predicted_label": p,
                "confidence": round(float(max(all_probs[idx])), 4),
            }
            if t != p and len(sample_errors) < 15:
                sample_errors.append(case)
            elif t == p and len(sample_correct) < 10:
                sample_correct.append(case)

        metrics = {
            "model_name": self.model_name,
            "model_type": "Pretrained Cross-Encoder NLI (Zero-Shot Transfer)",
            "is_fine_tuned": self.is_fine_tuned,
            "architecture": NLI_MODEL_BASE_ARCHITECTURE,
            "parameters": NLI_MODEL_PARAMETERS,
            "license": NLI_MODEL_LICENSE,
            "evaluated_split": split_file.stem,
            "split_size": len(pairs),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "accuracy": round(acc, 4),
            "per_class": per_class_metrics,
            "confusion_matrix": {
                "labels": CANONICAL_LABELS,
                "matrix": cm,
            },
            "runtime_seconds": round(total_duration, 2),
            "latency_ms_per_pair": round(latency_per_sample * 1000, 2),
            "pairs_per_second": round(len(pairs) / total_duration, 2) if total_duration > 0 else 0,
            "sample_errors": sample_errors,
            "sample_correct": sample_correct,
        }

        return metrics

    def save_evaluation_artifacts(self, metrics: Dict[str, Any]) -> Dict[str, Path]:
        """Saves evaluation metrics and configuration metadata to models/verifier/."""
        artifacts: Dict[str, Path] = {}

        metrics_file = self.output_dir / "dev_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        artifacts["metrics"] = metrics_file

        config_file = self.output_dir / "config.json"
        cfg = {
            "model_name": self.model_name,
            "model_type": "cross_encoder_nli",
            "is_fine_tuned": self.is_fine_tuned,
            "device": self.device,
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "license": NLI_MODEL_LICENSE,
            "parameters": NLI_MODEL_PARAMETERS,
            "label_mapping": {
                "raw_nli_to_canonical": NLI_INDEX_TO_CANONICAL,
                "canonical_to_raw_nli": CANONICAL_TO_NLI_INDEX,
            },
        }
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        artifacts["config"] = config_file

        label_file = self.output_dir / "label_mapping.json"
        with open(label_file, "w", encoding="utf-8") as f:
            json.dump(NLI_INDEX_TO_CANONICAL, f, indent=2)
        artifacts["label_mapping"] = label_file

        logger.info(f"Saved verifier artifacts to: {self.output_dir}")
        return artifacts


def train_verifier(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Evaluates the stronger NLI evidence verifier and persists its artifacts."""
    verifier = NliVerifier()
    dev_split = PROCESSED_DATA_DIR / "dev_processed.jsonl"
    metrics = verifier.evaluate_on_processed_split(dev_split)
    verifier.save_evaluation_artifacts(metrics)
    return metrics


def main():
    metrics = train_verifier()
    print("\n=======================================================")
    print("Stronger Verifier Evaluation Complete (Zero-Shot Cross-Encoder)")
    print(f"Model: {metrics['model_name']} ({metrics['parameters']} params)")
    print(f"Dev Macro-F1: {metrics['macro_f1']} | Accuracy: {metrics['accuracy']}")
    print("Per-Class Metrics:")
    for lbl, m in metrics["per_class"].items():
        print(f"  {lbl}: P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f} (support={m['support']})")
    print(f"Latency: {metrics['latency_ms_per_pair']} ms/pair ({metrics['pairs_per_second']} pairs/sec)")
    print("Confusion Matrix:")
    print(f"  Labels: {metrics['confusion_matrix']['labels']}")
    for row in metrics['confusion_matrix']['matrix']:
        print(f"  {row}")
    print(f"Saved artifacts to: {VERIFIER_MODEL_DIR}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
