"""Inference wrapper for the fine-tuned NLI verifier produced by `python -m src.finetune_nli` (needs torch + transformers)."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from src.config import MODELS_DIR

logger = logging.getLogger("NeuralVerifier")

FINETUNED_NLI_DIR = Path(MODELS_DIR) / "finetuned_nli"
LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]


class NeuralNLIVerifier:
    """premise = selected evidence sentences, hypothesis = claim; 3-way softmax in the canonical LABELS order."""

    def __init__(self, model_dir: Path = FINETUNED_NLI_DIR, device: Optional[str] = None, max_length: int = 256):
        self.model_dir = Path(model_dir)
        self.device = device
        self.max_length = max_length
        self._tok = None
        self._model = None
        self._order: List[str] = LABELS

    @classmethod
    def available(cls, model_dir: Path = FINETUNED_NLI_DIR) -> bool:
        return (Path(model_dir) / "label_order.json").exists()

    def load(self) -> "NeuralNLIVerifier":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._model is None:
            self._order = json.loads((self.model_dir / "label_order.json").read_text(encoding="utf-8"))
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tok = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device).eval()
        return self

    def predict(self, claim: str, evidence: str) -> Dict[str, float]:
        return self.predict_batch([(claim, evidence)])[0]

    def predict_batch(self, pairs: List[tuple], batch_size: int = 32) -> List[Dict[str, float]]:
        import torch

        self.load()
        out: List[Dict[str, float]] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            enc = self._tok([e or "No evidence." for _, e in chunk], [c for c, _ in chunk], truncation=True,
                            max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits.float(), dim=-1).cpu().numpy()
            for p in probs:
                out.append({lab: float(p[k]) for k, lab in enumerate(self._order)})
        return out
