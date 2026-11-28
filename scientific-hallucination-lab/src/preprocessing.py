"""Data preprocessing module for Scientific Hallucination Lab.

Converts raw SciFact claim annotations and corpus abstracts into standardized,
leak-free training and evaluation pairs for downstream claim verifiers.
Preserves raw files untouched, canonicalizes labels, and handles multi-evidence claims.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    CORPUS_DIR,
    LABEL_NOT_ENOUGH_INFO,
    LABEL_REFUTE,
    LABEL_SUPPORT,
    PROCESSED_DATA_DIR,
    RAW_TO_CANONICAL_LABEL_MAP,
    SPLITS_DIR,
)

logger = logging.getLogger("Preprocessing")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def normalize_scientific_text(text: str) -> str:
    """Cleans whitespace and formatting while preserving scientific symbols and negations.

    Retains scientific notations, hyphens (e.g. 'COVID-19', 'PD-1', '0-dimensional'),
    parentheses, brackets, and vital negation markers ('not', 'never', 'fail', 'lack').
    """
    if not text:
        return ""
    # Replace multiple whitespace with single space
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned


class SciFactPreprocessor:
    """Preprocesses SciFact claims and abstracts into structured verifier inputs."""

    def __init__(
        self,
        corpus_file: Path = CORPUS_DIR / "corpus.jsonl",
        splits_dir: Path = SPLITS_DIR,
        processed_dir: Path = PROCESSED_DATA_DIR,
    ):
        self.corpus_file = Path(corpus_file)
        self.splits_dir = Path(splits_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self._corpus: Optional[Dict[int, Dict[str, Any]]] = None

    @property
    def corpus(self) -> Dict[int, Dict[str, Any]]:
        """Lazily loads and caches the corpus abstracts."""
        if self._corpus is None:
            if not self.corpus_file.exists():
                raise FileNotFoundError(f"Corpus file not found: {self.corpus_file}")
            corpus: Dict[int, Dict[str, Any]] = {}
            with open(self.corpus_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        corpus[int(obj["doc_id"])] = obj
            self._corpus = corpus
            logger.info(f"Loaded {len(corpus)} corpus documents into preprocessor cache.")
        return self._corpus

    def get_abstract_sentences(self, doc_id: int) -> List[str]:
        """Returns the list of abstract sentences for a given doc_id."""
        doc = self.corpus.get(doc_id)
        if not doc:
            return []
        return doc.get("abstract", [])

    def get_evidence_text(self, doc_id: int, sentence_indices: List[int]) -> str:
        """Retrieves and joins the exact rationale sentences from the specified abstract."""
        sentences = self.get_abstract_sentences(doc_id)
        if not sentences:
            return ""
        extracted = [
            sentences[idx] for idx in sorted(sentence_indices)
            if 0 <= idx < len(sentences)
        ]
        return normalize_scientific_text(" ".join(extracted))

    def get_full_abstract_text(self, doc_id: int) -> str:
        """Returns the full abstract text joined as a paragraph."""
        sentences = self.get_abstract_sentences(doc_id)
        return normalize_scientific_text(" ".join(sentences))

    def process_claim_record(self, raw_record: Dict[str, Any], is_test: bool = False) -> Dict[str, Any]:
        """Converts a raw JSONL claim into a canonical processed claim representation."""
        claim_id = raw_record["id"]
        claim_text = normalize_scientific_text(raw_record["claim"])
        cited_docs = raw_record.get("cited_doc_ids", []) or []

        if is_test:
            # Official test set has intentionally withheld labels
            return {
                "id": claim_id,
                "claim": claim_text,
                "cited_doc_ids": cited_docs,
                "label": None,
                "evidence_pairs": [],
            }

        evidence_dict = raw_record.get("evidence", {})
        pairs: List[Dict[str, Any]] = []

        if not evidence_dict:
            # NOT_ENOUGH_INFO case
            claim_label = LABEL_NOT_ENOUGH_INFO
            # Pair with cited documents as unsupportive / neutral evidence context
            for cited_id in cited_docs:
                full_abstract = self.get_full_abstract_text(cited_id)
                pairs.append({
                    "doc_id": cited_id,
                    "evidence_sentences": [],
                    "evidence_text": full_abstract,
                    "label": LABEL_NOT_ENOUGH_INFO,
                })
        else:
            labels_present = set()
            for doc_id_str, items in evidence_dict.items():
                doc_id = int(doc_id_str)
                for item in items:
                    raw_label = item.get("label", "")
                    canonical_label = RAW_TO_CANONICAL_LABEL_MAP.get(raw_label, raw_label)
                    labels_present.add(canonical_label)
                    sentences = item.get("sentences", [])
                    evidence_text = self.get_evidence_text(doc_id, sentences)

                    pairs.append({
                        "doc_id": doc_id,
                        "evidence_sentences": sentences,
                        "evidence_text": evidence_text,
                        "label": canonical_label,
                    })

            # Determine dominant claim-level label
            if len(labels_present) == 1:
                claim_label = list(labels_present)[0]
            elif LABEL_REFUTE in labels_present:
                claim_label = LABEL_REFUTE
            else:
                claim_label = LABEL_SUPPORT

        return {
            "id": claim_id,
            "claim": claim_text,
            "cited_doc_ids": cited_docs,
            "label": claim_label,
            "evidence_pairs": pairs,
        }

    def process_split(self, split_name: str) -> Path:
        """Processes an official split file and writes output to data/processed/."""
        source_file = self.splits_dir / f"claims_{split_name}.jsonl"
        if not source_file.exists():
            raise FileNotFoundError(f"Source split file does not exist: {source_file}")

        is_test = (split_name == "test")
        output_file = self.processed_dir / f"{split_name}_processed.jsonl"
        processed_records: List[Dict[str, Any]] = []

        with open(source_file, "r", encoding="utf-8") as f_in:
            for line in f_in:
                if line.strip():
                    raw = json.loads(line)
                    proc = self.process_claim_record(raw, is_test=is_test)
                    processed_records.append(proc)

        with open(output_file, "w", encoding="utf-8") as f_out:
            for rec in processed_records:
                f_out.write(json.dumps(rec) + "\n")

        logger.info(
            f"Processed {len(processed_records)} records for split '{split_name}' -> {output_file}"
        )
        return output_file

    def generate_pairwise_dataset(self, split_name: str) -> List[Dict[str, Any]]:
        """Flattens processed split into (claim, evidence_text, label) triples for classifier training."""
        processed_file = self.processed_dir / f"{split_name}_processed.jsonl"
        if not processed_file.exists():
            self.process_split(split_name)

        pairs: List[Dict[str, Any]] = []
        with open(processed_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    claim_id = rec["id"]
                    claim_text = rec["claim"]
                    ev_pairs = rec.get("evidence_pairs", [])

                    if not ev_pairs and rec.get("label") == LABEL_NOT_ENOUGH_INFO:
                        pairs.append({
                            "claim_id": claim_id,
                            "doc_id": None,
                            "claim": claim_text,
                            "evidence": "",
                            "label": LABEL_NOT_ENOUGH_INFO,
                        })
                    else:
                        for p in ev_pairs:
                            pairs.append({
                                "claim_id": claim_id,
                                "doc_id": p.get("doc_id"),
                                "claim": claim_text,
                                "evidence": p.get("evidence_text", ""),
                                "label": p.get("label"),
                            })

        return pairs

    def run_all(self) -> Dict[str, Path]:
        """Processes all official splits."""
        outputs = {}
        for s in ["train", "dev", "test"]:
            outputs[s] = self.process_split(s)
        return outputs


def main():
    preprocessor = SciFactPreprocessor()
    outputs = preprocessor.run_all()
    print("\nData preprocessing complete.")
    for s, p in outputs.items():
        print(f"  {s}: {p}")


if __name__ == "__main__":
    main()
