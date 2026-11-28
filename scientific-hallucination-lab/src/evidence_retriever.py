"""Scientific evidence retrieval module (Phase 3).

Indexes the complete official SciFact abstract corpus (5,183 documents) using BM25,
retrieves top-k relevant scientific documents for any extracted claim,
extracts the exact most relevant rationale sentences, and preserves complete
document IDs, titles, and provenance metadata.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from src.config import CORPUS_DIR, SPLITS_DIR

logger = logging.getLogger("EvidenceRetriever")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def tokenize_scientific_query(text: str) -> List[str]:
    """Tokenizes scientific text preserving hyphenated terms and alphanumeric tokens."""
    if not text:
        return []
    return re.findall(r"\b[\w-]+\b", text.lower())


class ScientificEvidenceRetriever:
    """Manages BM25 indexing and evidence extraction over the SciFact corpus."""

    def __init__(
        self,
        corpus_path: Path = CORPUS_DIR / "corpus.jsonl",
        min_relevance_score: float = 2.5,
    ):
        self.corpus_path = Path(corpus_path)
        self.min_relevance_score = min_relevance_score

        self.documents: List[Dict[str, Any]] = []
        self.doc_id_to_idx: Dict[int, int] = {}
        self.tokenized_corpus: List[List[str]] = []
        self.bm25_index: Optional[BM25Okapi] = None

        self._build_index()

    def _build_index(self) -> None:
        """Loads and indexes all 5,183 corpus abstracts with BM25."""
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")

        logger.info(f"Indexing full scientific corpus from: {self.corpus_path}")
        start_time = time.time()

        docs: List[Dict[str, Any]] = []
        doc_id_map: Dict[int, int] = {}
        tokenized: List[List[str]] = []

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                doc_id = int(rec["doc_id"])
                docs.append(rec)
                doc_id_map[doc_id] = idx

                title = rec.get("title", "")
                abstract_text = " ".join(rec.get("abstract", []))
                doc_text = f"{title} {abstract_text}"
                tokenized.append(tokenize_scientific_query(doc_text))

        self.documents = docs
        self.doc_id_to_idx = doc_id_map
        self.tokenized_corpus = tokenized
        self.bm25_index = BM25Okapi(tokenized)

        logger.info(
            f"Successfully indexed {len(docs)} scientific documents in {time.time() - start_time:.2f}s."
        )

    def retrieve(
        self,
        claim: str,
        top_k: int = 3,
        sentences_per_doc: int = 2,
    ) -> Dict[str, Any]:
        """Retrieves top-k evidence documents and extract key rationale passages.

        Args:
            claim: Scientific claim text to query.
            top_k: Number of candidate documents to retrieve.
            sentences_per_doc: Number of most relevant sentences to extract per document.

        Returns:
            dict containing:
                - 'claim': queried claim
                - 'retrieved_documents': list of document dicts with doc_id, title, score, passages
                - 'evidence_passages': flat list of candidate evidence strings
                - 'status': 'SUCCESS' or 'INSUFFICIENT_EVIDENCE'
        """
        if not claim or not claim.strip():
            return {
                "claim": "",
                "retrieved_documents": [],
                "evidence_passages": [],
                "status": "INPUT_ERROR",
                "warnings": ["Empty claim query provided."],
            }

        tokens = tokenize_scientific_query(claim)
        if not tokens:
            return {
                "claim": claim,
                "retrieved_documents": [],
                "evidence_passages": [],
                "status": "INSUFFICIENT_EVIDENCE",
                "warnings": ["Claim yielded no query tokens."],
            }

        scores = self.bm25_index.get_scores(tokens)
        ranked_indices = scores.argsort()[::-1][:top_k]

        retrieved_docs: List[Dict[str, Any]] = []
        flat_passages: List[str] = []

        for idx in ranked_indices:
            score = float(scores[idx])
            if score < self.min_relevance_score:
                continue

            doc = self.documents[idx]
            doc_id = int(doc["doc_id"])
            title = doc.get("title", "")
            abstract_sentences = doc.get("abstract", [])

            # Rank sentences within the abstract to find exact rationale sentences
            ranked_sentences = self._rank_sentences_in_abstract(claim, abstract_sentences, top_n=sentences_per_doc)
            selected_sentence_texts = [s["text"] for s in ranked_sentences]
            selected_indices = [s["index"] for s in ranked_sentences]

            passage_snippet = " ".join(selected_sentence_texts)
            if passage_snippet:
                flat_passages.append(passage_snippet)

            retrieved_docs.append({
                "doc_id": doc_id,
                "title": title,
                "bm25_score": round(score, 3),
                "sentence_indices": selected_indices,
                "selected_passage": passage_snippet,
                "full_abstract": " ".join(abstract_sentences),
            })

        status = "SUCCESS" if retrieved_docs else "INSUFFICIENT_EVIDENCE"
        warnings = []
        if not retrieved_docs:
            warnings.append(
                "No documents in the SciFact corpus exceeded the relevance threshold for this claim."
            )

        return {
            "claim": claim,
            "retrieved_documents": retrieved_docs,
            "evidence_passages": flat_passages,
            "status": status,
            "warnings": warnings,
        }

    def _rank_sentences_in_abstract(
        self,
        claim: str,
        abstract_sentences: List[str],
        top_n: int = 2,
    ) -> List[Dict[str, Any]]:
        """Ranks individual sentences within an abstract against the claim using token overlap."""
        if not abstract_sentences:
            return []

        claim_tokens = set(tokenize_scientific_query(claim))
        if not claim_tokens:
            return [{"index": i, "text": s} for i, s in enumerate(abstract_sentences[:top_n])]

        scored_sentences = []
        for i, sent in enumerate(abstract_sentences):
            sent_tokens = set(tokenize_scientific_query(sent))
            overlap = len(claim_tokens & sent_tokens)
            scored_sentences.append({"index": i, "text": sent, "overlap": overlap})

        # Sort by overlap descending, then sentence index ascending
        scored_sentences.sort(key=lambda x: (x["overlap"], -x["index"]), reverse=True)
        return scored_sentences[:top_n]

    def evaluate_retrieval_benchmark(
        self,
        split_file: Path = SPLITS_DIR / "claims_dev.jsonl",
        k_values: List[int] = (1, 3, 5),
    ) -> Dict[str, Any]:
        """Evaluates document retrieval recall on gold cited documents in a SciFact split."""
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        gold_records = []
        with open(split_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    # Consider claims with gold evidence or cited docs
                    gold_docs = list(r.get("evidence", {}).keys()) or [str(d) for d in r.get("cited_doc_ids", [])]
                    if gold_docs:
                        gold_records.append((r["claim"], set(int(d) for d in gold_docs)))

        logger.info(f"Evaluating retrieval on {len(gold_records)} claims with gold documents...")

        recall_at_k = {f"Recall@{k}": 0.0 for k in k_values}
        mrr = 0.0

        for claim, gold_ids in gold_records:
            tokens = tokenize_scientific_query(claim)
            scores = self.bm25_index.get_scores(tokens)
            max_k = max(k_values)
            top_indices = scores.argsort()[::-1][:max_k]
            retrieved_ids = [int(self.documents[idx]["doc_id"]) for idx in top_indices]

            # Compute Recall@K
            for k in k_values:
                k_retrieved = set(retrieved_ids[:k])
                if k_retrieved & gold_ids:
                    recall_at_k[f"Recall@{k}"] += 1.0

            # Compute MRR
            rank = None
            for r_idx, r_id in enumerate(retrieved_ids, start=1):
                if r_id in gold_ids:
                    rank = r_idx
                    break
            if rank:
                mrr += 1.0 / rank

        total = len(gold_records)
        metrics = {k: round(v / total, 4) for k, v in recall_at_k.items()}
        metrics["MRR"] = round(mrr / total, 4)
        metrics["total_evaluated_claims"] = total

        logger.info(f"Retrieval Benchmark Metrics: {metrics}")
        return metrics


# Global singleton instance
_GLOBAL_RETRIEVER: Optional[ScientificEvidenceRetriever] = None


def get_evidence_retriever() -> ScientificEvidenceRetriever:
    """Returns lazily instantiated global retriever singleton."""
    global _GLOBAL_RETRIEVER
    if _GLOBAL_RETRIEVER is None:
        _GLOBAL_RETRIEVER = ScientificEvidenceRetriever()
    return _GLOBAL_RETRIEVER


def retrieve_evidence_for_claim(claim: str, top_k: int = 3) -> Dict[str, Any]:
    """Top-level convenience function for claim evidence retrieval."""
    retriever = get_evidence_retriever()
    return retriever.retrieve(claim, top_k=top_k)


def main():
    retriever = get_evidence_retriever()
    query = "0-dimensional biomaterials show inductive properties."
    res = retriever.retrieve(query, top_k=2)
    print("\n=======================================================")
    print("Scientific Evidence Retrieval Test")
    print(f"Claim: {query}")
    print(f"Status: {res['status']}")
    print(f"Retrieved Documents: {len(res['retrieved_documents'])}")
    for d in res["retrieved_documents"]:
        print(f"  [Doc {d['doc_id']}] BM25 Score: {d['bm25_score']}")
        print(f"  Title: {d['title']}")
        print(f"  Passage: {d['selected_passage']}")
    print("=======================================================\n")

    bench = retriever.evaluate_retrieval_benchmark()
    print("Retrieval Benchmark Results on SciFact Dev:")
    for k, v in bench.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
