"""PubMedQA (Jin et al., EMNLP 2019) support: loader, official split, and conversion of its abstracts to retrieval-corpus documents.

Only PQA-L (1,000 expert-labelled yes/no/maybe questions) is used. Each record has a question, the abstract WITHOUT its conclusion
(`CONTEXTS`), the conclusion (`LONG_ANSWER`) and the expert answer. Two uses in this project:

1. Answer-level benchmark: `python -m experiments.answer_level_benchmark --dataset pubmedqa` (yes -> TRUE, no -> FALSE; "maybe" is
   excluded because the benchmark scores TRUE/FALSE only).
2. Extra retrieval corpus: with `USE_PUBMEDQA_CORPUS=1` the 1,000 abstracts are added to the 5,183 SciFact abstracts and a SEPARATE engine
   file (models/improved/engine_pubmedqa.joblib) is trained, so the default SciFact-only engine and all its numbers are untouched.

Design notes (state them when reporting results):
* PubMedQA document ids are 10_000_000_000 + PMID, so they can never collide with SciFact ids.
* Abstract titles are NOT available in PQA-L and the question is derived from the title, so the index title is left empty: retrieval has to
  match the abstract text instead of getting a free title match.
* The source abstract of each question is in the corpus. That makes the evidence arms easier than real open-domain use.
"""

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from src.config import CORPUS_DIR, DATA_DIR

PUBMEDQA_DIR = Path(DATA_DIR) / "pubmedqa"
CORPUS_FILE = Path(CORPUS_DIR) / "pubmedqa_corpus.jsonl"
DOC_ID_OFFSET = 10_000_000_000
_BASE = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/"
RAW_FILES = {"ori_pqal.json": _BASE + "ori_pqal.json", "test_ground_truth.json": _BASE + "test_ground_truth.json"}
LABEL_TO_GOLD = {"yes": "TRUE", "no": "FALSE"}  # "maybe" has no TRUE/FALSE equivalent and is excluded from scoring


def download(force: bool = False) -> None:
    PUBMEDQA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in RAW_FILES.items():
        dest = PUBMEDQA_DIR / name
        if dest.exists() and not force:
            continue
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URL)
            dest.write_bytes(r.read())


def _raw() -> Dict[str, Any]:
    f = PUBMEDQA_DIR / "ori_pqal.json"
    if not f.exists():
        download()
    return json.loads(f.read_text(encoding="utf-8"))


def _test_ids() -> Dict[str, str]:
    f = PUBMEDQA_DIR / "test_ground_truth.json"
    if not f.exists():
        download()
    return json.loads(f.read_text(encoding="utf-8"))


def load_pubmedqa(split: str = "all") -> List[Dict[str, Any]]:
    """Records sorted by PMID. split: 'test' (official 500), 'dev' (the other 500) or 'all'."""
    if split not in ("test", "dev", "all"):
        raise ValueError("split must be 'test', 'dev' or 'all'")
    test = _test_ids()
    out = []
    for pmid, r in sorted(_raw().items(), key=lambda kv: int(kv[0])):
        sp = "test" if pmid in test else "dev"
        if split in (sp, "all"):
            out.append({
                "id": pmid, "pmid": int(pmid), "split": sp, "doc_id": DOC_ID_OFFSET + int(pmid), "question": r["QUESTION"].strip(),
                "contexts": list(r["CONTEXTS"]), "section_labels": list(r.get("LABELS", [])), "long_answer": r.get("LONG_ANSWER", ""),
                "label": r["final_decision"], "meshes": list(r.get("MESHES", [])), "year": r.get("YEAR"),
            })
    return out


def corpus_docs() -> List[Dict[str, Any]]:
    """PubMedQA abstracts in the SciFact corpus schema (doc_id int, abstract = list of sentences). Title is intentionally empty."""
    from src.claim_extractor import split_scientific_sentences

    docs = []
    for r in load_pubmedqa("all"):
        sents = [s for s in split_scientific_sentences(" ".join(r["contexts"])) if s.strip()]
        docs.append({"doc_id": r["doc_id"], "title": "", "abstract": sents, "structured": True, "source": "pubmedqa", "pmid": r["pmid"]})
    return docs


def write_corpus_file(path: Path = CORPUS_FILE) -> int:
    docs = corpus_docs()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return len(docs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help="(re)download PQA-L from GitHub")
    ap.add_argument("--build-corpus", action="store_true", help="write data/corpus/pubmedqa_corpus.jsonl")
    args = ap.parse_args(argv)
    if args.download:
        download(force=True)
    allr = load_pubmedqa("all")
    print(f"PQA-L: {len(allr)} questions (test {len(load_pubmedqa('test'))}, dev {len(load_pubmedqa('dev'))})")
    if args.build_corpus:
        print(f"wrote {write_corpus_file()} abstracts to {CORPUS_FILE}")


if __name__ == "__main__":
    main()
