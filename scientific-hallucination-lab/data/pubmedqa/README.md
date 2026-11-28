# PubMedQA data (PQA-L, the 1,000 expert-labelled questions)

Source: https://github.com/pubmedqa/pubmedqa  (files `data/ori_pqal.json` and `data/test_ground_truth.json`).
License: MIT (as stated on the project's GitHub page and Hugging Face dataset card). If you publish results, cite:
Jin, Dhingra, Liu, Cohen, Lu. "PubMedQA: A Dataset for Biomedical Research Question Answering." EMNLP-IJCNLP 2019.

* `ori_pqal.json`: 1,000 questions; each has the abstract split into paragraphs WITHOUT its conclusion (`CONTEXTS`), the conclusion
  (`LONG_ANSWER`) and the expert answer (`final_decision`: yes 552 / no 338 / maybe 110). The keys are PubMed IDs.
* `test_ground_truth.json`: the official 500-question test split (id -> label). The other 500 questions are called "dev" here.
* NOT included: PQA-A (211.3k auto-labelled) and PQA-U (61.2k unlabelled). They are hosted on Google Drive and the auto labels are noisy.

Re-download with `python -m src.pubmedqa --download`. The generated file `data/corpus/pubmedqa_corpus.jsonl` is rebuilt with
`python -m src.pubmedqa --build-corpus`.
