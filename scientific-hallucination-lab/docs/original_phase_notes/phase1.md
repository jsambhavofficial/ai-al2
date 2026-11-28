# MASTER PROJECT PROMPT
## Scientific Hallucination Detection and Mitigation — Fresh Implementation

### Project title
**Evidence-Aware Metacognitive Self-Evaluation for Hallucination Detection and Mitigation in Scientific Question Answering**

### Overall objective

Build a complete, reproducible research project from scratch. Use the SciFact scientific claim verification dataset to train and evaluate a lightweight claim verifier, integrate Gemini API for answer generation and metacognitive self-evaluation, retrieve scientific evidence, identify unsupported claims, revise answers when justified, and display the results in a minimal Streamlit UI.

The implementation must be robust, tested, documented, and suitable for academic experiments.

### Mandatory rules for every phase

1. Work in a new project directory. Do not depend on any previous prototype or existing model files.
2. Inspect the environment and available disk space/RAM before downloading large dependencies or models.
3. Do not fabricate dataset records, model results, citations, evaluation scores, or test outcomes.
4. Never silently truncate a dataset, download only a sample, or use a small subset while claiming the full dataset was downloaded.
5. Download the complete official SciFact release required by the project, including all available claim splits, the scientific abstract corpus, and associated metadata or annotations.
6. Verify the downloaded data against official manifests, file sizes, checksums, record counts, schemas, and source documentation wherever available. If an official checksum or expected count is unavailable, state that explicitly and perform independent consistency checks.
7. Keep official training, validation/development, and test data separate. Never train on validation/test examples or use test performance to tune the model.
8. Preserve the original dataset files unchanged. Processed data must be stored separately.
9. Never commit API keys, `.env` files, credentials, or private data.
10. Never claim that all bugs have been eliminated. Run the relevant tests, fix failures, and report any remaining limitations.
11. Do not claim the proposed method is superior until experiments establish that result.
12. Execute one phase at a time. Finish the current phase, provide a report, and wait for approval before beginning the next phase.

---

# PHASE 1 — Fresh Setup, Full Dataset Download and Verification

## Objective

Create a clean project, establish a reproducible Python environment, download the complete official SciFact data, and verify its integrity before starting model training.

## 1. Inspect the environment

- Detect the operating system and Python version.
- Check available disk space and available RAM.
- Recommend a compatible Python version, preferably Python 3.11 unless project dependencies require otherwise.
- Create and activate a virtual environment.
- Avoid installing unnecessary large packages.
- Explain every setup command and provide platform-specific instructions for Windows PowerShell and macOS/Linux where needed.

## 2. Create this project structure

```text
scientific-hallucination-lab/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── pyproject.toml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── corpus/
│   ├── manifests/
│   └── splits/
├── models/
│   ├── baseline/
│   └── verifier/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset_downloader.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── data_splitting.py
│   ├── train_baseline.py
│   ├── train_verifier.py
│   ├── evaluate_verifier.py
│   ├── answer_generator.py
│   ├── claim_extractor.py
│   ├── evidence_retriever.py
│   ├── evidence_verifier.py
│   ├── metacognitive_review.py
│   ├── risk_scoring.py
│   └── pipeline.py
├── experiments/
│   ├── configs/
│   └── results/
├── reports/
│   ├── data_audit/
│   └── evaluation/
├── tests/
│   ├── test_download.py
│   ├── test_data_validation.py
│   ├── test_splits.py
│   ├── test_verifier.py
│   └── test_pipeline.py
└── app.py
```

Additional files may be added when justified. Keep modules small and responsibilities clearly separated.

## 3. Download the complete official SciFact dataset

Use the official SciFact repository and/or its official Hugging Face dataset page as the source of truth.

Sources:
- https://github.com/allenai/scifact
- https://huggingface.co/datasets/allenai/scifact

Download all available official claim files and the complete scientific abstract corpus required by the release, including training, development/validation, and test data where available.

Requirements:

- Prefer official release files rather than creating synthetic substitutes.
- Record the exact source URL, download timestamp, release or revision identifier, file size, record count, and checksum when possible.
- Use streaming downloads to temporary files, then atomically rename successfully downloaded files.
- Implement retry with exponential backoff for transient network failures.
- Support resuming or safely retrying interrupted downloads.
- Never overwrite valid existing data without checking its integrity.
- Do not silently skip failed files.
- Do not use a small sample to substitute for the full corpus.
- If the official source is unavailable, report the error and wait or suggest a documented alternative source. Do not silently switch to an unofficial or incomplete dataset.

Create a manifest that lists every expected and downloaded file and its verification status.

## 4. Verify dataset completeness and integrity

Implement a command such as:

```bash
python -m src.dataset_downloader
python -m src.data_validation
```

The validation process must:

- Parse the official file formats correctly, including JSONL where applicable.
- Count records in every downloaded file.
- Verify required fields, IDs, text values, labels, and evidence references.
- Identify duplicate IDs, duplicate claims, malformed records, missing fields, and broken corpus references.
- Check that annotated evidence references point to existing corpus documents and valid text spans when the schema provides those references.
- Compare downloaded counts and file sizes against official metadata whenever possible.
- Detect overlap or leakage across splits and report it. Do not silently remove examples to make the counts match.
- Preserve official split assignments.
- Distinguish between a missing file, an invalid file, and an official test file whose labels are intentionally withheld.
- Never assume that every official test example has a public ground-truth label.
- Generate a human-readable data audit report and a machine-readable JSON report.

If any required file is incomplete or validation fails, stop downstream training and clearly explain what needs to be fixed.

Do not invent expected record counts. Derive them from the official release or its metadata and document any discrepancy.

## 5. Prepare data without leakage

- Inspect the actual SciFact schema before writing preprocessing logic.
- Preserve original claim IDs and corpus document IDs.
- Map official labels consistently to the verifier's supported classes.
- Handle examples with multiple pieces of evidence correctly.
- Preserve `NOT ENOUGH INFO` cases where available.
- Keep raw data unchanged.
- Use official training and development partitions when available.
- Do not use hidden or unlabeled test data as labeled training data.
- If any split must be created because of a documented dataset limitation, explain why, use a fixed random seed, and prevent leakage.

## 6. Phase 1 tests and deliverables

Run automated tests for downloading, parsing, validation, duplicate detection, label mapping, and split isolation.

Deliver:
- Complete project scaffold.
- Downloaded official dataset and corpus.
- Dataset manifest and data audit report.
- Environment setup instructions.
- Requirements file with compatible, pinned versions where practical.
- Tests and their actual execution results.
- A list of unresolved problems, if any.

Do not start model training until the dataset passes validation.

At the end, stop and provide a concise report showing which files were downloaded, their record counts and integrity status, which tests passed, and any remaining issues. Wait for approval before Phase 2.

---

