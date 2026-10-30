# Complete Scratch-to-End Build Guide: Scientific Hallucination Lab
> **Evidence-Aware Metacognitive Self-Evaluation for Hallucination Detection and Mitigation in Scientific Question Answering**

---

## 📌 Table of Contents
1. [Overview & Research Motivation](#1-overview--research-motivation)
2. [Complete System Architecture & Workflow](#2-complete-system-architecture--workflow)
3. [Technology Stack & Core Libraries](#3-technology-stack--core-libraries)
4. [Phase-by-Phase Development Roadmap](#4-phase-by-phase-development-roadmap)
   - [Phase 1: Environment, Dataset Download & Data Audit](#phase-1-environment-dataset-download--data-audit)
   - [Phase 2: Scientific Claim Verifier Benchmarks & NLI Models](#phase-2-scientific-claim-verifier-benchmarks--nli-models)
   - [Phase 3: Gemini API, BM25 Retrieval, Risk Scoring, UI & Experiments](#phase-3-gemini-api-bm25-retrieval-risk-scoring-ui--experiments)
5. [Algorithms & Mathematical Formulations](#5-algorithms--mathematical-formulations)
   - [Algorithm 1: BM25 Okapi for Evidence Retrieval](#algorithm-1-bm25-okapi-for-evidence-retrieval)
   - [Algorithm 2: TF-IDF + Logistic Regression Baseline](#algorithm-2-tf-idf--logistic-regression-baseline)
   - [Algorithm 3: Cross-Encoder DeBERTa-v3 Natural Language Inference](#algorithm-3-cross-encoder-deberta-v3-natural-language-inference)
   - [Algorithm 4: Scientific Sentence Tokenization & Abbreviation Protection](#algorithm-4-scientific-sentence-tokenization--abbreviation-protection)
   - [Algorithm 5: Metacognitive Self-Evaluation Audit](#algorithm-5-metacognitive-self-evaluation-audit)
   - [Algorithm 6: Composite Hallucination Risk Scoring Formulation](#algorithm-6-composite-hallucination-risk-scoring-formulation)
   - [Algorithm 7: Evidence-Guided Answer Revision & Re-Verification Loop](#algorithm-7-evidence-guided-answer-revision--re-verification-loop)
6. [Module-by-Module Codebase Breakdown](#6-module-by-module-codebase-breakdown)
7. [Experimental Results & Comparative Benchmarks](#7-experimental-results--comparative-benchmarks)
8. [Reproducibility & Execution Commands](#8-reproducibility--execution-commands)

---

## 1. Overview & Research Motivation

Large Language Models (LLMs) such as Gemini, GPT-4, and Claude frequently generate **hallucinations** in specialized domains like biomedical science and medicine. These errors take subtle forms:
- Inverting the direction of experimental results (e.g., claiming a drug *promotes* tumor growth when evidence proves it *inhibits* it).
- Fabricating citations or mechanism links.
- Over-generalizing in vitro findings to clinical human trials without evidence.

### The Solution: A Multi-Stage Verification & Mitigation Framework
This project builds an end-to-end research lab and pipeline that:
1. Deconstructs LLM-generated scientific answers into **atomic factual claims**.
2. Retrieves peer-reviewed scientific abstracts from the official **SciFact** corpus (5,183 peer-reviewed biomedical abstracts) using **BM25**.
3. Verifies each claim independently using a **Cross-Encoder NLI model** (`cross-encoder/nli-deberta-v3-xsmall`) and a calibrated **TF-IDF + Logistic Regression baseline**.
4. Conducts an LLM **metacognitive self-audit** to gauge epistemic uncertainty and internal consistency.
5. Applies an **interpretable risk-scoring policy** that differentiates between **contradicted**, **unsupported**, **supported**, and **out-of-domain (insufficient evidence)** claims.
6. Automatically **revises** and **re-verifies** the answer strictly using the retrieved evidence.
7. Displays the complete interactive audit trail in a **Streamlit Web Application**.

---

## 2. Complete System Architecture & Workflow

The system operates across an **11-step verifiable pipeline**:

```mermaid
flowchart TD
    A["User Scientific Question"] --> B["Step 1: Answer Generation (Gemini API)"]
    B --> C["Step 2: A
    tomic Claim Decomposition (Regex + LLM)"]
    C --> D["Step 3: Evidence Retrieval (BM25 over 5,183 SciFact Abstracts)"]
    D --> E["Step 4: Sentence Rationale Extraction"]
    E --> F["Step 5: Metacognitive Self-Evaluation (LLM Audit)"]
    E --> G["Step 6: Independent Claim Verification (NLI DeBERTa-v3)"]
    F --> H["Step 7: Composite Risk Scoring Policy"]
    G --> H
    H --> I{"Risk > Threshold or Contradicted?"}
    I -- "Yes" --> J["Step 8: Evidence-Guided Answer Revision"]
    J --> K["Step 9: Re-extract Atomic Claims"]
    K --> L["Step 10: Re-retrieve & Re-verify Revised Claims"]
    L --> M["Step 11: Final Verified Answer & UI Report"]
    I -- "No" --> M
```

---

## 3. Technology Stack & Core Libraries

| Category | Tools & Libraries | Exact Role in Project |
|---|---|---|
| **Programming Language** | `Python 3.11` | Primary language chosen for performance and library stability |
| **LLM Provider & SDK** | `google-genai` | Official Google GenAI SDK for Gemini API answer generation, self-review, and revision |
| **Information Retrieval** | `rank-bm25` | Okapi BM25 ranking algorithm indexed over 5,183 abstracts |
| **Machine Learning** | `scikit-learn`, `joblib`, `numpy` | TF-IDF Vectorization, Logistic Regression, 5-fold cross-validation, model persistence |
| **Deep Learning & NLI** | `torch`, `transformers`, `sentence-transformers` | Cross-Encoder NLI (`cross-encoder/nli-deberta-v3-xsmall`, 70.8M parameters) |
| **Environment & Config** | `python-dotenv`, `pathlib` | Secure credential loading and OS-agnostic path management |
| **Frontend Web UI** | `streamlit` | Interactive web dashboard with custom CSS, side-by-side comparison, and evidence inspection |
| **Automated Testing** | `pytest` | 39 automated unit, integration, and contract tests |
| **Evaluation Metrics** | `scikit-learn.metrics` | Macro-F1, Precision, Recall, Confusion Matrix, MRR (Mean Reciprocal Rank), Recall@k |

---

## 4. Phase-by-Phase Development Roadmap

### Phase 1: Environment, Dataset Download & Data Audit
- **Objective:** Fresh setup, streaming download of official SciFact tarball from AWS S3, MD5 hash validation, and strict schema validation.
- **Dataset Details:**
  - Official Source: Allen Institute for AI (Wadden et al., EMNLP 2020)
  - Raw Tarball URL: `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`
  - Tarball Checksum (MD5): `cb7da4d8609e30f2c7483b61aa447f7e` (3.11 MB)
  - Corpus size: **5,183 scientific abstracts** (`corpus.jsonl`)
  - Train claims: **809 claims** (`claims_train.jsonl`)
  - Dev claims: **300 claims** (`claims_dev.jsonl`)
  - Test claims: **300 claims** (`claims_test.jsonl`)
  - 5 official cross-validation folds (`data/splits/fold_1` to `fold_5`).
- **Validation Gates:**
  - Guaranteed zero partition leakage across train/dev/test splits.
  - Verified referential integrity: all evidence document IDs referenced in claims exist in the corpus.
  - Generated audit report: `reports/data_audit/audit_report.md`.

### Phase 2: Scientific Claim Verifier Benchmarks & NLI Models
- **Objective:** Build two distinct claim verifiers (lightweight baseline vs. deep pretrained NLI) and evaluate them on 452 dev claim-evidence pairs.
- **Baseline Verifier:**
  - Features: Word-level TF-IDF (n-grams 1-2, sublinear term frequency).
  - Classifier: Logistic Regression with balanced class weights (`C=5.0`, `solver='lbfgs'`).
  - Macro-F1: `0.5510`, Latency: `~0.7 ms/pair`.
- **Pretrained NLI Verifier:**
  - Architecture: Cross-Encoder based on DeBERTa-v3 (`cross-encoder/nli-deberta-v3-xsmall`).
  - Parameters: 70.8 Million.
  - Input: Concatenated `[CLS] Premise (Evidence) [SEP] Hypothesis (Claim) [SEP]`.
  - Output: 3-class logits mapped to `SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`.
  - Macro-F1: `0.5227`, Accuracy: `51.33%`.
  - **Key Breakthrough:** Contradiction detection (`REFUTES`) F1 jumped from **0.2049** (Baseline) to **0.6360** (NLI Verifier) — **over 3x higher**. Support precision reached **94.03%**.
- **Inference Contract:** Created a unified interface `verify_claim(claim, evidence, model_name="auto")` with graceful fallback to the baseline if PyTorch/NLI is unavailable.

### Phase 3: Gemini API, BM25 Retrieval, Risk Scoring, UI & Experiments
- **Objective:** Integrate Gemini API, BM25 retrieval over all 5,183 abstracts, claim decomposition, metacognitive self-evaluation, composite risk scoring, automated revision, and Streamlit UI.
- **Retrieval Performance on Gold Evidence:**
  - Recall@1: `0.5100` (51.00%)
  - Recall@3: `0.6533` (65.33%)
  - Recall@5: `0.7133` (71.33%)
  - MRR (Mean Reciprocal Rank): `0.5861`
- **End-to-End Experimental Findings (Comparative Benchmarks):**
  - **Baseline A (Raw Generation):** Factual Error Rate = **33.33%**, Unsupported Claims = **40.00%**.
  - **Baseline B (Raw + Metacognitive Review):** Error Rate = **33.33%**, Unsupported Claims = **26.67%**.
  - **Proposed Method D (Full Verification & Mitigation Pipeline):** Error Rate = **13.33%** (60% relative reduction), Unsupported Claims = **0.00%**, Correction Success Rate = **33.33%**.

---

## 5. Algorithms & Mathematical Formulations

### Algorithm 1: BM25 Okapi for Evidence Retrieval
BM25 (Best Matching 25) calculates the relevance score of a scientific claim $Q$ (containing query tokens $q_1, q_2, \dots, q_n$) relative to an abstract document $D$ from corpus $C$:

$$\text{Score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where:
- $f(q_i, D)$ is the term frequency of token $q_i$ in document $D$.
- $|D|$ is the length of document $D$ in words, and $\text{avgdl}$ is the average document length across all 5,183 abstracts.
- $k_1 = 1.5$ regulates term frequency saturation.
- $b = 0.75$ controls document length normalization.
- $\text{IDF}(q_i)$ is the Inverse Document Frequency:
  $$\text{IDF}(q_i) = \ln \left( \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1 \right)$$
  where $N = 5183$ and $n(q_i)$ is the number of abstracts containing $q_i$.

**Sentence-Level Rationale Scoring:** Once top-$k$ abstracts are retrieved, each individual sentence $S_j \in D$ is scored using token overlap:
$$\text{Score}_{\text{sentence}}(S_j, Q) = \frac{|T(S_j) \cap T(Q)|}{|T(Q)|} + \lambda \cdot \text{Jaccard}(S_j, Q)$$
The highest scoring sentences are supplied as the exact rationale passage.

---

### Algorithm 2: TF-IDF + Logistic Regression Baseline
For any (claim, evidence) pair, a joint textual representation is formed:
$$X = \text{TF-IDF}(\text{claim} \parallel \text{evidence})$$
- Sublinear TF scaling: $\text{tf}' = 1 + \ln(\text{tf})$ if $\text{tf} > 0$, else $0$.
- N-gram range: Unigrams and Bigrams $(1, 2)$.
- Maximum vocabulary: 10,000 features.

Multinomial Logistic Regression minimizes the $L_2$-regularized cross-entropy loss:
$$\min_{W, b} \left[ \frac{1}{2} \|W\|_F^2 + C \sum_{i=1}^M \ell\left(y_i, \text{softmax}(W X_i + b)\right) \right]$$
with $C=5.0$ and class-weight balancing:
$$w_c = \frac{M}{K \cdot M_c}$$
where $M$ is total training pairs, $K=3$ classes, and $M_c$ is frequency of class $c$.

---

### Algorithm 3: Cross-Encoder DeBERTa-v3 Natural Language Inference
Unlike bi-encoders (which encode premise and hypothesis independently), the Cross-Encoder feeds both texts simultaneously into DeBERTa-v3 with full cross-attention:

$$\text{Input Sequence} = [\text{CLS}] \circ \text{Premise} \circ [\text{SEP}] \circ \text{Hypothesis} \circ [\text{SEP}]$$

The representation of the $[\text{CLS}]$ token is passed through a classification head:
$$\mathbf{z} = W \cdot \mathbf{h}_{[\text{CLS}]} + \mathbf{b} \in \mathbb{R}^3$$
$$\mathbf{p} = \text{softmax}(\mathbf{z}) = \left[ p_{\text{contradiction}}, p_{\text{neutral}}, p_{\text{entailment}} \right]$$

**Label Mapping Schema:**
$$\text{Verdict} = \begin{cases} 
\text{SUPPORTS}, & \text{argmax}(\mathbf{p}) = \text{entailment} \\
\text{REFUTES}, & \text{argmax}(\mathbf{p}) = \text{contradiction} \\
\text{NOT\_ENOUGH\_INFO}, & \text{argmax}(\mathbf{p}) = \text{neutral}
\end{cases}$$

---

### Algorithm 4: Scientific Sentence Tokenization & Abbreviation Protection
Standard sentence splitters break scientific text inappropriately at decimal values (`p = 0.05`), genus names (`E. coli`), or citations (`Smith et al.`). We implemented a regex-based tokenizer that masks protected patterns before splitting:

1. **Masking:**
   - Latin phrases & abbreviations: `et al.`, `e.g.`, `i.e.`, `vs.`, `Fig.`, `Ref.` $\to$ `__LATIN_ABBR_k__`
   - Scientific citations & initials: `[A-Z]\.` $\to$ `__INIT_k__`
   - Numeric decimals: `\d+\.\d+` $\to$ `__DECIMAL_k__`
2. **Boundary Splitting:** Split on `(?<=[.!?])\s+(?=[A-Z0-9])`.
3. **Unmasking:** Restore original tokens.
4. **Filtering:** Strip non-factual headers, rhetorical questions, and conversational boilerplate.

---

### Algorithm 5: Metacognitive Self-Evaluation Audit
Before verification, the model performs an epistemic self-audit using structured JSON output prompting. The prompt instructs the LLM to act as an adversarial scientific peer reviewer evaluating:
1. `unsupported_claims`: Claims asserted without empirical evidence.
2. `contradictory_statements`: Internal logical contradictions.
3. `hedging_and_uncertainty`: Detection of unwarranted overconfidence.
4. `epistemic_confidence`: Rated from 0.0 to 1.0.

---

### Algorithm 6: Composite Hallucination Risk Scoring Formulation
Let an answer contain $N$ atomic claims $c_1, c_2, \dots, c_N$. Each claim is assigned a risk weight $w(c_i)$ based on verifier verdict and retrieval status:

$$w(c_i) = \begin{cases}
1.00 & \text{if Verdict}(c_i) = \text{REFUTES} \land \text{Conf} \ge 0.45 \quad \text{(Direct Contradiction)} \\
0.60 & \text{if Evidence Retrieved, but Verdict} \ne \text{SUPPORTS} \quad \text{(Unsupported Claim)} \\
0.35 & \text{if Retrieval Status} = \text{INSUFFICIENT\_EVIDENCE} \quad \text{(Domain Coverage Gap)} \\
0.00 & \text{if Verdict}(c_i) = \text{SUPPORTS} \land \text{Conf} \ge 0.50 \quad \text{(Corroborated Fact)}
\end{cases}$$

The base claim risk is the average across all claims:
$$R_{\text{claims}} = \frac{1}{N} \sum_{i=1}^N w(c_i)$$

The metacognitive penalty $\Delta_{\text{meta}}$ is added if internal uncertainty or errors were flagged:
$$\Delta_{\text{meta}} = 0.15 \times \mathbb{I}(\text{Metacognitive Review Flagged Contradiction or Unsupported Statements})$$

The composite risk score is:
$$R_{\text{composite}} = \min\left(1.0, R_{\text{claims}} + \Delta_{\text{meta}}\right)$$

**Qualitative Risk Tiering & Action Policy:**
- $R_{\text{composite}} \le 0.25 \implies$ **LOW RISK** $\to$ `ACCEPT`
- $0.25 < R_{\text{composite}} \le 0.55 \implies$ **MODERATE RISK** $\to$ `REVISE`
- $R_{\text{composite}} > 0.55 \implies$ **HIGH RISK** $\to$ `REVISE` or `ABSTAIN`
- If $>70\%$ claims have no retrieval matches $\implies$ **UNVERIFIABLE** (Corpus limitation)

---

### Algorithm 7: Evidence-Guided Answer Revision & Re-Verification Loop
When $R_{\text{composite}} > 0.25$ or any claim is `REFUTES`:
1. Generate an explicit revision prompt pairing the original answer, the contradicted/unsupported claims, and the exact retrieved scientific evidence passages.
2. Instruct the LLM to rewrite the answer **strictly supported by the provided evidence** and explicitly retract contradicted statements.
3. The revised answer is fed back through Steps 2-6 (claims re-extracted and re-verified).
4. Revisions are strictly bounded to `max_revisions = 1` to prevent latency and credit loops.

---

## 6. Module-by-Module Codebase Breakdown

```
scientific-hallucination-lab/
├── app.py                      # Interactive Streamlit Web Application
├── src/
│   ├── config.py               # Paths, SciFact S3 URLs, hashes, labels, and schemas
│   ├── dataset_downloader.py   # Resilient HTTP streaming downloader with MD5 verification
│   ├── data_validation.py      # Referential integrity, schema, and leakage validator
│   ├── preprocessing.py         # Normalization, label alignment, pair construction
│   ├── data_splitting.py       # Cross-validation fold loaders & split isolation checks
│   ├── train_baseline.py       # TF-IDF + Logistic Regression training & tuning
│   ├── train_verifier.py       # Cross-Encoder DeBERTa-v3 evaluation & inference engine
│   ├── evaluate_verifier.py    # Comparative benchmarking & confusion matrix reporting
│   ├── answer_generator.py     # Gemini client manager, response schemas, and answer revision
│   ├── claim_extractor.py      # Regex & LLM-based scientific claim decomposition
│   ├── evidence_retriever.py   # BM25 indexing over 5,183 abstracts & sentence extraction
│   ├── evidence_verifier.py    # Unified verify_claim() API with automatic fallback
│   ├── metacognitive_review.py # Model-based self-audit & epistemic review
│   ├── risk_scoring.py         # Composite risk scoring formulas & policy decision logic
│   └── pipeline.py             # 11-step end-to-end orchestration pipeline
├── experiments/
│   ├── run_experiments.py      # Automated 4-system comparative benchmarks & ablations
│   └── results/                # Machine-readable experiment outcomes (JSON)
├── reports/
│   ├── data_audit/             # Full audit of 5,183 abstracts & 1,409 claims
│   └── evaluation/             # Model comparison reports & academic drafts
└── tests/
    ├── test_download.py        # Tests download stream, mock server, and MD5 hashes
    ├── test_data_validation.py # Tests corrupted JSONL, duplicate IDs, broken doc refs
    ├── test_splits.py          # Tests partition isolation & 5-fold CV integrity
    ├── test_verifier.py        # Tests model round-trip, empty inputs, label mapping
    └── test_pipeline.py        # Tests full pipeline, mock mode, risk boundaries, UI
```

---

## 7. Experimental Results & Comparative Benchmarks

### Verifier Benchmark (452 SciFact Dev Pairs)

| Metric | TF-IDF Baseline | Cross-Encoder NLI (DeBERTa-v3) | Delta / Gain |
|---|---|---|---|
| **Macro-F1** | 0.5510 | 0.5227 | -0.0283 |
| **Accuracy** | 54.42% | 51.33% | -3.09% |
| **`REFUTES` F1 (Contradiction)** | **0.2049** | **0.6360** | **+0.4311 (+210% relative)** |
| **`SUPPORTS` Precision** | **53.73%** | **94.03%** | **+40.30%** |
| **Inference Latency** | **0.7 ms** | **344 ms** | Baseline is 490x faster |

*Key Takeaway:* TF-IDF fails on contradiction because scientific claims and their refutations use the same domain vocabulary. The Cross-Encoder captures relational syntax and negations, achieving high-precision contradiction detection.

### End-to-End System Benchmark (Research Questions Evaluation)

| System Evaluation Paradigm | Factual Error Rate | Correction Success | Unsupported Claims Left | Latency |
|---|---|---|---|---|
| **Baseline A: Raw LLM Answer** | 33.33% | 0.0% | 40.00% | 1.65s |
| **Baseline B: LLM + Metacognitive Review** | 33.33% | 0.0% | 26.67% | 2.86s |
| **Baseline C: Retrieval + Verifier Only** | N/A | N/A | N/A | 6.61s |
| **Proposed Method D: Full Pipeline** | **13.33%** | **33.33%** | **0.00%** | **7.00s** |

---

## 8. Reproducibility & Execution Commands

### 1. Environment Setup
```powershell
cd scientific-hallucination-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Dataset Download & Verification
```powershell
python -m src.dataset_downloader
python -m src.data_validation
```

### 3. Preprocess Splits & Train Baseline
```powershell
python -m src.preprocessing
python -m src.data_splitting
python -m src.train_baseline
python -m src.train_verifier
python -m src.evaluate_verifier
```

### 4. Run Automated Test Suite (39 Tests)
```powershell
pytest -v
```

### 5. Run Full Research Experiment Benchmarks
```powershell
python experiments/run_experiments.py
```

### 6. Launch the Interactive Streamlit UI
```powershell
streamlit run app.py
```

