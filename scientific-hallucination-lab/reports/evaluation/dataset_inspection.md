# SciFact Pre-Training Dataset Inspection Report

**Generated (UTC):** 2026-10-27  
**Evaluation Target:** Scientific Claim Verification Dataset (SciFact)  
**Publication Reference:** *Fact or Fiction: Verifying Scientific Claims* (Wadden et al., EMNLP 2020)

---

## 1. Split Distribution and Sample Counts

| Metric | Training Split (`claims_train.jsonl`) | Development Split (`claims_dev.jsonl`) |
|---|---|---|
| **Total Claims** | **809** | **300** |
| **Claims with Evidence** | 505 (62.42%) | 188 (62.67%) |
| **Claims with Insufficient Evidence (NOINFO)** | 304 (37.58%) | 112 (37.33%) |
| **SUPPORTS Claims** | 332 (41.04%) | 124 (41.33%) |
| **REFUTES Claims** | 173 (21.38%) | 64 (21.33%) |
| **Multi-Document Claims (>1 cited doc with evidence)** | 37 (4.57%) | 10 (3.33%) |
| **Multi-Evidence Set Claims (>1 rationale set)** | 255 (31.52%) | 83 (27.67%) |
| **Total Evidence Instances Annotated** | 957 (`SUPPORT`: 616, `CONTRADICT`: 341) | 338 (`SUPPORT`: 216, `CONTRADICT`: 122) |
| **Average Sentences per Rationale** | 1.07 sentences (min: 1, max: 4) | 1.08 sentences (min: 1, max: 3) |

---

## 2. Evidence Availability & Complexity

1. **Evidence Sparsity:** In both splits, approximately **37.5%** of claims have no supporting or refuting rationale in the cited abstracts (`NOT_ENOUGH_INFO`). Downstream verifiers must handle the insufficient-evidence scenario explicitly rather than forcing binary verdicts.
2. **Multi-Document Rationale:** While most claims (>95%) are supported or contradicted by evidence within a single abstract, 37 claims in train (4.57%) and 10 in dev (3.33%) require combining evidence from multiple distinct documents.
3. **Rationale Conciseness:** Scientific evidence rationales in SciFact are concise: the mean number of sentences per rationale is **1.07**, with 89% consisting of exactly 1 sentence, and rarely more than 2 sentences.

---

## 3. Label Imbalance Analysis

Class proportions between Train and Development splits are aligned:
- **`SUPPORTS`**: ~41.0% in Train vs ~41.3% in Dev
- **`NOT_ENOUGH_INFO`**: ~37.6% in Train vs ~37.3% in Dev
- **`REFUTES`**: ~21.4% in Train vs ~21.3% in Dev

**Imbalance Assessment:** The dataset has mild label imbalance, where `REFUTES` is the minority class (~21.4%). Both baseline and neural models should utilize class weighting (`class_weight='balanced'`) or stratified batching to ensure high recall on refuting evidence, which is essential for catching hallucinations.

---

## 4. Leakage & Split Isolation Verification

- **Claim ID Overlap:** Exactly **0** shared IDs between train, dev, and test.
- **Corpus Integrity:** All 5,183 scientific abstracts are verified. 0 broken document references.
- **Documented Cross-Split Text Overlap:**
  - 2 normalized claim texts in Train are duplicated in Dev (`id: 1291/1292` and `id: 871/870`).
  - 1 normalized claim text in Train is duplicated in Test (`id: 88/87`).
  - As established in Phase 1, official benchmark partitions are preserved without modification.
