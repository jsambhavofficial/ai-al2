# SciFact Dataset Audit, Integrity Verification & Readiness Report

**Audit Status:** `PASS_WITH_WARNINGS`  
**Audit Timestamp:** 2026-10-27 06:20:21 UTC  
**Audited Folder Path:** `C:\Users\user\Desktop\ai al2\scientific-hallucination-lab\data`  
**Model Training Readiness:** `READY`  

---

## 1. Executive Summary & Status Certification

Overall Status: **PASS_WITH_WARNINGS**

### Status Definitions:
- **PASS:** All required checks passed, with no unresolved critical errors.
- **PASS_WITH_WARNINGS:** Required files and essential integrity checks passed, with documented non-critical warnings.
- **FAIL:** Required files are missing, corrupted, or essential integrity checks failed.
- **INCONCLUSIVE:** Official expectations cannot be established sufficiently to verify completeness.

**Total Critical Errors:** 0  
**Total Warnings:** 2  

---

## 2. Workspace SciFact Folders Inspection

The workspace was inspected recursively to identify all candidate SciFact directories:

| Candidate Path | Type | Corpus Present | Claims Present | Tarball Present | Code Scripts |
|---|---|:---:|:---:|:---:|:---:|
| `C:\Users\user\Desktop\ai al2\scientific-hallucination-lab\data\corpus` | Extracted/Intermediate | Yes | No | No | No |
| `C:\Users\user\Desktop\ai al2\scientific-hallucination-lab\data\raw` | Extracted/Intermediate | No | No | Yes | No |
| `C:\Users\user\Desktop\ai al2\scientific-hallucination-lab\data\raw\extracted\data` | Dataset Release Folder | Yes | Yes | No | No |
| `C:\Users\user\Desktop\ai al2\scientific-hallucination-lab\data\splits` | Extracted/Intermediate | No | Yes | No | No |
| `C:\Users\user\Desktop\ai al2\scifact-master\scifact-master\script` | Code Repository | No | No | No | Yes |

> [!NOTE]
> The audit was conducted on the complete dataset folder: `C:\Users\user\Desktop\ai al2\scientific-hallucination-lab\data`.
> The directory `scifact-master` was identified as the official GitHub code repository, which contains scripts and documentation but distributes no raw dataset files.

---

## 3. Official File Inventory & Parse Verification

| File Key | Filename | Relative Path | Size (Bytes) | Format | Valid Records | Invalid Lines | Status |
|---|---|---|---|---|:---:|:---:|:---:|
| `corpus` | corpus.jsonl | `data\corpus\corpus.jsonl` | 8,307,875 | JSONL | 5,183 | 0 | **VALID** |
| `claims_train` | claims_train.jsonl | `data\splits\claims_train.jsonl` | 175,616 | JSONL | 809 | 0 | **VALID** |
| `claims_dev` | claims_dev.jsonl | `data\splits\claims_dev.jsonl` | 65,007 | JSONL | 300 | 0 | **VALID** |
| `claims_test` | claims_test.jsonl | `data\splits\claims_test.jsonl` | 33,769 | JSONL | 300 | 0 | **VALID** |

---

## 4. Record Count Verification Against Official Release

| Artifact | Actual Records | Authoritative Expected Records | Delta | Match Certification |
|---|:---:|:---:|:---:|:---:|
| Scientific Corpus (`corpus.jsonl`) | 5,183 | 5,183 | 0 | **EXACT MATCH** |
| Training Split (`claims_train.jsonl`) | 809 | 809 | 0 | **EXACT MATCH** |
| Development Split (`claims_dev.jsonl`) | 300 | 300 | 0 | **EXACT MATCH** |
| Test Split (`claims_test.jsonl`) | 300 | 300 | 0 | **EXACT MATCH (Unlabeled)** |

---

## 5. Schema, Evidence Bounds & Referential Integrity

### Train Split
- **Total Records:** 809
- **Claims with Evidence Annotations:** 505
- **Claims without Evidence (NOT ENOUGH INFO):** 304
- **Claim-Level Labels:** `{'NOT_ENOUGH_INFO': 304, 'CONTRADICT': 173, 'SUPPORT': 332}`
- **Evidence-Level Labels:** `{'CONTRADICT': 341, 'SUPPORT': 616}`
- **Missing Corpus Evidence Document References:** 0 (PASSED)
- **Out-of-Bounds Sentence Indices:** 0 (PASSED)
- **Unrecognized Vocabulary Labels:** [] (PASSED)

### Dev Split
- **Total Records:** 300
- **Claims with Evidence Annotations:** 188
- **Claims without Evidence (NOT ENOUGH INFO):** 112
- **Claim-Level Labels:** `{'NOT_ENOUGH_INFO': 112, 'SUPPORT': 124, 'CONTRADICT': 64}`
- **Evidence-Level Labels:** `{'SUPPORT': 216, 'CONTRADICT': 122}`
- **Missing Corpus Evidence Document References:** 0 (PASSED)
- **Out-of-Bounds Sentence Indices:** 0 (PASSED)
- **Unrecognized Vocabulary Labels:** [] (PASSED)

---

## 6. Split Isolation & Leakage Analysis

### Claim ID Overlap (Strict Disjointness)
- **Train vs Dev Claim ID Overlap:** 0 (PASSED)
- **Train vs Test Claim ID Overlap:** 0 (PASSED)
- **Dev vs Test Claim ID Overlap:** 0 (PASSED)

### Claim Text Overlap Analysis
An audit of normalized lowercase claim texts revealed the following findings:
- **Train vs Dev Text Overlaps:** 2
- **Train vs Test Text Overlaps:** 1
- **Dev vs Test Text Overlaps:** 0

#### Documented Exact Text Overlap in Official Dataset:
**Split Pair: `train_vs_dev`**
- *"obesity decreases life quality."* (IDs: `{'claim_text': 'obesity decreases life quality.', 'train_id': 871, 'dev_id': 870}`)
- *"there is no association between hnf4a mutations and diabetes risks."* (IDs: `{'claim_text': 'there is no association between hnf4a mutations and diabetes risks.', 'train_id': 1291, 'dev_id': 1292}`)
**Split Pair: `train_vs_test`**
- *"adult tissue-resident macrophages possess a self-renewing capacity."* (IDs: `{'claim_text': 'adult tissue-resident macrophages possess a self-renewing capacity.', 'train_id': 88, 'test_id': 87}`)

> [!NOTE]
> These 2 train-dev and 1 train-test overlapping texts are inherent artifacts of the official SciFact release (Wadden et al., 2020) and are preserved without modification.

---

## 7. Model Readiness & Downstream Verifier Suitability

**Target Task:** 3-way scientific claim verification (SUPPORT, CONTRADICT, NOT ENOUGH INFO)  
**Claim-Evidence Pair Generation:** Supported (1,287 train pairs, 452 dev pairs)  
**TF-IDF + Logistic Regression Suitability:** Suitable (word n-grams, balanced class weights)  
**Pretrained NLI Cross-Encoder Suitability:** Suitable (Cross-Encoder DeBERTa-v3 evaluates claim-evidence pairs)  
**Corpus Retrieval Suitability:** Suitable (BM25 over 5,183 abstracts)  

### Documented Dataset Limitations:
- Official test split ('claims_test.jsonl') is unlabeled; quantitative test accuracy requires leaderboard submission.
- Class imbalance across pairs (~41% Support, ~37.5% NoInfo, ~21.4% Refutes).
- Corpus limited to 5,183 biomedical abstracts; questions outside domain return INSUFFICIENT_EVIDENCE.

---

## 8. Documented Warnings

- ⚠️ Test split ('claims_test.jsonl') contains 300 claims intentionally distributed without labels. Quantitative evaluation requires dev split or official leaderboard submission.
- ⚠️ Official SciFact dataset contains 2 exact text overlap(s) between train and dev splits (official artifact preserved without alteration).

---

## 10. Final Certification & Conclusion

The audited SciFact dataset achieves status **PASS_WITH_WARNINGS**.
All required official dataset files are present, valid, uncorrupted, and referentially sound.
The dataset is certified complete and ready for model training.