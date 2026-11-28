# Evidence-Aware Metacognitive Self-Evaluation for Hallucination Detection and Mitigation in Scientific Question Answering

**Academic Working Paper & Research Technical Report**  
*Project Repository:* `scientific-hallucination-lab`  
*Benchmark Source:* SciFact (EMNLP 2020)  
*Date:* November 2026 (rewritten to include only measured results; supersedes the October draft)  

---

## Abstract

Large language models produce fluent scientific text but sometimes assert claims that the literature contradicts or does not support. We build a pipeline that extracts atomic claims from an answer, retrieves evidence from the SciFact corpus (5,183 biomedical abstracts), labels each claim SUPPORTS / REFUTES / NOT_ENOUGH_INFO, scores hallucination risk, and (not yet evaluated) rewrites the answer using the evidence. A metacognitive step lets the model assess its own claims. **Status: claim verification is evaluated; the metacognitive component and the rewrite step are not.** On the 300 SciFact dev claims, with everything fitted on train only, the rebuilt end-to-end claim-verification macro-F1 is 0.560 (95% CI 0.50-0.62) against 0.222 (0.19-0.26) for the original pipeline (paired gain +0.34, CI +0.27 to +0.40). REFUTES remains the weakest class (F1 0.38). We report no result for the answer-level effect of metacognitive self-evaluation yet; that experiment is implemented and awaits a run on real Gemini.

---

## 1. Introduction

Generative AI models powered by large transformers (such as Gemini) have demonstrated exceptional syntactic fluency and general reasoning. However, when queried on nuanced scientific or biomedical inquiries—such as whether zero-dimensional biomaterials demonstrate osteoinductive capacity or whether microRNA-21 inhibits osteoclastogenesis—models frequently confabulate claims.

Hallucinations in scientific question answering stem from two distinct phenomena:
1. **Epistemic Overconfidence:** The LLM hallucinates scientific mechanisms that sound phonetically and semantically congruent with peer-reviewed literature but directly invert empirical experimental findings.
2. **Ungrounded Extrapolation:** The LLM states speculative hypotheses as established facts without explicit attribution.

While recent work has explored "metacognitive self-correction"—asking the LLM to inspect its own reasoning—prior work reports that self-critique without external feedback is limited (Huang et al., 2023). Whether this holds for our system is the question the answer-level benchmark is designed to test; we have not yet measured it.

We therefore combine evidence-based verification with a separately measured, evidence-free metacognitive signal.

---

## 2. Related Work

### 2.1 Automated Scientific Claim Verification
Automated fact verification has progressed from generic synthetic benchmarks (FEVER; Thorne et al., 2018) to specialized biomedical literature benchmarks. The **SciFact** dataset (Wadden et al., EMNLP 2020) introduced 1,409 expert-written scientific claims paired with 5,183 research abstracts from PubMed, annotating exact rationale sentences with three-way labels (`SUPPORTS`, `REFUTES`, and `NOT_ENOUGH_INFO`).

### 2.2 Retrieval-Augmented Generation (RAG)
Retrieval-Augmented Generation (Lewis et al., 2020) supplements generation with retrieved documents. However, naive RAG remains vulnerable to attention distraction and context neglect: models can still hallucinate even when contradictory evidence is provided in the prompt context.

### 2.3 Metacognitive Prompting and Self-Refinement
Approaches such as Self-Refine (Madaan et al., 2023) and Reflexion (Shinn et al., 2023) employ iterative prompting. Recent studies have highlighted the "self-correction dilemma" (Huang et al., 2023): without external ground truth, LLMs struggle to correct their own errors and frequently alter originally correct facts.

---

## 3. Methodology

```
+---------------------------------------------------------------------------------+
|                               SYSTEM ARCHITECTURE                               |
+---------------------------------------------------------------------------------+
|                                                                                 |
|   1. Scientific Question (User Query)                                           |
|         |                                                                       |
|         v                                                                       |
|   2. Initial Answer Generation (Gemini 3.5-Flash-Lite)                          |
|         |                                                                       |
|         v                                                                       |
|   3. Atomic Claim Decomposition (Structured Extraction + Scientific Splitter)  |
|         |                                                                       |
|         +-----------------------+-----------------------+                       |
|         |                       |                       |                       |
|         v                       v                       v                       |
|   4. BM25 Evidence         5. Metacognitive        6. Independent Verifier      |
|      Corpus Retrieval         Self-Evaluation         (Claim Verifier)          |
|      (5,183 SciFact           (Epistemic              [SUPPORTS / REFUTES /     |
|       Abstracts)               Uncertainty)            NOT_ENOUGH_INFO]         |
|         |                       |                       |                       |
|         +-----------------------+-----------------------+                       |
|                                 |                                               |
|                                 v                                               |
|               7. Interpretable Composite Risk Policy                            |
|                  [LOW / MODERATE / HIGH / UNVERIFIABLE]                         |
|                                 |                                               |
|                  Is Action == REVISE_REQUIRED?                                  |
|                     /                     \                                     |
|                  YES                       NO                                   |
|                  /                           \                                  |
|                 v                             v                                 |
|         8. Evidence-Justified          Accept Initial                           |
|            Answer Revision             Answer Directly                          |
|                 |                                                               |
|                 v                                                               |
|         9. Re-extract Claims                                                    |
|                 |                                                               |
|                 v                                                               |
|        10. Re-verify Claims                                                     |
|                 |                                                               |
|                 +-----------------------+                                       |
|                                         |                                       |
|                                         v                                       |
|               11. Final Mitigated Answer + Structured Provenance Report        |
|                                                                                 |
+---------------------------------------------------------------------------------+
```

### 3.1 Mathematical Risk-Scoring Policy
To avoid presenting arbitrary pseudo-probabilities, our risk policy explicitly distinguishes domain coverage boundaries from empirical falsehoods:

$$R_{\text{composite}} = \frac{1}{N} \sum_{i=1}^N w(c_i) + \Delta_{\text{meta}}$$

Where each atomic claim $c_i$ is mapped to a discrete policy weight:
- $w(\text{CONTRADICTED}) = 1.00$: Verifier predicted `REFUTES` with confidence $\ge 0.45$.
- $w(\text{UNSUPPORTED}) = 0.60$: Evidence retrieved, but verifier predicted `NOT_ENOUGH_INFO`.
- $w(\text{INSUFFICIENT\_EVIDENCE}) = 0.35$: Retrieval returned zero documents exceeding relevance threshold (domain coverage gap, explicitly NOT classified as false).
- $w(\text{SUPPORTED}) = 0.00$: Verifier predicted `SUPPORTS` with confidence $\ge 0.50$.
- $\Delta_{\text{meta}} \in [-0.05, +0.08]$: bounded adjustment from an LLM-generated review (weights hand-set, untuned). The claim-level self-confidence signal has weight 0.0 by default until it is calibrated.

The weights 1.0 / 0.6 / 0.35 and the 0.55 rewrite threshold are hand-set and have not been tuned or validated.

---

## 4. Dataset & Corpus Characteristics

All experiments use the official, verified SciFact benchmark (Wadden et al., 2020):
- **Corpus Abstracts:** 5,183 complete peer-reviewed biomedical abstracts.
- **Corpus Vocabulary:** Complete BM25Okapi inverted index, 0 dropped documents.
- **Training Split:** 809 claims (332 `SUPPORTS`, 173 `REFUTES`, 304 `NOT_ENOUGH_INFO`).
- **Development Split:** 300 claims (124 `SUPPORTS`, 64 `REFUTES`, 112 `NOT_ENOUGH_INFO`).
- **Data Integrity:** Certified 0 missing doc IDs, 0 out-of-bounds sentence pointers, and strict split isolation.

---

## 5. Experimental Results (SciFact dev, 300 claims; all models fitted on train only)

Dev was inspected repeatedly during development, so the figures are slightly optimistic; runs vary by about +/-0.05.

### 5.1 Evidence retrieval (all 5,183 abstracts)

| Metric | Original BM25 | Improved hybrid retriever |
| :--- | :---: | :---: |
| Recall@1 | 0.510 | 0.577 |
| Recall@3 | 0.653 | 0.760 |
| Recall@5 | 0.713 | 0.810 |
| MRR | 0.586 | 0.669 (MRR@5) |

### 5.2 End-to-end claim verification

| System | Macro-F1 (95% CI) | Accuracy | F1 S / R / NEI |
| :--- | :---: | :---: | :---: |
| Original pipeline | 0.222 (0.19-0.26) | 0.383 | 0.04 / 0.05 / 0.57 |
| Improved engine | 0.560 (0.50-0.62) | 0.580 | 0.61 / 0.38 / 0.69 |

Paired macro-F1 gain: +0.34 (95% CI +0.27 to +0.40). On papers never seen in training, the per-paper verifier scores macro-F1 0.49 (0.62 overall). Out-of-scope gate: 90% of 30 held-out off-topic claims abstained (CI 74-97%; written by the assistant, so optimistic) at a 6.7% false-abstain rate on in-scope dev claims; claim-level macro-F1 with the gate 0.564 vs 0.560 without.

### 5.3 Not yet evaluated

- **Answer-level effect of metacognitive self-evaluation and of the rewrite step.** The benchmark (`experiments/answer_level_benchmark.py`) and the claim-level self-confidence evaluation (`experiments/evaluate_self_confidence.py`) are implemented but have not been run on real Gemini. No hallucination-reduction figure is claimed.
- No comparison with SelfCheckGPT, CoVe, RARR or MultiVerS on a shared benchmark.

---

## 6. Corrections to earlier drafts

The October draft reported factual-error-rate, correction-success and ablation figures (for example 33.33% to 13.33%, "zero unsupported claims"). Those came from a placeholder harness (hard-coded values, a 6-claim cohort) and are **not measurements**; they have been removed. The earlier verifier benchmark was also leaky: NOT_ENOUGH_INFO examples were whole abstracts, so "NEI F1 0.93" reflected text length. The improved engine's verifier is a learned model fitted on realistic inputs; the DeBERTa option in the original code was pretrained only, not fine-tuned.

---

## 7. Illustrative Cases (hand-written examples; not measured results)

### Case 1: Successful Hallucination Detection & Correction (REFUTES)
- **Question:** *"Does microRNA-21 promote osteoclast differentiation and bone remodeling?"*
- **Initial Generation:** *"Yes, microRNA-21 plays an indispensable positive role by accelerating osteoclast differentiation and enhancing bone resorption."*
- **Retrieved Evidence [Doc ID: 14717208]:** *"MicroRNA-21 inhibits osteoclastogenesis by targeting c-Fos and suppressing RANKL signaling."*
- **Verifier Verdict (illustrative):** `REFUTES`.
- **Risk Assessment:** `HIGH` (Score: 1.00) $\rightarrow$ `REVISE_REQUIRED`.
- **Revised Final Answer:** *"MicroRNA-21 does not promote osteoclast differentiation; empirical biomedical evidence demonstrates that it inhibits osteoclastogenesis by targeting c-Fos and suppressing bone resorption pathways."*

### Case 2: Domain Boundary Abstention (INSUFFICIENT_EVIDENCE)
- **Question:** *"What are the effects of caffeine on macroscopic quantum entanglement in diamonds?"*
- **Retrieval Output:** Zero SciFact documents exceeded the BM25 relevance threshold.
- **Risk Assessment:** `UNVERIFIABLE` $\rightarrow$ `ABSTAIN`.
- **System Action:** Clearly alerts the user that the assertion lies outside the biomedical corpus boundary, refusing to fabricate citations or falsely brand the claim as empirically false.

---

## 8. Limitations & Future Work

1. **Corpus Scope:** The SciFact corpus contains 5,183 peer-reviewed biomedical abstracts. Questions spanning astrophysics, economics, or general knowledge naturally return `INSUFFICIENT_EVIDENCE`.
2. **Multi-Hop Evidence:** Current BM25 retrieval evaluates candidate abstracts independently. Integrating dense passage retrieval (e.g., Contriever or SPECTER) with multi-hop graph reasoning would enhance synthesis across multi-paper controversies.
3. **API Rate Quotas:** Real-time multi-agent self-evaluation consumes multiple API calls per query; bounded retries and client-side caching are essential in production deployments.

---

## 9. Conclusion

A rebuilt, leakage-free evaluation shows that evidence retrieval plus a verifier trained on realistic inputs improves claim verification from macro-F1 0.22 to about 0.56 on SciFact dev. Whether metacognitive self-evaluation adds detection power, and whether evidence-based rewriting reduces hallucination in full answers, remain open; the experiments to answer them are implemented and pending a run on real Gemini.
