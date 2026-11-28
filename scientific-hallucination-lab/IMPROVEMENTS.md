# Improved Scientific Hallucination Lab: what changed, what was measured, what still needs checking

Everything in the "Measured" sections was produced by scripts in this repository and can be re-run. Everything in
the "Not tested" section was written but **could not be run in the development sandbox** (no internet, no GPU, no
Gemini key). Please verify those parts yourself before presenting them as results.

---------------------------------------------------------------------------------------------------------------------

## 1. Headline results (SciFact dev, 300 claims; every learned part fitted on train only)

| What | Original pipeline | Improved engine | How measured |
|---|---|---|---|
| Retrieval Recall@1 | 0.510 | **0.577** | `python -m src.train_improved` |
| Retrieval Recall@5 | 0.713 | **0.810** | same |
| Retrieval Recall@10 | 0.777 | **0.853** | same |
| Retrieval MRR (top-5 cut-off, the project's definition) | 0.586 | **0.669** | same |
| Evidence sentence picker: top-2 contains a gold rationale sentence | 67.8% | **88.8%** | `python -m experiments.diagnose_verifier_data` |
| Per-paper verifier macro-F1, realistic inputs (452 dev pairs) | 0.29 (TF-IDF as deployed) | **0.62** (0.49 on papers never seen in training) | `src.train_improved`, `diagnose_verifier_data` |
| **End-to-end claim verification macro-F1** | **0.222** (95% CI 0.19 - 0.26) | **0.560** (95% CI 0.50 - 0.62) | `python -m experiments.evaluate_claim_verification` |
| Paired-bootstrap gain, end-to-end macro-F1 | | **+0.34** (95% CI +0.27 to +0.40) | same |

"Original pipeline" = BM25 retriever + word-overlap sentence picker + the saved TF-IDF/LogReg verifier, i.e. what
`pipeline.py` runs with `verifier_model="baseline"`. **The DeBERTa NLI path (`verifier_model="nli"`) could not be run
here (no torch/internet) and is not part of this comparison**; run
`python -m experiments.evaluate_claim_verification --systems legacy_baseline legacy_nli improved` to add it.

### How much to trust these numbers
* Dev has only 300 claims (188 SUPPORTS/REFUTES + 112 NEI); the confidence intervals above are wide on purpose.
* **Run-to-run variation is about +/-0.05 macro-F1.** An earlier run of the same code under scikit-learn 1.8 gave 0.61
  end-to-end; the final run under scikit-learn 1.9.1 (the version in `requirements.txt`) gave 0.56. Report 0.56 and say
  "about 0.55-0.60", not the best run.
* **63.5% of the dev pairs involve papers that also appear in the train split.** On papers never seen in training the
  per-paper verifier scores 0.49 instead of 0.62-0.68. Real use (new papers) is closer to the 0.49 figure.
* The SciFact *test* split has no public labels, so it cannot be used. Dev was used once for the final numbers;
  hyper-parameters were chosen by cross-validation on train.
* Claim-level REFUTES F1 is only 0.38: refuting evidence is the weakest part (see section 6).

---------------------------------------------------------------------------------------------------------------------

## 2. Problems found in the original project (important for your report)

1. **Placeholder evaluation.** `experiments/run_experiments.py` hard-codes Baseline A/B rates (e.g. `round(0.3333, 4)`),
   computes Method D's "factual error rate" as `(total - corrections_successful) / total * 0.20`, scores "correction
   success" from the *gold label of the input claim* (never checking the revised answer), and uses a 6-claim cohort.
   The README/slide figures "42% error reduction" and "88% auto-rewrite resolution" do not come from any measurement.
   -> Replaced by `experiments/evaluate_claim_verification.py`. The old script now prints a warning.
2. **Leaky verifier benchmark.** In the verifier data, NOT_ENOUGH_INFO pairs contain the *whole abstract* (mean 197
   words) while SUPPORTS/REFUTES contain only gold rationale sentences (mean 29-30 words). The TF-IDF "NEI F1 = 0.93" is a
   length artefact: on realistic inputs (top-2 retrieved sentences) the same model falls from macro-F1 0.51 to 0.29
   (chance is 0.33). Reproduce with `python -m experiments.diagnose_verifier_data`. The DeBERTa number (0.5227) was
   measured on the same leaky data. Recent literature documents the same SciFact NEI artefact (section 7).
3. **Weak evidence selection.** The word-overlap picker's top-2 contained a gold rationale sentence only 67.8% of the time.
4. **Hard-coded risk threshold.** Claims were "supported" above a hand-picked confidence of 0.50 with no error guarantee.
5. **`requirements.txt`** lacked `streamlit`, `rank-bm25`, `google-genai` (all imported by the code), and pins
   `torch==2.14.1+cpu`, a local-version tag that is not on PyPI (see comment added at the end of the file).
6. Slides/README claim DeBERTa is "fine-tuned" and that the two verifiers are combined as a "hybrid"; in the code DeBERTa is
   pretrained only and TF-IDF is just a fallback.

---------------------------------------------------------------------------------------------------------------------

## 3. What was added

| File | Purpose | Status |
|---|---|---|
| `src/text_utils.py`, `src/fast_bm25.py` | Stop-word/stem/hyphen tokenizer; vectorised BM25 identical to `rank_bm25` | tested |
| `src/hybrid_retriever.py` | Learned-to-rank retriever: BM25 (3 variants), best-sentence BM25, TF-IDF, LSA, coverage -> gradient boosting. Optional dense scorer hook | tested |
| `src/sentence_ranker.py` | Trained evidence-sentence picker (position, coverage, conclusion cues) | tested |
| `src/stance_features.py` | Negation / direction / "no effect" / number cues | tested (crude, see section 6) |
| `src/learned_verifier.py` | Verifier trained on pipeline-realistic inputs; stacked n-gram models + GBM | tested |
| `src/improved_engine.py` | `ImprovedEngine.verify()`: retrieve -> pick -> verify each paper -> learned claim-level aggregator -> conformal flag. Auto-retrains if artifacts are missing/incompatible | tested |
| `src/conformal.py` | Split-conformal acceptance gate (false-claim acceptance <= alpha) | tested (simulation + real dev) |
| `src/semantic_consistency.py` | Resampling self-consistency / entropy per claim (semantic-entropy style) | logic tested with a stub LLM; **not tested with real Gemini** |
| `src/train_improved.py` | Trains, evaluates on dev, saves `models/improved/engine.joblib`, writes `experiments/results/improved_results.json` | tested |
| `experiments/evaluate_claim_verification.py` | Real end-to-end evaluation, bootstrap CIs, paired differences | tested |
| `experiments/diagnose_verifier_data.py` | Reproduces the NEI-leak and sentence-picker diagnostics | tested |
| `src/dense_medcpt.py` | MedCPT dense retrieval features (+ optional cross-encoder) | **not run** (needs torch + internet) |
| `src/finetune_nli.py`, `src/neural_verifier.py` | Fine-tune DeBERTa/BiomedBERT on realistic pairs; inference wrapper; blend hook in the engine | **training loop not run**; data prep/metrics tested |
| `src/minicheck_scorer.py` | MiniCheck grounding score as an extra SUPPORTS signal | **not run**; package API unverified |
| `experiments/answer_level_benchmark.py` | **Answer-level hallucination benchmark** (Gemini alone vs evidence-grounded vs evidence engine; mitigation, detection, calibration). Free-tier friendly: cached, paced, daily cap | logic tested with a simulated LLM; **never run against real Gemini** |
| `src/scope_gate.py`, `experiments/evaluate_scope_gate.py`, `data/offtopic_claims.jsonl` | Out-of-scope ("abstain") gate for claims unrelated to the corpus (section 10) | tested on real data |
| `tests/test_improved.py`, `tests/test_answer_benchmark.py` | 36 tests (35 fast + 1 slow real-data test, `RUN_SLOW_TESTS=1`) | passing in the sandbox |

### Existing files that were edited (all backwards compatible)
* `src/pipeline.py`: new optional args `use_improved`, `use_consistency`, `consistency_samples`. `verifier_model="auto"`
  (default) or `"improved"` uses the improved engine (loaded lazily; falls back to the legacy path if unavailable);
  `"baseline"` and `"nli"` always use the original components. Optional consistency step after verification.
* `src/risk_scoring.py`: optional `self_consistency` raises the weight of unsupported claims the model rarely repeats; optional
  conformal flag is passed through. Without these keys, output is unchanged.
* `src/answer_generator.py`: `generate_content(..., temperature=None)` (default behaviour unchanged).
* `src/claim_extractor.py`: Gemini prompt now asks for verifiable, decontextualised claims only (VeriScore idea); not tested against live Gemini.
* `app.py`: adds an "improved" option to the verifier selector.
* `README.md` (evaluation notice), `requirements.txt`, `experiments/run_experiments.py` (warning).

---------------------------------------------------------------------------------------------------------------------

## 4. How to run

```powershell
# from the project root, with the virtual environment active (use `python -m pip`, see earlier install notes)
python -m pip install -r requirements.txt            # now includes streamlit, rank-bm25, google-genai
python -m src.train_improved                         # ~4 min on CPU; trains, evaluates on dev, saves models/improved/
python -m experiments.evaluate_claim_verification --systems legacy_baseline improved
python -m experiments.diagnose_verifier_data         # shows the NEI leak and the sentence-picker comparison
python -m pytest tests/test_improved.py -q           # fast tests
$env:RUN_SLOW_TESTS="1"; python -m pytest tests/test_improved.py -q   # + real-data thresholds
python -m streamlit run app.py                       # choose verifier "auto" or "improved"
```
If `models/improved/engine.joblib` is missing or was built with a different scikit-learn/numpy, the engine retrains itself
(about 4 minutes, once). Set `IMPROVED_AUTOTRAIN=0` to disable that. The 109 MB trained file is intentionally not shipped.

### Conformal gate: how to read it
`result["conformal"]["certified_supported"]` is true only if the claim's P(SUPPORTS) exceeds a threshold calibrated so that
a *refuted* claim is certified with probability <= alpha (default 0.10). On dev: alpha=0.10 -> 3.1% of the 64 refuted claims were
certified (guarantee holds, conservative), but only 12.1% of the 124 supported claims were; alpha=0.20 -> 14.1% / 25.8%.
The guarantee covers REFUTES-type errors on SciFact-like claims against the SciFact corpus; it says nothing about NEI claims
or other domains. Treat it as "high-precision confirmed claims", not as a recall-oriented label.

---------------------------------------------------------------------------------------------------------------------

## 5. Not tested: please verify these yourself

| Item | What to check | Command |
|---|---|---|
| **Answer-level benchmark** | Run the pilot, then the main run (section 9); needs your Gemini key | `python -m experiments.answer_level_benchmark --n 20 --arms A D1` |
| Your full original test suite | I could only run 34 of 37 tests from `test_pipeline/splits/data_validation/download` with stand-in libraries; 3 failures were caused by the stand-ins/Streamlit absence and also occur on the untouched original. `test_verifier.py` needs torch and was not run | `python -m pytest -q` |
| Streamlit UI | App starts; verifier "improved" works | `python -m streamlit run app.py` |
| Live Gemini behaviour | New extraction prompt gives sensible claims; `temperature` argument accepted by your `google-genai` version; consistency step (2N extra calls per question) | set `GEMINI_API_KEY`, `ScientificHallucinationPipeline(use_consistency=True)` |
| Fine-tuned NLI | Training runs; val macro-F1 sensible; dev macro-F1 vs 0.62 (0.49 unseen) in `finetuned_nli_results.json`; only then try blending (`USE_NEURAL_VERIFIER=1`, `NEURAL_BLEND_WEIGHT`) | `python -m src.finetune_nli` (GPU, e.g. Colab) |
| MedCPT | Model ids load; embeddings build; Recall@5 vs 0.81 | `python -m src.train_improved --medcpt` |
| MiniCheck | Package API matches `src/minicheck_scorer.py`; effect on dev | `pip install -r requirements-optional.txt`, `USE_MINICHECK=1` |
| DeBERTa baseline comparison | Add `legacy_nli` to the evaluation | see section 1 |

Caveats about the optional parts: the claim-level aggregator and conformal gate were calibrated on the classical verifier's
probabilities. If you blend neural/MiniCheck signals in, those probabilities change distribution; judge it only by the dev
numbers from `evaluate_claim_verification.py --systems improved improved_neural`, and re-calibrate if it helps.

---------------------------------------------------------------------------------------------------------------------

## 6. Known limitations

* REFUTES is hard: claim-level REFUTES F1 is 0.38. The stance cues are a crude lexicon (e.g. "risk" is counted as an
  "increase" word, so "reduced the risk" can look neutral). A fine-tuned NLI model is the intended fix.
* Unseen papers: per-paper macro-F1 0.49. The SciFact corpus is only 5,183 biomedical abstracts, so many real questions get
  "not enough info" by construction.
* The Gemini parts (generation, rewrite, metacognitive review) were not changed or re-evaluated; the "metacognitive review"
  still has no demonstrated benefit. A real answer-level evaluation (does the rewrite fix errors without breaking correct
  claims?) still needs Gemini access.
* Claim-level evaluation uses SciFact claims as input, not free-form Gemini answers.

---------------------------------------------------------------------------------------------------------------------

## 7. Recent literature behind the changes (details taken from abstracts/summaries; read the papers before citing)

| Idea | Paper | Used for |
|---|---|---|
| NEI construction artefacts in SciFact | Kumar, *Small LLMs for Biomedical Claim Verification...*, BioNLP 2026 (arXiv 2606.12854); *Evidence Absence Is Not Evidence Insufficiency* (arXiv 2605.26663) | Realistic evaluation, near-miss NEI |
| Hybrid retrieval + NLI + aggregation tuned on dev | *An Experimental Study of Hybrid Retrieval, NLI and Open-source LLMs for Scientific Claim Verification* (arXiv 2611.03093) | Design comparison; hybrid retriever |
| Dense biomedical retrieval | MedCPT, Jin et al., Bioinformatics 2023 (arXiv 2307.00589) | `src/dense_medcpt.py` |
| Cheap grounding fact-checker | MiniCheck, Tang et al., EMNLP 2024 (arXiv 2404.10774) | `src/minicheck_scorer.py` |
| Fine-tuned NLI on SciFact | Kosprdic et al., SciTePress 2024 | `src/finetune_nli.py` |
| Meaning-level uncertainty | Farquhar et al., semantic entropy, Nature 2024 | `src/semantic_consistency.py` |
| Calibrated claim filtering | Mohri & Hashimoto, conformal factuality, ICML 2024 (arXiv 2402.10978) | `src/conformal.py` |
| Verifiable-claim extraction | VeriScore, Song et al., Findings of EMNLP 2024 (arXiv 2406.19276) | claim-extraction prompt |
| Related systems / comparisons | SAFE (arXiv 2403.18802); Self-RAG (arXiv 2310.11511); SciClaims (EMNLP 2025 demos); VerifAI (arXiv 2604.08549) | Related work |

---------------------------------------------------------------------------------------------------------------------

## 8. Suggested honest talking points for your mentor

1. "We found that our first evaluation was not valid (placeholder harness, leaky NEI benchmark) and rebuilt it."
2. "On a fair end-to-end test our original pipeline scored macro-F1 0.22; the improved engine scores about 0.56 (95% CI 0.50-0.62)."
3. "Gains come from better retrieval (Recall@5 0.71 -> 0.81), better evidence sentences (68% -> 89%) and a verifier trained on realistic inputs."
4. "On papers not seen in training the verifier is weaker (0.49), and REFUTES is the hardest class; fine-tuned NLI is our next step."
5. "The conformal gate gives a measurable bound on accepting false claims, at the cost of accepting few true ones."

---------------------------------------------------------------------------------------------------------------------

## 9. Answer-level benchmark (makes the project match its title)

Everything above measures *claim checking*. The title is about *metacognitive self-evaluation for hallucination detection and
mitigation*, so `experiments/answer_level_benchmark.py` asks Gemini the 188 SUPPORTS/REFUTES dev claims as true/false questions
(NEI excluded; a hallucination = a verdict that contradicts the gold label; UNSURE = abstain) under several methods:

| Arm | Method | Gemini calls / question |
|---|---|---|
| **A** | Gemini alone (verdict + stated confidence) | 1 |
| **M0** | **Metacognitive review, no evidence**: Gemini critiques its own answer (epistemic confidence, final verdict) | 1 |
| **M1** | **Metacognitive review with retrieved evidence** (what `src/metacognitive_review.py` does) | 1 |
| **D1** | Gemini given the retrieved evidence (no draft) | 1 |
| **RARR** | RARR-style retrieve-and-revise: sees draft + evidence, keeps unless contradicted | 1 |
| **COVE** | Chain-of-Verification-lite: writes 3 check questions, answers them without seeing the draft, then decides | 2 |
| **D2** | Evidence engine alone (no LLM) | 0 |
| S (optional) | K resampled answers -> self-consistency of A's verdict | K per question |

RARR-style and CoVe-lite are *simplified* re-implementations inspired by the papers, not the original systems; call them that.

**What it reports**: hallucination rate per arm; **mitigation vs A** (answers fixed vs broken, bootstrap CI); **detection** (AUROC of
stated confidence, evidence disagreement, self-consistency, both metacognitive reviews, "review changed the verdict", RARR/CoVe
disagreement, and cross-validated combinations, for the question "is Gemini's answer wrong?"); calibration (ECE); accuracy when
abstaining on the riskiest answers. The headline questions it can answer: *Does the metacognitive review predict errors? Is it
the evidence or the self-reflection that helps? How do we compare with CoVe/RARR-style baselines?*

**Free-tier plan** (limits depend on your project and model; check Google AI Studio). The script prints the exact number of live
calls needed before it starts, never repeats cached calls, and stops cleanly when the daily cap or Google's quota is hit:
```powershell
# 1) pilot: 20 questions, arms A and D1 only = 40 calls. Confirms key, model name and output format work.
python -m experiments.answer_level_benchmark --n 20 --arms A D1
# 2) full set of arms on 60 questions = 420 calls. If it stops (quota), rerun the SAME command the next day; nothing is repeated.
python -m experiments.answer_level_benchmark --n 60
# cheaper alternative: 60 questions, 4 arms = 240 calls
python -m experiments.answer_level_benchmark --n 60 --arms A D1 M1 RARR
# optional extra: resampled answers on 30 questions = +90 calls
python -m experiments.answer_level_benchmark --n 60 --consistency-questions 30
# anytime, no Gemini calls: re-print the tables from the cache
python -m experiments.answer_level_benchmark --n 60 --analyze-only
```
Defaults are cautious: `--rpm 5` and `--daily-cap 100`. Raise them only if your AI Studio limits allow (if your daily limit is
higher, set `--daily-cap` to it and the whole run finishes sooner). `--simulate` runs everything with a fake LLM to check the
code; its output is labelled SIMULATED and is **not a result** (the fake LLM contains made-up assumptions).

**Report it honestly**: Gemini may have seen SciFact in training (contamination); the engine only knows SciFact's 5,183 abstracts;
60 questions give wide confidence intervals; one LLM; true/false questions only. If the metacognitive review does not predict
errors, or evidence alone helps more than self-reflection, that is a legitimate finding; say so. Not covered: rewriting of
long-form answers (gold labels do not exist for arbitrary generated sentences; a small hand-check by the team would be needed).

---------------------------------------------------------------------------------------------------------------------

## 10. Out-of-scope (abstain) gate

**Problem.** The SciFact corpus is 5,183 biomedical abstracts. For a claim about quicksort or Jupiter the retriever still returns
the "least bad" abstracts and the verifier can emit a weak SUPPORTS/REFUTES instead of "not enough info".

**What it does.** `src/scope_gate.py` scores how well a claim matches the corpus (9 features: BM25, TF-IDF, LSA, IDF-coverage,
best-sentence BM25, learned-ranker top score, share of unseen words, mean word rarity, claim length) with a small logistic
regression. If the score is below the 5% quantile of in-scope TRAIN claims (scored out-of-fold), `ImprovedEngine.verify()` returns
NOT_ENOUGH_INFO with `out_of_scope=True` and a warning. Switch it off with `IMPROVED_SCOPE_GATE=0`.
Training negatives: the "select" half of `data/offtopic_claims.jsonl` (30 claims); the "test" half is never used for fitting.

**Measured** (`python -m experiments.evaluate_scope_gate`, results in `experiments/results/scope_gate_results.json`):

| Quantity | Value |
|---|---|
| In-scope dev claims that wrongly abstain | **6.7%** (20/300; 95% CI 4.4-10.1%); target was 5% |
| Held-out off-topic claims caught | **90%** (27/30; 95% CI 74-97%) |
| Claim-level dev macro-F1, gate on vs off | 0.564 vs 0.560 (no loss on real in-scope claims) |
| Comparison on the same footing | single best feature (max BM25): 60% caught; 6 relevance features: 63% |

**How much to trust this.**
* Only 30 held-out off-topic claims, and they were written by the assistant, not by an independent source. Treat 90% as
  "roughly 75-95%".
* The choice of the 9-feature version over the 6-feature one was made after looking at the numbers on the "test" half, so 90% is
  somewhat optimistic. Write a fresh set of off-topic claims (ideally by a teammate) to get an unbiased figure.
* It is **not** perfect even on its own training negatives: the demo claim "Quicksort has an average time complexity of O(n log n)"
  (a "select" claim) is still NOT flagged at the 5% threshold (the verifier then returns NOT_ENOUGH_INFO anyway).
* It only detects clearly off-corpus claims. A biomedical claim on a topic SciFact simply does not cover (e.g. dentistry) looks
  in-scope to it.
* The demo claim "Vitamin D supplementation reduces the risk of fractures in older adults" returns REFUTES. That may reflect mixed
  evidence in the corpus, but it has not been checked against the underlying abstracts; do not present it as a correct answer.
* The saved engine must contain the gate. If you keep an old `models/improved/engine.joblib` (without it) the engine loads fine
  but silently has no gate; use the updated engine file or run `python -m src.train_improved`.



---------------------------------------------------------------------------------------------------------------------

## 11. Claim-level metacognition (self-confidence without evidence)

**Why.** The original `self_evaluate` review sees the retrieved abstracts, so it is an evidence-based critic that overlaps with the
verifier, and it moved the risk score by hand-set amounts (+0.08 / -0.05). The project title is about *self*-evaluation, so the
evidence-free signal is now measured separately.

**What changed** (all written in the sandbox against a fake Gemini client; **never run on real Gemini**):

| File | Change |
|---|---|
| `src/metacognitive_review.py` | `self_assess_claims()` (+ `build_self_assessment_prompt`, `parse_self_assessment`): Gemini rates its own 0-100 confidence per claim **without evidence**, one call per answer. Returns `{}` in mock mode / on failure; never a heuristic stand-in. |
| `src/pipeline.py` | Attaches `self_confidence` to each claim verification. `SELF_ASSESS=0` skips the extra call. |
| `src/risk_scoring.py` | Flags `confident_but_unsupported` (confidence >= 80 but not supported) and `unsure_but_supported` (<= 40 but supported). `SELF_CONFIDENCE_WEIGHT` defaults to **0.0**, so the signal is recorded but does NOT change the score. The heuristic fallback review (`is_llm_generated` False) no longer moves the score. |
| `experiments/evaluate_self_confidence.py` | Measures AUROC of self-confidence, the verifier, and both (cross-validated) for detecting false (REFUTES) SciFact dev claims, the paired gain over the verifier, ECE, and recommends a weight. |
| `tests/test_self_confidence.py` | 8 tests (parsing, mock/failure, flags, weight, analysis on synthetic data). They passed in the sandbox with a manual runner; **run `python -m pytest -q` yourself**. |

**Not measured yet.** There is no result for whether self-confidence helps. Run `python -m experiments.evaluate_self_confidence --n 60`
(10 Gemini calls). Only raise `SELF_CONFIDENCE_WEIGHT` above 0.0 if the printed gain's 95% CI is above 0; "no clear gain" is a
legitimate finding. Limits: one LLM, ~60 claims (wide intervals), SciFact may be in Gemini's training data, claims batched as a pseudo-answer.


---------------------------------------------------------------------------------------------------------------------

## 12. Cavern-themed UI

`src/ui_theme.py` (pure HTML/CSS builders, unit-tested in `tests/test_ui_theme.py`), `.streamlit/config.toml` (dark theme) and `app.py`
now render: a cave-ceiling header, an orb risk meter, one card per claim (verdict badge with a text label, dotted link to the evidence
passage), an "out of scope" card, and the experimental self-confidence flag. `src/pipeline.py` now passes `out_of_scope` through to the UI.
The look is inspired by the mood of blue-lit caves; it uses original shapes only (no game art, logo or fonts).
**Not verified by running Streamlit** (no browser in the authoring sandbox): run `python -m streamlit run app.py` and check it visually.
The self-confidence flag only appears with a working Gemini key (not in mock mode) and, by default, does not change any score.

---------------------------------------------------------------------------------------------------------------------

## 13. PubMedQA (second dataset, added on top of SciFact)

**Data** (`data/pubmedqa/`, MIT license, see its README): PQA-L = 1,000 expert-labelled biomedical yes/no/maybe questions (yes 552, no 338,
maybe 110), each with the abstract WITHOUT its conclusion. The official 500-question test split is used for the benchmark. The 211k
auto-labelled and 61k unlabelled parts are not used (Google Drive only, noisy labels).

**Two uses, both opt-in, so every existing SciFact number stays valid:**
1. **Answer-level benchmark:** `python -m experiments.answer_level_benchmark --dataset pubmedqa --n 20 --arms A D1` (pilot, 40 calls; same arms,
   caching and free-tier handling as the SciFact version). yes -> TRUE, no -> FALSE, **"maybe" questions are excluded** (only TRUE/FALSE is scored).
   Prompts are wrapped with a YES -> TRUE / NO -> FALSE note. D2 (engine alone) and the `evidence_disagreement` signal are NOT computed, because the
   engine's SUPPORTS/REFUTES label only makes sense for statements. Results go to `experiments/results/pubmedqa_answer_benchmark_*.json`.
2. **Extra retrieval corpus:** with `USE_PUBMEDQA_CORPUS=1` the 1,000 abstracts (ids 10^10 + PMID, empty titles, because the PubMedQA question IS
   the paper's title) are added to the 5,183 SciFact abstracts and a SEPARATE engine file `models/improved/engine_pubmedqa.joblib` is trained
   (about 4-5 minutes, built automatically on the first `--dataset pubmedqa` run; not shipped in the zip, 127 MB). Your `engine.joblib` is never touched.
   PowerShell: `$env:USE_PUBMEDQA_CORPUS="1"; python -m src.train_improved; Remove-Item Env:USE_PUBMEDQA_CORPUS`.
   Do not leave the variable set when you run the app unless you want PubMedQA abstracts to appear in the UI's evidence.

**Measured (this is real, no LLM involved):**

| Check | SciFact-only engine | + PubMedQA abstracts |
|---|---|---|
| SciFact dev Recall@5 / MRR@5 | 0.810 / 0.669 | 0.810 / 0.671 |
| Claim-level dev macro-F1 | 0.560 | 0.586 |
| REFUTES F1 | 0.382 | 0.421 |

Adding 1,000 distractor documents did not hurt SciFact retrieval. The macro-F1 change (+0.025) is **within the +/-0.05 run-to-run variation, so do
not report it as an improvement.**

Is each question's source abstract found? (`experiments/results/pubmedqa_retrieval_check.json`, question text as the query)

| Questions | Source abstract Recall@1 | in top 3 | in top 3 AND not flagged out-of-scope (what Gemini receives) |
|---|---|---|---|
| all 1,000 | 0.868 | 0.923 | 0.909 |
| official test split, yes/no (445) | 0.854 | 0.901 | 0.888 |

**How to read PubMedQA results (state this in the report):**
* The source abstract of every question is in the corpus and the question text matches it closely, so the evidence arms (D1, M1, RARR) are
  strongly favoured compared with real open-domain use. A gain here is NOT evidence about unseen literature.
* Gemini has very probably seen PubMedQA during training (contamination), as with SciFact.
* About 11% of questions are "maybe" and are excluded, so abstaining on genuinely mixed evidence is not rewarded.
* PQA-L abstracts have no titles; ids and sentence splitting are our own conversion (`src/pubmedqa.py`).
* Only 2 of 1,000 abstracts repeat a full conclusion sentence (PMIDs 24434052, 24519615; both in the dev half, none in the test split).
* **No real Gemini run has been done on PubMedQA.** It was only exercised with the simulated LLM (code check, not a result). Run the pilot first.
* When the source abstract is not retrieved (about 10%), Gemini sees on-topic but unrelated SciFact papers; the report prints the hit rate.

**Other datasets worth considering later:** MedHallu (EMNLP 2025; 10,000 PubMedQA-derived questions with generated hallucinated answers; check its
license and download location first), SciFact-Open (larger corpus; stress test), HealthVer (more REFUTES examples). Not added, to keep every
result re-measurable.

---------------------------------------------------------------------------------------------------------------------

## 14. Two review fixes merged into the latest files

Found by running a fake Gemini client through the pipeline (never real Gemini), then merged with the cavern-UI and self-confidence changes:
1. **Claim-id matching in `self_assess_claims`** (`src/metacognitive_review.py`): if Gemini returned ids as "1" or "C1" instead of 1, the self-confidence signal
   was silently dropped for every claim. Ids are now normalised; if none match but the counts agree it falls back to position, otherwise no signal.
   `parse_self_assessment` is unchanged (it still returns the model's own ids), so `experiments/evaluate_self_confidence.py` and its tests are unaffected.
2. **Like-for-like risk change** (`src/pipeline.py`): the initial risk includes the review's +0.08/-0.05 but the post-revision risk does not, so a revision
   that changed nothing could still show "risk fell by 0.08". `revision_history` now also has `initial_risk_score_without_review` and
   `risk_change_like_for_like`; the old keys are unchanged. Judge a revision by the like-for-like value.

Verified with `tests/test_review_signals.py` plus the full suite (103 passed, 1 slow test skipped, `test_verifier.py` not run: needs torch).
Still open (design decisions, not bugs): a NOT_ENOUGH_INFO verdict scores 0.60 whenever any document was retrieved, so the 0.35 "no evidence" weight is
rarely used; nothing keeps the original answer if a revision is not better; the calibrated conformal gate is recorded as a flag but the risk score still
uses the hand-set 0.50/0.45 thresholds.

