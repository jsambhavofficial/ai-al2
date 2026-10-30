 PHASE 3 — Gemini API, Evidence Retrieval, Mitigation, UI and Research Experiments

## Objective

Integrate the trained verifier with Gemini API and a scientific evidence retrieval component, then build a complete end-to-end application and a reproducible research evaluation pipeline.

## 1. Secure Gemini API integration

Use the official Google Gen AI Python SDK (`google-genai`) and `python-dotenv` where appropriate.

Read credentials from environment variables:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=your_available_model_id
```

These are placeholders, not real credentials. Do not ask the user to paste the API key into chat.

Requirements:

- Never hardcode secrets.
- Ensure `.env` is excluded from Git.
- Add a safe `.env.example`.
- Read the model ID from configuration.
- Verify the configured model is available through the user's API access where possible.
- Do not assume a specific model ID will remain available forever.
- Handle quota limits, authentication failures, network timeouts, malformed responses, and provider errors.
- Use bounded retries and timeouts.
- Avoid repeated calls when a request fails.
- Log request metadata and failures without logging API keys or unnecessarily storing private user inputs.
- Make API calls mockable so tests do not consume API credits.
- Explain that cloud API calls can incur costs and that user-provided content may be sent to the provider.

Implement separate functions:

```python
generate_answer(question)
extract_claims(answer)
self_evaluate(question, answer, evidence)
revise_answer(question, answer, verification_report)
```

Use structured JSON output when supported. Validate every model response against a schema and handle malformed output safely.

Gemini self-evaluation is an additional signal, not proof that a claim is true.

## 2. Implement scientific evidence retrieval

Initially use the validated SciFact abstract corpus as a reproducible retrieval source.

Build a lightweight retrieval component using a suitable local method such as TF-IDF or BM25.

Requirements:

- Index all eligible corpus documents, not a silent sample.
- Preserve document IDs, titles and source metadata.
- Split long documents into appropriate passages if necessary.
- Retrieve relevant evidence for each extracted claim.
- Return source IDs and the exact supporting passage text.
- Evaluate retrieval quality where gold evidence annotations are available.
- Keep retrieval and verification as separate modules.
- Do not use ground-truth labels to select evidence during normal inference.
- If no relevant evidence is found, return an explicit insufficient-evidence status.
- Clearly indicate when the evidence corpus is limited to SciFact and may not cover a new topic.

Do not fabricate references, URLs, papers, quotations, or source IDs.

If adding live external scientific search later, make it a separate configurable component. Record retrieval timestamps and source URLs, handle network failures, and evaluate it independently from corpus-only retrieval.

## 3. Implement claim extraction and metacognitive review

The pipeline must:

1. Receive the user's scientific question.
2. Generate an initial answer with Gemini.
3. Extract atomic factual claims from the answer.
4. Retrieve evidence for each claim.
5. Ask Gemini to identify possible errors, unsupported claims, uncertainty, and contradictions.
6. Independently verify each claim using the trained verifier.
7. Combine the signals in a documented risk-assessment policy.
8. Revise claims only when the available evidence justifies a change.
9. Re-extract claims from the revised answer.
10. Re-retrieve or reuse appropriate evidence and verify the revised claims again.
11. Return the final answer and a structured verification report.

Use a configurable maximum number of revision attempts, defaulting to one, to control latency and cost.

Do not assume that self-review and the verifier are statistically independent. Do not double-count correlated signals or present arbitrary risk scores as validated probabilities.

If the two methods disagree, evidence is weak, or the verifier is uncertain, mark the claim for review or abstain rather than forcing a confident verdict.

## 4. Risk scoring and calibration

Create an interpretable risk-scoring component using evidence relevance, verifier output, uncertainty, and review signals.

Requirements:

- Document the formula and its assumptions.
- Distinguish unsupported, contradicted, supported, and insufficient-evidence claims.
- Do not call a claim false solely because evidence retrieval failed.
- Do not use the LLM's self-reported confidence as ground truth.
- If calibrated probabilities are reported, fit the calibrator using a suitable calibration split and evaluate it on separate data.
- If there is insufficient calibration data, report qualitative risk levels rather than fake percentages.
- Make the policy thresholds configurable and select them using validation data only.

## 5. Build a minimal Streamlit UI

Create a clean, responsive interface with:

- A text area for the scientific question.
- A submit button.
- A loading indicator.
- Initial answer and final answer.
- Claim-by-claim verification results.
- Labels such as SUPPORT, CONTRADICT, and INSUFFICIENT EVIDENCE.
- Evidence passages and source IDs.
- A clear indication when no adequate evidence was found.
- A risk summary and model/dataset information.
- API/configuration status without revealing secrets.
- A readable error message if a service or model is unavailable.

The UI must not crash when:
- The API key is missing or invalid.
- The network is unavailable.
- No evidence is retrieved.
- A claim cannot be extracted.
- A model file is missing.
- The model returns malformed output.
- The user submits an empty question.

Never display a success state when the underlying operation failed.

## 6. Research baselines and experiments

Build a reproducible evaluation harness that supports:

**Baseline A:** Gemini initial answer without self-review.

**Baseline B:** Gemini answer plus metacognitive self-review.

**Baseline C:** Retrieved evidence plus the trained verifier.

**Proposed Method D:** Self-review plus evidence retrieval, trained verification, risk assessment, revision, and re-verification.

Where practical, include the standalone TF-IDF and pretrained NLI verifier as additional claim-verification baselines.

Use identical test questions, equivalent evidence access, and comparable model settings wherever possible. Record any differences in prompts, retrieval sources, model versions, or inference settings.

Measure:
- Claim-level precision, recall, macro-F1, and confusion matrices.
- Evidence retrieval recall or other suitable retrieval metrics.
- Final-answer factual error rate using verified claim annotations.
- Correction success rate and incorrect-correction rate.
- Unsupported claims left in the final answer.
- Correct claims incorrectly flagged.
- Abstention/insufficient-evidence rate.
- Calibration metrics such as Brier score or ECE only when valid probability outputs and sufficient labeled data exist.
- Latency, API calls, and estimated API cost.

Create an ablation study by removing one component at a time, including self-review, independent verification, risk scoring, and correction.

Use human-verified labels or valid dataset annotations for answer-level factuality. Do not rely on Gemini to judge its own correctness as the sole evaluation method.

Use fixed seeds, preserve test isolation, record software/model versions, and report uncertainty or appropriate statistical tests where feasible.

Do not fabricate experimental scores or claim superiority before the experiments finish.

## 7. Automated tests and end-to-end validation

Create tests for:

- Full pipeline behavior.
- Dataset and model loading.
- Evidence retrieval and source tracking.
- Claim extraction and structured response validation.
- Risk-score boundaries and abstention logic.
- Revision and re-verification.
- Missing API credentials.
- API timeout, rate-limit and malformed-response handling.
- Missing model artifacts.
- Empty input.
- Mocked API behavior without spending credits.
- UI startup and basic health checks.
- Prevention of secret leakage in logs.
- Reproducible evaluation commands.

Run unit tests first, then integration tests, then an end-to-end smoke test.

If credentials are unavailable, run mocked API tests and clearly mark the live API test as not executed. Never pretend a live API test passed if it was not run.

## 8. Research documentation and deliverables

Update the README with:
- Setup instructions.
- Dataset source, licensing and citations.
- Download and validation commands.
- Training and evaluation commands.
- API setup.
- UI launch instructions.
- Troubleshooting.
- Hardware/resource requirements.
- Known limitations and reproduction instructions.

Generate:
- Dataset audit report.
- Training configuration and logs.
- Baseline and proposed-method evaluation reports.
- Confusion matrices and comparison tables.
- Ablation results.
- Error-analysis examples.
- API cost and latency summaries when measured.
- A clear experiment manifest.
- A draft research-paper outline containing Introduction, Related Work, Methodology, Dataset, Experimental Setup, Results, Ablation Study, Limitations, and Conclusion.

Clearly distinguish measured results from expected results and illustrative examples.

## Final acceptance criteria

The project is complete only when:

1. All required official dataset files have been downloaded or their unavailability has been documented.
2. Dataset integrity checks pass, or all unresolved issues are explicitly reported.
3. Training runs on the validated training split.
4. Baselines and evaluation scripts execute successfully.
5. The trained verifier can be loaded and used for inference.
6. Gemini integration works when valid credentials are available.
7. Evidence retrieval preserves source traceability.
8. The full pipeline handles failures gracefully.
9. The Streamlit UI launches and handles normal and error cases.
10. Automated tests have been run and their actual results documented.
11. Reproduction instructions are complete.
12. No fabricated performance claims appear in the report.

Do not skip a failed acceptance criterion and call the project complete. Fix the problem, or explicitly document the blocker and the next action needed.
