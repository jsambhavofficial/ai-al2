# PHASE 2 — Train the Verifier and Establish Reliable Baselines

## Objective

Train a lightweight scientific claim verifier on the validated SciFact training split, compare it with appropriate baselines, and establish a reproducible evaluation procedure.

## 1. Inspect the dataset before training

Read the actual training and development files. Determine:

- Number of labeled examples in each split.
- Label distribution.
- Evidence availability.
- Number of claims with multiple evidence documents.
- Missing or malformed examples.
- Any potential label imbalance or leakage.

Save the findings in an experiment configuration and report. Do not invent dataset statistics.

## 2. Implement a lightweight baseline

Build a baseline using TF-IDF features and Logistic Regression.

- Use claim text and evidence text as the input pair.
- Apply appropriate preprocessing without removing meaningful negations or scientific terminology.
- Fit the vectorizer and classifier only on training data.
- Tune hyperparameters only on development data.
- Save the trained pipeline, label mapping, configuration, and version metadata.
- Support loading the model for later inference.
- Set random seeds wherever applicable.

This baseline is required even if a stronger model performs better.

## 3. Implement a stronger evidence verifier

Evaluate a pretrained Natural Language Inference (NLI) model that predicts whether a premise supports, contradicts, or is neutral toward a hypothesis.

Requirements:

- Select a compact pretrained model compatible with the available hardware.
- Verify the model's actual size, license, task compatibility, and memory requirements before downloading it.
- Begin with pretrained inference as a baseline.
- Fine-tune only if resources permit and the dataset format supports a sound training procedure.
- If fine-tuning is performed, use training data for optimization and development data for model selection.
- Keep the final test set untouched.
- Make model choice configurable so the system can run the lightweight baseline even when the NLI model is unavailable.

Do not claim the model was fine-tuned if only pretrained inference was used.

Treat SciFact's labels and the NLI model's labels carefully. Implement an explicit, tested mapping and document its limitations.

## 4. Evaluate fairly

Compare the lightweight baseline with the stronger verifier on the same labeled development examples.

Report:
- Macro-F1.
- Per-class precision, recall, and F1.
- Confusion matrix.
- Accuracy as a secondary metric.
- Class distribution and any imbalance.
- Runtime and peak memory where measurable.

Use the appropriate final evaluation split only when its labels are available and permitted for evaluation. If official test labels are unavailable, report development-set results as development results and do not misrepresent them as official test results.

Include error analysis with examples of:
- Correct predictions.
- False support predictions.
- False contradiction predictions.
- Insufficient-evidence mistakes.
- Cases where the evidence is irrelevant or ambiguous.

Do not tune repeatedly on a final test set.

## 5. Build a reliable inference interface

Create a function with a clear contract, for example:

```python
verify_claim(
    claim: str,
    evidence: list[str]
) -> dict
```

It should return:
- Predicted label.
- Class probabilities when genuinely available.
- Evidence used.
- Model version.
- Any warnings or failure status.

Do not interpret raw model scores as calibrated probabilities without calibration. If the evidence is empty or malformed, return an explicit insufficient-evidence or input-error status as appropriate instead of fabricating a verdict.

## 6. Save all artifacts

Save:
- Trained model.
- Vectorizer and preprocessing artifacts.
- Label mapping.
- Training configuration.
- Development metrics.
- Training logs.
- Model and dataset version information.
- Reproducible commands used to create each artifact.

Do not commit large artifacts to source control unnecessarily. Explain how to regenerate them.

## 7. Phase 2 tests and deliverables

Test:
- Model save/load round trip.
- Prediction schema and label mapping.
- Empty and malformed input handling.
- Reproducible training.
- Data split isolation.
- Inference on unseen examples.
- Baseline evaluation.
- Graceful behavior when an optional NLI model is missing.

Deliver:
- Trained baseline.
- Stronger verifier if feasible.
- Actual evaluation reports.
- Comparison tables.
- Error analysis.
- Reproduction instructions.

At the end, stop and report what was trained, which split was used, actual results, resource usage, and any unresolved failures. Wait for approval before Phase 3.

---

#