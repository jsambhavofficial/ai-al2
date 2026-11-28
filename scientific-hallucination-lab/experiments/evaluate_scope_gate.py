"""Evaluates the out-of-scope gate (src/scope_gate.py) on held-out data.

Reports (1) what share of IN-SCOPE dev claims wrongly abstain, (2) what share of HELD-OUT off-topic claims (the "test" half of
data/offtopic_claims.jsonl, never used for fitting) are caught, by category, and (3) the end-to-end claim-level macro-F1 on dev
with the gate ON vs OFF, i.e. what the gate costs on real in-scope claims.

Usage:  python -m experiments.evaluate_scope_gate
Limits: only 30 held-out off-topic claims (wide uncertainty), hand-written by the team; clearly-off-corpus claims only.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, EXPERIMENTS_RESULTS_DIR  # noqa: E402
from src.improved_engine import claim_labels, get_improved_engine, load_claims  # noqa: E402
from src.learned_verifier import LABELS  # noqa: E402
from src.scope_gate import feature_matrix  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((c - h) / d), 3), round(float((c + h) / d), 3)]


def main():
    eng = get_improved_engine()
    gate = eng.scope_gate
    if gate is None:
        sys.exit("This engine has no scope gate. Run `python -m src.train_improved` (needs data/offtopic_claims.jsonl).")
    r = eng.retriever
    off = [json.loads(l) for l in open(Path(DATA_DIR) / "offtopic_claims.jsonl", encoding="utf-8") if l.strip()]
    test = [o for o in off if o["split"] == "test"]
    dev = load_claims("dev")

    dev_flag = gate.score_features(feature_matrix(r, [c["claim"] for c in dev])) < gate.threshold
    te_flag = gate.score_features(feature_matrix(r, [o["claim"] for o in test])) < gate.threshold
    by_cat = defaultdict(list)
    for o, f in zip(test, te_flag):
        by_cat[o["category"]].append(bool(f))
    res = {
        "alpha_target_false_abstain_on_in_scope": gate.alpha, "n_calibration_in_scope": gate.n_in_scope, "n_off_topic_training_claims": gate.n_off_topic,
        "in_scope_dev_abstained": {"rate": round(float(dev_flag.mean()), 4), "n": len(dev), "ci95": wilson(int(dev_flag.sum()), len(dev))},
        "off_topic_test_abstained": {"rate": round(float(te_flag.mean()), 4), "n": len(test), "ci95": wilson(int(te_flag.sum()), len(test))},
        "off_topic_test_by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
    }
    lab = claim_labels("dev")
    y = [lab[c["id"]] for c in dev]
    for tag, env in (("gate_on", "1"), ("gate_off", "0")):
        os.environ["IMPROVED_SCOPE_GATE"] = env
        pred = [eng.verify(c["claim"], top_k=3)["predicted_label"] for c in dev]
        res[f"claim_level_dev_macro_f1_{tag}"] = round(float(f1_score(y, pred, average="macro", labels=LABELS)), 4)
    os.environ["IMPROVED_SCOPE_GATE"] = "1"
    res["demo"] = []
    for text in ["Quicksort has an average time complexity of O(n log n).", "Jupiter is the largest planet in the Solar System.",
                 "Vitamin D supplementation reduces the risk of fractures in older adults."]:
        o = eng.verify(text)
        res["demo"].append({"claim": text, "label": o["predicted_label"], "out_of_scope": o.get("out_of_scope"), "status": o["status"]})
    out = Path(EXPERIMENTS_RESULTS_DIR) / "scope_gate_results.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
