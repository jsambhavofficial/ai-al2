"""HONEST end-to-end claim-verification evaluation (replaces the placeholder numbers in run_experiments.py).

For every claim of a labelled SciFact split, each system must retrieve evidence from the 5,183-abstract corpus
and output SUPPORTS / REFUTES / NOT_ENOUGH_INFO. Outputs are scored against the gold claim labels -- nothing is
hard-coded and no metric is derived from the gold labels of the system's own decisions.

Systems:
  legacy_baseline : original BM25 retriever -> overlap sentence picker -> TF-IDF+LogReg verifier (as in the old pipeline)
  legacy_nli      : same retriever -> pretrained DeBERTa NLI verifier (needs torch + transformers + internet on first run)
  improved        : hybrid learned retriever -> learned sentence picker -> learned verifier -> learned aggregator
  improved_neural : improved + fine-tuned NLI blended in (needs models/finetuned_nli from `python -m src.finetune_nli`)

Usage (project root):
    python -m experiments.evaluate_claim_verification --systems legacy_baseline improved
    python -m experiments.evaluate_claim_verification --systems legacy_baseline legacy_nli improved improved_neural
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXPERIMENTS_RESULTS_DIR, PROCESSED_DATA_DIR  # noqa: E402

LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
logging.getLogger().setLevel(logging.WARNING)


def load_gold(split):
    with open(Path(PROCESSED_DATA_DIR) / f"{split}_processed.jsonl", "r", encoding="utf-8") as f:
        return [(r["claim"], r["label"]) for r in (json.loads(l) for l in f if l.strip())]


def make_system(name, top_k=3):
    if name in ("legacy_baseline", "legacy_nli"):
        from src.evidence_retriever import get_evidence_retriever
        from src.evidence_verifier import verify_claim
        retriever = get_evidence_retriever()
        model = "baseline" if name == "legacy_baseline" else "nli"

        def run(claim):
            res = retriever.retrieve(claim, top_k=top_k)
            out = verify_claim(claim=claim, evidence=res.get("evidence_passages", []), model_name=model)
            return out["predicted_label"]
        return run
    if name in ("improved", "improved_neural"):
        import os
        if name == "improved_neural":
            os.environ["USE_NEURAL_VERIFIER"] = "1"
        from src.improved_engine import get_improved_engine
        engine = get_improved_engine()
        return lambda claim: engine.verify(claim, top_k=top_k)["predicted_label"]
    raise ValueError(f"Unknown system: {name}")


def summarize(y, p):
    per_p, per_r, per_f, sup = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    return {
        "n": len(y), "accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro", labels=LABELS, zero_division=0)), 4),
        "per_class": {l: {"precision": round(float(per_p[i]), 3), "recall": round(float(per_r[i]), 3), "f1": round(float(per_f[i]), 3), "support": int(sup[i])} for i, l in enumerate(LABELS)},
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def bootstrap(y, preds, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array(y)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    f = lambda yy, pp: f1_score(yy, pp, average="macro", labels=LABELS, zero_division=0)
    cis = {}
    for name, p in preds.items():
        p = np.array(p)
        s = np.array([f(y[i], p[i]) for i in idx])
        cis[name] = [round(float(np.percentile(s, 2.5)), 4), round(float(np.percentile(s, 97.5)), 4)]
    diffs = {}
    names = list(preds)
    for a in names:
        for b in names:
            if a < b:
                d = np.array([f(y[i], np.array(preds[b])[i]) - f(y[i], np.array(preds[a])[i]) for i in idx])
                diffs[f"{b} minus {a}"] = {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)], "p_diff_leq_0": round(float((d <= 0).mean()), 4)}
    return cis, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--systems", nargs="+", default=["legacy_baseline", "improved"])
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    gold = load_gold(args.split)
    if args.limit:
        gold = gold[: args.limit]
    y = [l for _, l in gold]
    preds, results = {}, {"split": args.split, "n_claims": len(gold), "systems": {}}
    for name in args.systems:
        run = make_system(name, args.top_k)
        preds[name] = [run(c) for c, _ in gold]
        results["systems"][name] = summarize(y, preds[name])
    if args.bootstrap and len(preds) >= 1:
        cis, diffs = bootstrap(y, preds, args.bootstrap)
        for n in cis:
            results["systems"][n]["macro_f1_ci95"] = cis[n]
        results["paired_bootstrap_macro_f1"] = diffs
    out = Path(EXPERIMENTS_RESULTS_DIR) / f"claim_verification_eval_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nClaim-level verification on SciFact {args.split} ({len(gold)} claims; gold mix: " + ", ".join(f"{l} {y.count(l)}" for l in LABELS) + ")")
    print(f"{'system':18s} {'accuracy':>9s} {'macro-F1':>9s}  {'95% CI':>15s}   F1[S]  F1[R]  F1[NEI]")
    for n, r in results["systems"].items():
        pc = r["per_class"]
        ci = r.get("macro_f1_ci95", ["-", "-"])
        print(f"{n:18s} {r['accuracy']:9.3f} {r['macro_f1']:9.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]   {pc['SUPPORTS']['f1']:.2f}   {pc['REFUTES']['f1']:.2f}   {pc['NOT_ENOUGH_INFO']['f1']:.2f}")
    for k, v in results.get("paired_bootstrap_macro_f1", {}).items():
        print(f"paired bootstrap, {k}: {v['mean']:+.3f} macro-F1  (95% CI {v['ci95']}, P(diff<=0)={v['p_diff_leq_0']})")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
