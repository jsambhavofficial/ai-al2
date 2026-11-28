"""Train, evaluate (on the held-out SciFact dev split) and save the improved engine.

Usage (from the project root, virtual environment active):
    python -m src.train_improved                 # classical engine (CPU, ~4 min)
    python -m src.train_improved --medcpt        # + MedCPT dense retrieval features (needs torch/transformers/internet)

Protocol: every learned component is fitted on the TRAIN split only; hyper-parameters were chosen with cross-validation
on train; the DEV split is used once, for the numbers written to experiments/results/improved_results.json.
(The SciFact test split has no public labels.)
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import EXPERIMENTS_RESULTS_DIR
from src.improved_engine import (
    ENGINE_PATH, IMPROVED_MODEL_DIR, ImprovedEngine, active_engine_path, use_pubmedqa_corpus, build_verifier_pairs, claim_labels, load_claims, load_corpus, retrieval_records,
)
from src.learned_verifier import LABELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TrainImproved")


def _block(y, pred, mask):
    per = f1_score(y[mask], pred[mask], average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "n_pairs": int(mask.sum()), "macro_f1": round(float(f1_score(y[mask], pred[mask], average="macro", labels=[0, 1, 2], zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y[mask], pred[mask])), 4),
        "f1_supports": round(float(per[0]), 4), "f1_refutes": round(float(per[1]), 4), "f1_not_enough_info": round(float(per[2]), 4),
    }


def evaluate_verifier_pairs(engine: ImprovedEngine, dev_pairs, train_doc_ids) -> dict:
    y = np.array([LABELS.index(p["label"]) for p in dev_pairs])
    pred = np.array([LABELS.index(max(r["probs"], key=r["probs"].get)) for r in (engine.verifier.predict_pair(p["claim"], p["sentences"]) for p in dev_pairs)])
    seen = np.array([p["doc_id"] in train_doc_ids for p in dev_pairs])
    return {
        "all_dev_pairs": _block(y, pred, np.ones(len(y), bool)),
        "papers_seen_in_train": _block(y, pred, seen),
        "papers_never_seen_in_train": _block(y, pred, ~seen),
        "confusion_matrix_rows_true_cols_pred[S,R,NEI]": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def evaluate_claim_level(engine: ImprovedEngine, split: str = "dev") -> dict:
    """End-to-end: retrieve -> verify -> aggregate for every labelled claim, scored against the gold claim label."""
    lab = claim_labels(split)
    claims = load_claims(split)
    y = np.array([LABELS.index(lab[c["id"]]) for c in claims])
    outs = [engine.verify(c["claim"], top_k=3) for c in claims]
    pred = np.array([LABELS.index(o["predicted_label"]) for o in outs])
    res = {"n_claims": len(claims), **_block(y, pred, np.ones(len(y), bool)),
           "confusion_matrix_rows_true_cols_pred[S,R,NEI]": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}
    if engine.conformal is not None:
        s = np.array([o["class_probabilities"]["SUPPORTS"] for o in outs])
        res["conformal_gate_on_dev"] = {}
        for alpha in (0.05, 0.10, 0.20):
            tau = engine.conformal.threshold(alpha)
            acc = s > tau
            res["conformal_gate_on_dev"][f"alpha={alpha}"] = {
                "threshold": round(tau, 4) if np.isfinite(tau) else "inf",
                "false_acceptance_rate_on_REFUTES_claims": round(float(acc[y == 1].mean()), 4),
                "acceptance_rate_on_SUPPORTS_claims": round(float(acc[y == 0].mean()), 4),
                "acceptance_rate_on_NEI_claims": round(float(acc[y == 2].mean()), 4),
                "n_refutes": int((y == 1).sum()), "n_supports": int((y == 0).sum()),
            }
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--medcpt", action="store_true", help="add MedCPT dense retrieval features (needs torch/transformers/internet)")
    ap.add_argument("--no-aggregator", action="store_true", help="skip the out-of-fold claim-level aggregator/conformal stage")
    args = ap.parse_args(argv)
    t0 = time.time()
    dense = None
    if args.medcpt:
        from src.dense_medcpt import MedCPTDense
        docs = load_corpus()
        cache = IMPROVED_MODEL_DIR / "medcpt_article_embeddings.npz"
        ids = [int(d["doc_id"]) for d in docs]
        dense = MedCPTDense.load(cache, ids) if cache.exists() else MedCPTDense().build(docs)
        if not cache.exists():
            dense.save(cache)
    engine = ImprovedEngine.train(train_splits=("train",), dense=dense, with_aggregator=not args.no_aggregator)
    docs_by_id = {int(d["doc_id"]): d for d in load_corpus()}
    dev_pairs = build_verifier_pairs("dev", docs_by_id)
    train_doc_ids = {p["doc_id"] for p in build_verifier_pairs("train", docs_by_id)}
    results = {
        "protocol": "fit on SciFact train; hyper-parameters chosen by grouped CV on train; dev used once for these numbers",
        "model_version": engine.meta.get("model_version"), "medcpt_dense_features": bool(args.medcpt),
        "retrieval_dev_300_claims": engine.retriever.evaluate(retrieval_records("dev")),
        "verifier_dev_realistic_inputs_per_paper": evaluate_verifier_pairs(engine, dev_pairs, train_doc_ids),
        "claim_level_dev_end_to_end": evaluate_claim_level(engine, "dev"),
        "aggregator_cv_macro_f1_on_train_oof": engine.meta.get("aggregator_cv_macro_f1"),
        "scope_gate_calibration": engine.meta.get("scope_gate"),
    }
    engine.save()
    results["train_seconds"] = round(time.time() - t0, 1)
    out = Path(EXPERIMENTS_RESULTS_DIR) / ("improved_results_pubmedqa_corpus.json" if use_pubmedqa_corpus() else "improved_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved engine to %s and results to %s", active_engine_path(), out)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
