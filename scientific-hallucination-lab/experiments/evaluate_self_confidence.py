"""Does the model's own (evidence-free) per-claim confidence help detect false claims beyond the evidence verifier?

Uses SciFact dev claims that have gold SUPPORTS/REFUTES labels. A claim is a "hallucination" here if gold = REFUTES.
Signals (higher = more likely false):
  self   = 100 - self_confidence   (src.metacognitive_review.self_assess_claims, the exact prompt the pipeline uses; no evidence)
  verif  = 1 - P(SUPPORTS)         (the evidence engine, as risk_scoring treats non-supported claims as risky)
  both   = cross-validated logistic regression on the two
Output: AUROC of each with 95% bootstrap CI, paired gain of both over verif, calibration (ECE), and a recommendation for
SELF_CONFIDENCE_WEIGHT in src/risk_scoring.py (keep 0.0 unless the gain is clearly positive).

Free-tier safe: claims are sent in batches (default 6 per call, so --n 60 = 10 calls), every call is cached, reruns resume.
    python -m experiments.evaluate_self_confidence --n 60
    python -m experiments.evaluate_self_confidence --n 60 --analyze-only      # no Gemini calls
Limits: one LLM, ~60 claims -> wide intervals; SciFact may be in Gemini's training data; the claims are batched as a pseudo-answer.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.answer_level_benchmark import RESULTS_DIR, CachedLLM, QuotaExhausted, _auroc, select_questions  # noqa: E402
from src.metacognitive_review import SELF_ASSESS_SYSTEM, build_self_assessment_prompt, parse_self_assessment  # noqa: E402

QUESTION = "Evaluate these scientific claims."


def _parser(text: str) -> Optional[Dict[str, Any]]:
    r = parse_self_assessment(text)
    return {str(k): v for k, v in r.items()} if r else None  # JSONL cache turns ids into strings


def ece(conf: np.ndarray, truth: np.ndarray, bins: int = 5) -> float:
    """Expected calibration error of 'probability the claim is true' (conf in 0-1) against gold truth (1 = TRUE)."""
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if m.any():
            tot += m.mean() * abs(conf[m].mean() - truth[m].mean())
    return round(float(tot), 4)


def analyze(rows: List[Dict[str, Any]], n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """rows: {gold: 'TRUE'|'FALSE', self_confidence: 0-100, p_supports: 0-1}. Pure function (unit-tested)."""
    rows = [r for r in rows if r.get("self_confidence") is not None and r.get("p_supports") is not None]
    y = np.array([r["gold"] == "FALSE" for r in rows], dtype=int)
    out: Dict[str, Any] = {"n": len(rows), "n_false": int(y.sum())}
    if len(rows) < 20 or y.sum() < 5 or (len(y) - y.sum()) < 5:
        out["note"] = "too few claims (need >= 20 with >= 5 of each class); no conclusions."
        return out
    selfs = np.array([100.0 - r["self_confidence"] for r in rows])
    verif = np.array([1.0 - r["p_supports"] for r in rows])
    X = np.column_stack([selfs / 100.0, verif])
    folds = min(5, int(y.sum()), int(len(y) - y.sum()))
    oof = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
                            method="predict_proba")[:, 1]
    out["auroc_self_confidence"] = _auroc(y, selfs, seed=seed)
    out["auroc_verifier"] = _auroc(y, verif, seed=seed)
    out["auroc_both_cross_validated"] = _auroc(y, oof, seed=seed)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            deltas.append(roc_auc_score(y[i], oof[i]) - roc_auc_score(y[i], verif[i]))
    delta = {"mean": round(float(np.mean(deltas)), 4), "ci95": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)]}
    out["gain_of_both_over_verifier"] = delta
    out["ece_self_confidence"] = ece(np.array([r["self_confidence"] for r in rows]) / 100.0, 1 - y)
    out["mean_self_confidence"] = {"true_claims": round(float(np.mean([r["self_confidence"] for r, t in zip(rows, y) if t == 0])), 1),
                                   "false_claims": round(float(np.mean([r["self_confidence"] for r, t in zip(rows, y) if t == 1])), 1)}
    flag = [(r["self_confidence"] >= 80 and r["p_supports"] < 0.5) for r in rows]  # = risk_scoring's confident_but_unsupported
    nf = sum(flag)
    out["confident_but_unsupported_flag"] = {"n_flagged": nf, "share_actually_false": round(sum(y[i] for i, f in enumerate(flag) if f) / nf, 3) if nf else None,
                                             "base_rate_false": round(float(y.mean()), 3)}
    out["recommendation"] = ("Self-confidence adds detection power beyond the verifier (CI above 0): trying SELF_CONFIDENCE_WEIGHT=0.15 is justified; "
                             "re-check on a different sample." if delta["ci95"][0] > 0 else
                             "No clear gain beyond the verifier: keep SELF_CONFIDENCE_WEIGHT=0.0. This is a legitimate finding, report it as such.")
    return out


class _Shim:
    """Makes the shared CachedLLM use the same system instruction as the pipeline's self_assess_claims."""

    def __init__(self, client: Any):
        self.client = client

    def generate_content(self, prompt, system_instruction=None, **kw):
        return self.client.generate_content(prompt=prompt, system_instruction=SELF_ASSESS_SYSTEM, **kw)


def batch_key(batch: List[Dict[str, Any]]) -> str:
    return "SC:" + hashlib.md5(",".join(str(q["id"]) for q in batch).encode()).hexdigest()[:12]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="claims (stratified sample of the SUPPORTS/REFUTES dev claims)")
    ap.add_argument("--batch", type=int, default=6, help="claims per Gemini call")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rpm", type=float, default=5.0)
    ap.add_argument("--daily-cap", type=int, default=100)
    ap.add_argument("--analyze-only", action="store_true", help="no Gemini calls: analyse what is already cached")
    args = ap.parse_args(argv)

    questions = select_questions(args.n, args.seed)
    batches = [questions[i:i + args.batch] for i in range(0, len(questions), args.batch)]
    cache = RESULTS_DIR / "self_confidence_cache.jsonl"
    if args.analyze_only:
        llm = CachedLLM(None, cache, rpm=0, daily_cap=0)
    else:
        from src.answer_generator import get_client_manager
        client = get_client_manager()
        if client.is_mock_mode:
            sys.exit("No working GEMINI_API_KEY (mock mode). Put your key in .env.")
        llm = CachedLLM(_Shim(client), cache, args.rpm, args.daily_cap)
        todo = sum(batch_key(b) not in llm.cache for b in batches)
        print(f"Plan: {len(questions)} claims in {len(batches)} calls, {todo} live calls needed.", flush=True)

    from src.improved_engine import get_improved_engine
    engine = get_improved_engine()
    rows: List[Dict[str, Any]] = []
    try:
        for b in batches:
            claims = [{"claim_id": q["id"], "claim_text": q["claim"]} for q in b]
            key = batch_key(b)
            res = llm.peek(key) if args.analyze_only else llm.call(key, build_self_assessment_prompt(QUESTION, claims), None, _parser)
            if not res:
                continue
            for q in b:
                info = res.get(str(q["id"]))
                if info:
                    ev = engine.verify(q["claim"], top_k=3)
                    rows.append({"id": q["id"], "gold": q["gold"], "self_confidence": info["self_confidence"],
                                 "p_supports": float(ev["class_probabilities"].get("SUPPORTS", 0.0))})
    except QuotaExhausted as e:
        print(f"Stopped early: {e}. Rerun the same command later; finished calls are cached.")
    res = analyze(rows, seed=args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "self_confidence_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
