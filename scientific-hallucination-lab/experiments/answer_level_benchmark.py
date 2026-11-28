"""Answer-level hallucination benchmark: does evidence-aware checking reduce hallucinations in Gemini's answers?

Each SciFact dev claim with a known truth (SUPPORTS -> TRUE, REFUTES -> FALSE) becomes a question
("Is this claim true or false?"). A hallucination = a verdict that contradicts the gold label (UNSURE = abstain, not wrong).
NOT_ENOUGH_INFO claims are excluded: "no evidence in our corpus" does not mean the truth is unknown.

ARMS (Gemini calls per question in brackets)
  A     Gemini alone                                   [1]  verdict + stated confidence (0-100) + explanation
  M0    Metacognitive review, NO evidence              [1]  Gemini critiques its own answer A: epistemic confidence + final verdict
  M1    Metacognitive review WITH retrieved evidence   [1]  as M0, plus the evidence (mirrors src/metacognitive_review.py)
  D1    Gemini + retrieved evidence (no draft)         [1]  same question, with the engine's retrieved abstract excerpts
  RARR  RARR-style retrieve-and-revise                 [1]  sees draft A + evidence; keep unless the evidence contradicts it
  COVE  Chain-of-Verification-lite                     [2]  writes 3 check questions; answers them WITHOUT seeing A; then decides
  D2    Evidence engine alone                          [0]  SUPPORTS->TRUE, REFUTES->FALSE, NOT_ENOUGH_INFO->UNSURE
  S     Resampling (subset, optional)                  [K]  K extra answers at temperature 1.0 -> self-consistency of A's verdict
RARR-style and CoVe-lite are simplified re-implementations inspired by the papers, not the original systems.

ANALYSES: accuracy / hallucination rate per arm; MITIGATION vs A (fixed = A wrong -> right, broken = A right -> wrong,
bootstrap CI); DETECTION (AUROC of each signal for "A is wrong"); calibration (ECE); selective accuracy when abstaining
on the riskiest answers.

FREE-TIER FRIENDLY: every call is cached (rerun = resume), calls are paced (--rpm), the run stops cleanly at --daily-cap or
when Google reports the quota is exhausted, and the exact number of live calls needed is printed before starting.

Usage (project root, GEMINI_API_KEY in .env):
    python -m experiments.answer_level_benchmark --n 20 --arms A D1 --consistency-questions 0     # pilot, ~40 calls
    python -m experiments.answer_level_benchmark --n 60 --consistency-questions 0                 # all arms, ~420 calls
    python -m experiments.answer_level_benchmark --n 100 --arms A D1 M1 RARR --consistency-questions 0   # cheaper set
    python -m experiments.answer_level_benchmark --analyze-only                                    # no Gemini calls
    python -m experiments.answer_level_benchmark --simulate --n 60                                 # offline code check (NOT a result)

Caveats to state when reporting: Gemini may have seen SciFact during training (contamination); the engine's corpus is
SciFact only; small n -> wide confidence intervals; one LLM, true/false questions only.

SECOND DATASET: PubMedQA (--dataset pubmedqa). Questions are the official PQA-L yes/no questions (yes -> TRUE, no -> FALSE; "maybe" is
excluded because only TRUE/FALSE is scored). The engine is then the one trained on SciFact + the 1,000 PubMedQA abstracts
(models/improved/engine_pubmedqa.joblib, built automatically on first use in ~5 minutes), so the evidence arms CAN find the source
abstract of each question; this makes them easier than real open-domain use, and the report prints how often the source abstract was in the
top 3. D2 (engine alone) is not available for questions, and the 'evidence_disagreement' signal is dropped, because the engine's
SUPPORTS/REFUTES verdict only makes sense for statements. Gemini has probably seen PubMedQA in training.
    python -m experiments.answer_level_benchmark --dataset pubmedqa --n 20 --arms A D1       # pilot, 40 calls
    python -m experiments.answer_level_benchmark --dataset pubmedqa --simulate --n 40         # offline code check (NOT a result)
"""

import argparse
import functools
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXPERIMENTS_RESULTS_DIR  # noqa: E402

VERDICTS = ("TRUE", "FALSE", "UNSURE")
EPISTEMIC = ("HIGH", "MODERATE", "LOW", "UNCERTAIN")
GOLD_MAP = {"SUPPORTS": "TRUE", "REFUTES": "FALSE"}
ENGINE_MAP = {"SUPPORTS": "TRUE", "REFUTES": "FALSE", "NOT_ENOUGH_INFO": "UNSURE"}
ARM_ORDER = ["A", "M0", "M1", "D1", "RARR", "COVE", "D2"]
RUNNABLE_ARMS = ["A", "D1", "M0", "M1", "RARR", "COVE"]
ARM_NAMES = {"A": "Gemini alone", "M0": "Metacognitive review (no evidence)", "M1": "Metacognitive review (+evidence)",
             "D1": "Gemini + evidence", "RARR": "RARR-style revise", "COVE": "CoVe-lite", "D2": "Evidence engine alone"}
CALLS_PER_ARM = {"A": 1, "D1": 1, "M0": 1, "M1": 1, "RARR": 1, "COVE": 2}
RESULTS_DIR = Path(EXPERIMENTS_RESULTS_DIR)
SYSTEM = "You are a careful scientific fact-checker. Answer only with the requested JSON."
_JSON_VERDICT = ('{"verdict": "TRUE" | "FALSE" | "UNSURE", "confidence": <integer 0-100, your probability that your verdict is '
                 'correct>, "explanation": "<one or two sentences>"}')


# ----------------------------------------------------------------------------- prompts
_QUESTION_MODE = False  # True for PubMedQA: the "claim" is a yes/no research question
_QUESTION_NOTE = ("NOTE: the item below is a yes/no biomedical research QUESTION, not a statement. Read it as the claim 'the answer is YES': "
                  "TRUE means the literature supports YES, FALSE means it supports NO, UNSURE means the evidence is mixed or you cannot tell.\n")


def set_question_mode(on: bool) -> None:
    global _QUESTION_MODE
    _QUESTION_MODE = bool(on)


def _adapt(fn):
    """In question mode, prefix every prompt with the YES/NO -> TRUE/FALSE mapping and call the item a Question instead of a Claim."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        p = fn(*a, **k)
        return _QUESTION_NOTE + p.replace("\nClaim: ", "\nQuestion: ") if _QUESTION_MODE else p
    return wrapper


def _evidence_block(docs: List[Dict[str, Any]]) -> str:
    return "\n".join(f"[{i + 1}] {d.get('title', '')}: {d.get('selected_passage', '')}" for i, d in enumerate(docs)) or "(no relevant abstracts found)"


@_adapt
def prompt_alone(claim: str) -> str:
    return ("Decide whether the scientific claim below is TRUE or FALSE according to the scientific literature, or answer "
            f"UNSURE if you cannot tell.\nClaim: {claim}\nRespond with JSON only: {_JSON_VERDICT}")


@_adapt
def prompt_evidence(claim: str, docs: List[Dict[str, Any]]) -> str:
    return ("Decide whether the scientific claim below is TRUE or FALSE, or UNSURE. Retrieved abstract excerpts are provided; they may "
            "be irrelevant, so use them only if they actually address the claim, and say UNSURE if neither the excerpts nor your "
            f"knowledge settle it.\nClaim: {claim}\nRetrieved evidence:\n{_evidence_block(docs)}\nRespond with JSON only: {_JSON_VERDICT}")


def _draft(a: Dict[str, Any]) -> str:
    return f'verdict={a["verdict"]}, confidence={a["confidence"]:.0f}, explanation="{a.get("explanation", "")}"'


_REVIEW_FMT = ('Respond with JSON only: {"final_verdict": "TRUE" | "FALSE" | "UNSURE", "epistemic_confidence": "HIGH" | "MODERATE" | '
               '"LOW" | "UNCERTAIN", "confidence": <integer 0-100, probability your final verdict is correct>, "issues": ["<short problem>", ...]}')


@_adapt
def prompt_review(claim: str, a: Dict[str, Any], docs: Optional[List[Dict[str, Any]]] = None) -> str:
    """Metacognitive review of Gemini's own earlier answer; with docs it also checks the answer against the evidence."""
    ev = ("\nRetrieved evidence (may be irrelevant): compare your answer with it and flag unsupported or contradicted points.\n"
          f"{_evidence_block(docs)}\n") if docs is not None else "\n"
    return ("Review your own earlier answer to a fact-checking question critically. Look for unsupported assumptions, missing knowledge "
            f"or ways it could be wrong; do not simply defend it.\nClaim: {claim}\nYour earlier answer: {_draft(a)}{ev}{_REVIEW_FMT}")


@_adapt
def prompt_rarr(claim: str, a: Dict[str, Any], docs: List[Dict[str, Any]]) -> str:
    return ("Research-and-revise. A draft answer to a fact-checking question is shown with retrieved evidence. Keep the draft verdict unless "
            "the evidence clearly contradicts it (then change it) or clearly shows it cannot be supported (then UNSURE). The evidence "
            f"may be irrelevant.\nClaim: {claim}\nDraft answer: {_draft(a)}\nRetrieved evidence:\n{_evidence_block(docs)}\n"
            f'Respond with JSON only: {_JSON_VERDICT[:-1]}, "changed": true | false}}')


@_adapt
def prompt_cove_questions(claim: str) -> str:
    return ("Write 3 short, independent factual questions whose answers would help verify whether this scientific claim is true. "
            f'Do not answer them.\nClaim: {claim}\nRespond with JSON only: {{"questions": ["...", "...", "..."]}}')


@_adapt
def prompt_cove_verify(claim: str, questions: List[str]) -> str:
    qs = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    return ("Answer each question below briefly and independently from your scientific knowledge. Then, using ONLY your answers, decide "
            f"whether the claim is TRUE, FALSE or UNSURE.\nClaim: {claim}\nQuestions:\n{qs}\n"
            f'Respond with JSON only: {_JSON_VERDICT[:-1]}, "answers": ["..."]}}')


# ----------------------------------------------------------------------------- parsing
def _load_json(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):] if "{" in raw else raw
    try:
        d = json.loads(raw)
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def parse_answer(text: str, verdict_key: str = "verdict") -> Optional[Dict[str, Any]]:
    d = _load_json(text)
    if d is None:
        return None
    try:
        v = str(d.get(verdict_key, "")).strip().upper()
        if v not in VERDICTS:
            return None
        out = {"verdict": v, "confidence": float(min(100.0, max(0.0, float(d.get("confidence", 50))))),
               "explanation": str(d.get("explanation", ""))[:400]}
        ep = str(d.get("epistemic_confidence", "")).strip().upper()
        if ep in EPISTEMIC:
            out["epistemic_confidence"] = ep
        if isinstance(d.get("issues"), list):
            out["n_issues"] = len(d["issues"])
        return out
    except Exception:
        return None


parse_review = functools.partial(parse_answer, verdict_key="final_verdict")


def parse_questions(text: str) -> Optional[Dict[str, Any]]:
    d = _load_json(text)
    qs = d.get("questions") if d else None
    if not isinstance(qs, list) or not (1 <= len(qs) <= 6) or not all(isinstance(q, str) and q.strip() for q in qs):
        return None
    return {"questions": [q.strip() for q in qs]}


# ----------------------------------------------------------------------------- rate-limit-aware LLM wrapper
class QuotaExhausted(Exception):
    pass


class CachedLLM:
    """Every successful call is appended to a JSONL cache, so a rerun resumes. Counts live calls against a daily cap."""

    def __init__(self, client: Any, cache_path: Path, rpm: float = 5.0, daily_cap: int = 100, max_attempts: int = 4,
                 sleep: Callable[[float], None] = time.sleep):
        self.client, self.cache_path, self.daily_cap, self.max_attempts, self.sleep = client, Path(cache_path), daily_cap, max_attempts, sleep
        self.min_gap = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.live_calls, self._last = 0, 0.0
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.cache[r["key"]] = r["parsed"]

    def _pace(self) -> None:
        wait = self.min_gap - (time.time() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = time.time()

    @staticmethod
    def _is_quota(err: Any) -> bool:
        e = str(err or "").lower()
        return any(s in e for s in ("429", "resource_exhausted", "quota", "rate limit"))

    def peek(self, key: str) -> Optional[Dict[str, Any]]:
        return self.cache.get(key)

    def call(self, key: str, prompt: str, temperature: Optional[float] = None, parser: Callable[[str], Optional[Dict[str, Any]]] = parse_answer) -> Optional[Dict[str, Any]]:
        if key in self.cache:
            return self.cache[key]
        rate_hits = 0
        for attempt in range(self.max_attempts):
            if self.live_calls >= self.daily_cap:
                raise QuotaExhausted(f"daily cap of {self.daily_cap} calls reached")
            self._pace()
            self.live_calls += 1
            res = self.client.generate_content(prompt=prompt, system_instruction=SYSTEM, response_mime_type="application/json", temperature=temperature)
            if res.get("status") == "SUCCESS":
                parsed = parser(res.get("text", ""))
                if parsed is not None:
                    self.cache[key] = parsed
                    self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "parsed": parsed}) + "\n")
                    return parsed
                continue  # unparsable reply: retry
            if self._is_quota(res.get("error")):
                rate_hits += 1
                if rate_hits >= 2:
                    raise QuotaExhausted("Google reported the quota is exhausted (per-day limit?)")
                self.sleep(65)  # likely the per-minute limit: wait it out once
                continue
            self.sleep(2.0 * (attempt + 1))
        return None


# ----------------------------------------------------------------------------- questions + call planning
def select_questions(n: int, seed: int = 0, split: str = "dev") -> List[Dict[str, Any]]:
    from src.improved_engine import claim_labels, load_claims

    lab = claim_labels(split)
    pools: Dict[str, List[Dict[str, Any]]] = {"SUPPORTS": [], "REFUTES": []}
    for c in load_claims(split):
        if lab[c["id"]] in pools:
            pools[lab[c["id"]]].append({"id": c["id"], "claim": c["claim"], "gold": GOLD_MAP[lab[c["id"]]]})
    total = sum(len(v) for v in pools.values())
    n = min(n, total)
    rng = random.Random(seed)
    chosen: List[Dict[str, Any]] = []
    for k, items in pools.items():
        chosen += rng.sample(items, min(round(n * len(items) / total), len(items)))
    return sorted(chosen, key=lambda q: q["id"])


def select_pubmedqa_questions(n: int, seed: int = 0, split: str = "test") -> List[Dict[str, Any]]:
    """Stratified sample of PQA-L yes/no questions ('maybe' excluded). The question text is stored under 'claim' so the rest of the
    benchmark is shared; 'doc_id' is the question's source abstract in the PubMedQA-enabled corpus."""
    from src.pubmedqa import LABEL_TO_GOLD, load_pubmedqa

    pools: Dict[str, List[Dict[str, Any]]] = {"TRUE": [], "FALSE": []}
    for r in load_pubmedqa(split):
        g = LABEL_TO_GOLD.get(r["label"])
        if g:
            pools[g].append({"id": r["id"], "claim": r["question"], "gold": g, "doc_id": r["doc_id"]})
    total = sum(len(v) for v in pools.values())
    n = min(n, total)
    rng = random.Random(seed)
    chosen: List[Dict[str, Any]] = []
    for items in pools.values():
        chosen += rng.sample(items, min(round(n * len(items) / total), len(items)))
    return sorted(chosen, key=lambda q: q["id"])


def planned_keys(questions: List[Dict[str, Any]], arms: List[str], consistency_questions: int, consistency_k: int) -> List[str]:
    keys: List[str] = []
    for qi, q in enumerate(questions):
        i = q["id"]
        keys.append(f"A:{i}")
        keys += [f"{a}:{i}" for a in arms if a in ("D1", "M0", "M1", "RARR")]
        if "COVE" in arms:
            keys += [f"COVE_Q:{i}", f"COVE_V:{i}"]
        if qi < consistency_questions:
            keys += [f"S{k}:{i}" for k in range(consistency_k)]
    return keys


# ----------------------------------------------------------------------------- analysis
def _verdict(row: Dict[str, Any], arm: str) -> Optional[str]:
    if arm == "D2":
        return ENGINE_MAP.get((row.get("engine") or {}).get("label"))
    r = row.get(arm)
    return r["verdict"] if r else None


def arm_summary(rows: List[Dict[str, Any]], arm: str) -> Dict[str, Any]:
    rs = [r for r in rows if _verdict(r, arm) is not None]
    n = len(rs)
    ans = [r for r in rs if _verdict(r, arm) != "UNSURE"]
    correct = sum(_verdict(r, arm) == r["gold"] for r in ans)
    wrong = len(ans) - correct
    return {"n": n, "answered": len(ans), "abstained": n - len(ans), "correct": correct, "hallucinated": wrong,
            "accuracy_on_answered": round(correct / len(ans), 4) if ans else None,
            "accuracy_overall": round(correct / n, 4) if n else None,
            "hallucination_rate_overall": round(wrong / n, 4) if n else None}


def _is_wrong(r: Dict[str, Any], arm: str) -> Optional[bool]:
    v = _verdict(r, arm)
    return None if v is None or v == "UNSURE" else (v != r["gold"])


def paired_mitigation(rows: List[Dict[str, Any]], base: str, other: str, n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    rs = [r for r in rows if _verdict(r, base) is not None and _verdict(r, other) is not None]
    fixed = sum(_is_wrong(r, base) is True and _verdict(r, other) == r["gold"] for r in rs)
    broken = sum(_verdict(r, base) == r["gold"] and _is_wrong(r, other) is True for r in rs)
    wb = np.array([_is_wrong(r, base) is True for r in rs], float)
    wo = np.array([_is_wrong(r, other) is True for r in rs], float)
    res: Dict[str, Any] = {"n_paired": len(rs), "fixed": int(fixed), "broken": int(broken), "net_fixed": int(fixed - broken)}
    if len(rs) >= 5:
        rng = np.random.default_rng(seed)
        d = [(wo[i] - wb[i]).mean() for i in (rng.integers(0, len(rs), len(rs)) for _ in range(n_boot))]
        res["hallucination_rate_change"] = {"mean": round(float((wo - wb).mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
    return res


def _auroc(y: np.ndarray, s: np.ndarray, n_boot: int = 500, seed: int = 0) -> Optional[Dict[str, Any]]:
    if len(y) < 10 or len(set(y.tolist())) < 2:
        return None
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) == 2:
            boots.append(roc_auc_score(y[i], s[i]))
    return {"auroc": round(float(roc_auc_score(y, s)), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)] if boots else None, "n": int(len(y)), "n_wrong": int(y.sum())}


def _review_risk(rv: Optional[Dict[str, Any]]) -> Optional[float]:
    """Higher = the reviewer itself considers its answer riskier (epistemic category first, then 100 - confidence)."""
    if not rv:
        return None
    rank = EPISTEMIC.index(rv.get("epistemic_confidence", "MODERATE"))
    return rank * 100.0 + (100.0 - rv["confidence"])


def _opposite_prob(r: Dict[str, Any]) -> float:
    p = (r.get("engine") or {}).get("probs", {})
    return p.get("REFUTES", 0.0) if r["A"]["verdict"] == "TRUE" else p.get("SUPPORTS", 0.0)


def _consistency_risk(r: Dict[str, Any]) -> Optional[float]:
    if not r.get("samples"):
        return None
    return 1.0 - float(np.mean([s["verdict"] == r["A"]["verdict"] for s in r["samples"]] + [1.0]))


def _changed(arm: str) -> Callable[[Dict[str, Any]], Optional[float]]:
    return lambda r: None if not r.get(arm) else float(r[arm]["verdict"] != r["A"]["verdict"])


SIGNALS: Dict[str, Callable[[Dict[str, Any]], Optional[float]]] = {
    "stated_confidence_(low=risky)": lambda r: 100.0 - r["A"]["confidence"],
    "evidence_disagreement": _opposite_prob,
    "self_consistency_(subset)": _consistency_risk,
    "metacog_review_no_evidence_risk": lambda r: _review_risk(r.get("M0")),
    "metacog_review_with_evidence_risk": lambda r: _review_risk(r.get("M1")),
    "metacog_no_evidence_changed_verdict": _changed("M0"),
    "metacog_with_evidence_changed_verdict": _changed("M1"),
    "rarr_changed_verdict": _changed("RARR"),
    "cove_disagrees_with_A": _changed("COVE"),
}
ALWAYS = {"stated_confidence_(low=risky)", "evidence_disagreement"}


def detection_signals(rows: List[Dict[str, Any]], skip: tuple = ()) -> Dict[str, Any]:
    """AUROC for predicting 'A's verdict is wrong' (higher score = more likely wrong). Signals without data are omitted."""
    rs = [r for r in rows if r.get("A") and r["A"]["verdict"] != "UNSURE"]
    if not rs:
        return {}
    y = np.array([r["A"]["verdict"] != r["gold"] for r in rs], int)
    out: Dict[str, Any] = {}
    for name, fn in SIGNALS.items():
        if name in skip:
            continue
        vals = [fn(r) for r in rs]
        idx = [i for i, v in enumerate(vals) if v is not None]
        if not idx and name not in ALWAYS:
            continue
        out[name] = _auroc(y[idx], np.array([vals[i] for i in idx], float)) if idx else None

    def cv_combined(feature_fns, label):
        keep = [i for i, r in enumerate(rs) if all(f(r) is not None for f in feature_fns)]
        if len(keep) < 20 or y[keep].sum() < 5 or (len(keep) - y[keep].sum()) < 5:
            return None
        X = np.array([[f(rs[i]) for f in feature_fns] for i in keep], float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        k = int(min(5, y[keep].sum(), len(keep) - y[keep].sum()))
        p = cross_val_predict(LogisticRegression(class_weight="balanced"), X, y[keep], cv=StratifiedKFold(k, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        out[label] = _auroc(y[keep], p)
        return p if len(keep) == len(rs) else None

    def pick(names):
        return [SIGNALS[n] for n in names if n not in skip]

    basic = None if "evidence_disagreement" in skip else cv_combined(pick(["stated_confidence_(low=risky)", "evidence_disagreement"]), "combined_confidence+evidence_(cross-validated)")
    cv_combined(pick(["stated_confidence_(low=risky)", "evidence_disagreement", "metacog_review_no_evidence_risk", "metacog_review_with_evidence_risk"]),
                "combined_with_metacognition_(cross-validated)")
    if basic is not None:
        out["_combined_scores"] = basic.tolist()
    return out


def ece(rows: List[Dict[str, Any]], arm: str = "A", bins: int = 5) -> Optional[float]:
    rs = [r for r in rows if r.get(arm) and r[arm]["verdict"] != "UNSURE"]
    if len(rs) < 10:
        return None
    conf = np.array([r[arm]["confidence"] / 100.0 for r in rs])
    ok = np.array([r[arm]["verdict"] == r["gold"] for r in rs], float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0)) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return round(float(total), 4)


def selective_accuracy(rows: List[Dict[str, Any]], scores: List[float], levels=(1.0, 0.8, 0.6)) -> Dict[str, Any]:
    rs = [r for r in rows if r.get("A") and r["A"]["verdict"] != "UNSURE"]
    if len(rs) != len(scores):
        return {}
    ok = np.array([r["A"]["verdict"] == r["gold"] for r in rs], float)
    order = np.argsort(np.array(scores))  # least risky first
    return {f"coverage_{int(l * 100)}%": round(float(ok[order[: max(1, int(round(l * len(rs))))]].mean()), 4) for l in levels}


def analyze(rows: List[Dict[str, Any]], skip: tuple = ()) -> Dict[str, Any]:
    det = detection_signals(rows, skip)
    comb = det.pop("_combined_scores", None)
    arms = {a: arm_summary(rows, a) for a in ARM_ORDER}
    res: Dict[str, Any] = {
        "n_questions_with_answer_A": sum(1 for r in rows if r.get("A")),
        "arms": arms,
        "mitigation_vs_A": {a: paired_mitigation(rows, "A", a) for a in ARM_ORDER if a != "A" and arms[a]["n"] > 0},
        "detection_of_A_errors": det,
        "ece_by_arm": {a: ece(rows, a) for a in ("A", "M0", "M1", "D1", "RARR", "COVE") if arms[a]["n"] > 0},
    }
    if comb is not None:
        res["selective_accuracy_of_A_by_combined_risk"] = selective_accuracy(rows, comb)
    return res


def print_report(res: Dict[str, Any], simulated: bool) -> None:
    if simulated:
        print("\n" + "!" * 78 + "\n!! SIMULATED LLM -- this only tests the code. These are NOT results. !!\n" + "!" * 78)
    print("\nARM SUMMARY (verdict vs gold; UNSURE = abstain)")
    print(f"{'arm':5s} {'description':34s} {'n':>4s} {'answered':>9s} {'acc|ans':>8s} {'halluc.':>8s} {'rate':>6s}")
    for a in ARM_ORDER:
        s = res["arms"][a]
        if s["n"]:
            acc = "-" if s["accuracy_on_answered"] is None else f"{s['accuracy_on_answered']:.3f}"
            print(f"{a:5s} {ARM_NAMES[a]:34s} {s['n']:4d} {s['answered']:9d} {acc:>8s} {s['hallucinated']:8d} {s['hallucination_rate_overall']:6.3f}")
    print("\nMITIGATION vs Gemini alone (fixed = wrong->right, broken = right->wrong)")
    for a, m in res["mitigation_vs_A"].items():
        ch = m.get("hallucination_rate_change")
        print(f"  {a:5s} fixed {m['fixed']:3d}  broken {m['broken']:3d}  net {m['net_fixed']:+4d}  (n={m['n_paired']})" + (f"   hallucination-rate change {ch['mean']:+.3f}  95% CI {ch['ci95']}" if ch else ""))
    print("\nDETECTION: AUROC for 'Gemini-alone answer is wrong' (0.5 = chance, 1.0 = perfect)")
    for k, v in res["detection_of_A_errors"].items():
        print(f"  {k:48s} " + ("n/a (too few errors)" if v is None else f"{v['auroc']:.3f}  CI {v['ci95']}  (n={v['n']}, wrong={v['n_wrong']})"))
    print("\nECE (calibration error of stated confidence, lower = better):", res["ece_by_arm"])
    if res.get("dataset") == "pubmedqa":
        print(f"\nPUBMEDQA NOTES: split={res.get('pubmedqa_split')}; 'maybe' questions excluded; source abstract was in the retrieved top 3 for "
              f"{res.get('gold_abstract_in_top3_rate')} of questions ({res.get('n_scope_gated')} questions were flagged out-of-scope by the gate); "
              "D2 and 'evidence_disagreement' are not computed for questions. The source abstract is in the corpus, so evidence arms are favoured.")
    if "selective_accuracy_of_A_by_combined_risk" in res:
        print("Selective accuracy of A when abstaining on the riskiest answers:", res["selective_accuracy_of_A_by_combined_risk"])


# ----------------------------------------------------------------------------- simulation (code check only)
class SimulatedClient:
    """Stand-in for Gemini that knows the truth and answers 'plausibly'. FOR CODE TESTING ONLY."""

    is_mock_mode = False

    def __init__(self, truth: Dict[str, str], seed: int = 0):
        self.truth, self.rng = truth, random.Random(seed)

    def _reply(self, **d):
        return {"status": "SUCCESS", "error": None, "latency_s": 0.0, "text": json.dumps(d)}

    def generate_content(self, prompt, system_instruction=None, response_schema=None, response_mime_type=None, temperature=None):
        if "Write 3 short, independent factual questions" in prompt:
            return self._reply(questions=["Q1?", "Q2?", "Q3?"])
        claim = re.search(r"(?:Claim|Question): (.*)\n", prompt).group(1)
        gold, flip = self.truth[claim], (lambda g: "FALSE" if g == "TRUE" else "TRUE")
        has_ev = "Retrieved evidence" in prompt
        if "Review your own earlier answer" in prompt:
            prev = re.search(r"verdict=(\w+)", prompt).group(1)
            wrong = prev != gold
            p_low = (0.7 if has_ev else 0.5) if wrong else 0.25
            low = self.rng.random() < p_low
            fixed = wrong and self.rng.random() < (0.4 if has_ev else 0.15)
            return self._reply(final_verdict=gold if fixed else prev, epistemic_confidence="LOW" if low else "HIGH", confidence=int(self.rng.gauss(45 if low else 80, 8)), issues=["x"] * (2 if low else 0))
        if "Research-and-revise" in prompt:
            prev = re.search(r"verdict=(\w+)", prompt).group(1)
            wrong = prev != gold
            v = gold if (wrong and self.rng.random() < 0.45) else (flip(gold) if (not wrong and self.rng.random() < 0.05) else prev)
            return self._reply(verdict=v, confidence=70, explanation="sim", changed=v != prev)
        p_ok = 0.82 if has_ev else (0.72 if "Answer each question below" in prompt else 0.70)
        ok = self.rng.random() < (p_ok if temperature is None else p_ok - 0.1)
        verdict = gold if ok else flip(gold)
        if self.rng.random() < 0.08:
            verdict = "UNSURE"
        return self._reply(verdict=verdict, confidence=int(min(99, max(5, self.rng.gauss(78 if ok else 66, 12)))), explanation="simulated")


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["scifact", "pubmedqa"], default="scifact", help="scifact: SUPPORTS/REFUTES dev claims; pubmedqa: PQA-L yes/no questions")
    ap.add_argument("--pubmedqa-split", choices=["test", "dev", "all"], default="test", help="PubMedQA split to sample from (official test = 500 questions)")
    ap.add_argument("--n", type=int, default=60, help="questions (stratified sample of the 188 SUPPORTS/REFUTES dev claims, or of the PubMedQA yes/no questions)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=RUNNABLE_ARMS, choices=RUNNABLE_ARMS, help="which Gemini arms to run (A is always run)")
    ap.add_argument("--rpm", type=float, default=5.0, help="max requests per minute (free tier: keep low)")
    ap.add_argument("--daily-cap", type=int, default=100, help="stop after this many live Gemini calls in one run")
    ap.add_argument("--consistency-questions", type=int, default=0, help="how many questions also get resampled answers (K calls each)")
    ap.add_argument("--consistency-k", type=int, default=3)
    ap.add_argument("--analyze-only", action="store_true", help="no Gemini calls: analyse what is already cached")
    ap.add_argument("--simulate", action="store_true", help="use a simulated LLM (code check only; not a result)")
    args = ap.parse_args(argv)
    arms = sorted(set(args.arms) | {"A"}, key=RUNNABLE_ARMS.index)
    pqa = args.dataset == "pubmedqa"
    set_question_mode(pqa)  # always set, so a PubMedQA run can never leak question-style prompts into a SciFact run
    if pqa:
        os.environ["USE_PUBMEDQA_CORPUS"] = "1"  # selects the engine that has the PubMedQA abstracts (get_improved_engine reloads if the engine file differs)

    tag = ("SIMULATED_" if args.simulate else "") + ("pubmedqa_" if pqa else "")
    cache_path = RESULTS_DIR / f"{tag}answer_benchmark_cache.jsonl"
    questions = select_pubmedqa_questions(args.n, args.seed, args.pubmedqa_split) if pqa else select_questions(args.n, args.seed)
    if args.analyze_only:
        llm = CachedLLM(None, cache_path, rpm=0, daily_cap=0)
    else:
        if args.simulate:
            client = SimulatedClient({q["claim"]: q["gold"] for q in questions}, args.seed)
        else:
            from src.answer_generator import get_client_manager
            client = get_client_manager()
            if client.is_mock_mode:
                sys.exit("No working GEMINI_API_KEY (mock mode). Put your key in .env, or use --simulate for a code check.")
        llm = CachedLLM(client, cache_path, args.rpm, 10 ** 9 if args.simulate else args.daily_cap, sleep=(lambda s: None) if args.simulate else time.sleep)
        keys = planned_keys(questions, arms, args.consistency_questions, args.consistency_k)
        todo = [k for k in keys if k not in llm.cache]
        cap_note = "" if args.simulate else f" With --daily-cap {args.daily_cap} that is about {math.ceil(len(todo) / max(1, args.daily_cap))} run(s) (one per day on a tight free tier)."
        print(f"Plan: {len(questions)} questions, arms {arms}: {len(keys)} calls in total, {len(keys) - len(todo)} already cached, {len(todo)} live calls needed.{cap_note}", flush=True)

    from src.improved_engine import get_improved_engine
    engine = get_improved_engine()

    def ask(key, prompt_fn, temperature=None, parser=parse_answer):
        return llm.peek(key) if args.analyze_only else llm.call(key, prompt_fn(), temperature, parser)

    rows: List[Dict[str, Any]] = []
    stopped = None
    for qi, q in enumerate(questions):
        i, claim = q["id"], q["claim"]
        row: Dict[str, Any] = {"id": i, "claim": claim, "gold": q["gold"]}
        try:
            row["A"] = ask(f"A:{i}", lambda: prompt_alone(claim))
            ev = engine.verify(claim, top_k=3)
            docs = ev["retrieved_documents"]
            if pqa:  # SUPPORTS/REFUTES/NEI of a QUESTION is meaningless: keep only retrieval diagnostics
                row["engine"] = {"label": None, "probs": {}, "certified": None}
                row["gold_doc_id"] = q["doc_id"]
                row["gold_doc_in_top3"] = q["doc_id"] in {d["doc_id"] for d in docs}
                row["gated_out_of_scope"] = bool(ev.get("out_of_scope"))
            else:
                row["engine"] = {"label": ev["predicted_label"], "probs": ev["class_probabilities"], "certified": (ev.get("conformal") or {}).get("certified_supported")}
            if row["A"] is not None:
                if "D1" in arms:
                    row["D1"] = ask(f"D1:{i}", lambda: prompt_evidence(claim, docs))
                if "M0" in arms:
                    row["M0"] = ask(f"M0:{i}", lambda: prompt_review(claim, row["A"]), parser=parse_review)
                if "M1" in arms:
                    row["M1"] = ask(f"M1:{i}", lambda: prompt_review(claim, row["A"], docs), parser=parse_review)
                if "RARR" in arms:
                    row["RARR"] = ask(f"RARR:{i}", lambda: prompt_rarr(claim, row["A"], docs))
                if "COVE" in arms:
                    cq = ask(f"COVE_Q:{i}", lambda: prompt_cove_questions(claim), parser=parse_questions)
                    if cq:
                        row["COVE"] = ask(f"COVE_V:{i}", lambda: prompt_cove_verify(claim, cq["questions"]))
                if qi < args.consistency_questions:
                    row["samples"] = [s for s in (ask(f"S{k}:{i}", lambda: prompt_alone(claim), 1.0) for k in range(args.consistency_k)) if s]
        except QuotaExhausted as e:
            stopped = str(e)
            rows.append(row)
            break
        rows.append(row)
        if not args.analyze_only and (qi + 1) % 5 == 0:
            print(f"  {qi + 1}/{len(questions)} questions processed, {llm.live_calls} live calls so far", flush=True)

    rows = [r for r in rows if r.get("A")]
    res = analyze(rows, skip=("evidence_disagreement",) if pqa else ())
    if pqa:
        res.update({"dataset": "pubmedqa", "pubmedqa_split": args.pubmedqa_split, "excluded_maybe_label": True,
                    "gold_abstract_in_top3_rate": round(float(np.mean([r.get("gold_doc_in_top3", False) for r in rows])), 3) if rows else None,
                    "n_scope_gated": sum(bool(r.get("gated_out_of_scope")) for r in rows)})
    res.update({"simulated": args.simulate, "arms_run": arms, "n_requested": len(questions), "stopped_early": stopped, "live_calls_this_run": llm.live_calls, "rows": rows})
    out = RESULTS_DIR / f"{tag}answer_benchmark_results.json"  # PubMedQA runs write pubmedqa_answer_benchmark_*.json (SciFact files are never touched)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print_report(res, args.simulate)
    if stopped:
        print(f"\nSTOPPED EARLY: {stopped}. Progress is saved; rerun the SAME command later (after midnight Pacific time) to continue.")
    print(f"\nProcessed {len(rows)}/{len(questions)} questions; {llm.live_calls} live calls this run. Saved: {out}")


if __name__ == "__main__":
    main()
