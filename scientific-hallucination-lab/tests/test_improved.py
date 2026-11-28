"""Tests for the improved evidence engine (retrieval, verifier, conformal gate, consistency, optional neural parts).

Fast unit tests use tiny synthetic corpora (no network, no GPU, no multi-minute training). The slow integration test
(real SciFact data, measured thresholds) runs only when RUN_SLOW_TESTS=1.
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from src.conformal import ConformalGate
from src.fast_bm25 import BM25
from src.hybrid_retriever import HybridRetriever
from src.improved_engine import ImprovedEngine, _blend_support, claim_features
from src.learned_verifier import LABELS, LearnedVerifier
from src.risk_scoring import calculate_risk_score
from src.scope_gate import ScopeGate
from src.semantic_consistency import _parse_labels, claim_consistency
from src.stance_features import stance_feats
from src.text_utils import light_stem, tokenize

TOPICS = {
    "cardio": ["heart", "blood pressure", "statin", "cholesterol", "artery"],
    "neuro": ["neuron", "synapse", "dopamine", "cortex", "memory"],
    "onco": ["tumor", "cancer", "chemotherapy", "metastasis", "oncogene"],
}


class FakeDense:
    """Deterministic stand-in for MedCPTDense (module level so it can be pickled)."""

    def score(self, claim):
        return np.random.default_rng(len(claim)).random(3 * 14)


try:
    from src.dense_medcpt import MedCPTDense as _MedCPT

    class _FakeMedCPT(_MedCPT):
        def _embed_query(self, text):
            return self._normalise(np.ones((1, 4)))[0]
except Exception:  # pragma: no cover
    _FakeMedCPT = None


def _tiny_corpus(n_per_topic=14):
    docs, did = [], 1
    rng = np.random.default_rng(0)
    for topic, words in TOPICS.items():
        for _ in range(n_per_topic):
            w = list(rng.choice(words, 4, replace=True))
            sents = [f"The {w[0]} and {w[1]} were studied in patients.", f"Treatment increased {w[2]} levels significantly.", f"No effect on {w[3]} was observed."]
            docs.append({"doc_id": did, "title": f"{topic} study {did} on {w[0]}", "abstract": sents})
            did += 1
    return docs


def _tiny_retriever(with_dense=None):
    docs = _tiny_corpus()
    r = HybridRetriever(docs, lsa_dims=8)
    if with_dense is not None:
        r.attach_dense(with_dense)
    recs = []
    for d in docs:
        word = d["title"].split()[-1]
        recs.append({"claim": f"{word} is affected by treatment", "gold_doc_ids": {d["doc_id"]}})
    r.fit(recs)
    return r, docs


def _tiny_verifier():
    pairs, g = [], 0
    for lab, tmpl in [("SUPPORTS", "Treatment increased {x} levels."), ("REFUTES", "No effect on {x} was observed."), ("NOT_ENOUGH_INFO", "Patients were recruited from clinics.")]:
        for k in range(14):
            g += 1
            x = ["heart", "tumor", "neuron", "memory", "cancer"][k % 5]
            sents = ["Patients were recruited from clinics.", tmpl.format(x=x), "Samples were stored."]
            gold = set() if lab == "NOT_ENOUGH_INFO" else {1}
            pairs.append({"claim": f"Treatment increases {x} levels.", "sentences": sents, "gold": gold, "label": lab, "group": g})
    return LearnedVerifier().fit(pairs)


# ------------------------------------------------------------------ text + BM25
def test_tokenizer_stems_and_drops_stopwords():
    assert tokenize("The increased levels of IL-6 were measured") == ["increas", "level", "il", "6", "measur"] or "increas" in tokenize("The increased levels of IL-6")
    assert light_stem("increases") == light_stem("increased") == "increas"
    assert "the" not in tokenize("the of and")


def test_fast_bm25_matches_rank_bm25():
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        pytest.skip("rank_bm25 not installed")
    corpus = [tokenize(d["title"] + " " + " ".join(d["abstract"])) for d in _tiny_corpus(6)]
    ref, ours = BM25Okapi(corpus), BM25(corpus)
    for q in (["heart", "statin"], ["tumor"], ["zzz"], ["neuron", "memory", "neuron"]):
        assert np.allclose(ref.get_scores(q), ours.scores(q))


# ------------------------------------------------------------------ retriever
def test_hybrid_retriever_finds_topic_and_rejects_nonsense():
    r, docs = _tiny_retriever()
    top = r.rank("statin and heart treatment", top_k=3)
    assert top and all(d["bm25_score"] > 0 for d in top)
    assert any("cardio" in r.documents[d["idx"]]["title"] for d in top)
    assert r.rank("zxqjk789 nonexistentscientificterm456") == []
    assert r.rank("") == []


def test_hybrid_retriever_accepts_dense_scorer_and_pickles():
    r, _ = _tiny_retriever(with_dense=FakeDense())
    assert any(True for _ in r.rank("heart statin", top_k=2))
    n_plain = _tiny_retriever()[0].featurize("heart statin")[1].shape[1]
    assert r.featurize("heart statin")[1].shape[1] == n_plain + 4  # raw, normalised, z-score, log-rank
    pickle.dumps(r)


# ------------------------------------------------------------------ verifier + engine
def test_stance_features_detect_negation_and_direction():
    names = ["c_neg", "c_inc", "c_dec", "c_hedge", "e_neg", "e_inc", "e_dec", "e_hedge", "c_dir", "e_dir", "dir_agree"]
    agree = dict(zip(names, stance_feats("Drug X increases expression.", "Drug X increased expression markedly.")))
    clash = dict(zip(names, stance_feats("Drug X increases expression.", "Drug X decreased expression markedly.")))
    assert agree["dir_agree"] == 1.0 and clash["dir_agree"] == -1.0
    assert stance_feats("A improves B", "There was no effect of A on B")[names.index("e_neg")] >= 1


def test_learned_verifier_returns_distribution_and_evidence():
    v = _tiny_verifier()
    out = v.predict_pair("Treatment increases heart levels.", ["Patients were recruited from clinics.", "Treatment increased heart levels.", "Samples were stored."])
    assert set(out["probs"]) == set(LABELS) and abs(sum(out["probs"].values()) - 1.0) < 1e-6
    assert len(out["evidence_idx"]) == 2 and out["evidence_text"]
    assert len(v.oof_evidence) == 42
    empty = v.predict_pair("anything", [])
    assert empty["probs"]["NOT_ENOUGH_INFO"] == 1.0


def test_engine_verify_schema_and_edge_cases():
    r, _ = _tiny_retriever()
    eng = ImprovedEngine(r, _tiny_verifier())
    out = eng.verify("statin lowers cholesterol in heart patients", top_k=3)
    for key in ("predicted_label", "confidence", "class_probabilities", "evidence_used", "model_version", "status", "retrieval_status", "retrieved_documents", "warnings"):
        assert key in out
    assert out["predicted_label"] in LABELS and 0.0 <= out["confidence"] <= 1.0
    for d in out["retrieved_documents"]:
        assert {"doc_id", "title", "bm25_score", "selected_passage", "full_abstract", "sentence_indices"} <= set(d)
    assert eng.verify("zxqjk789 nonexistentscientificterm456")["retrieval_status"] == "INSUFFICIENT_EVIDENCE"
    assert eng.verify("   ")["status"] == "INPUT_ERROR"


def test_claim_features_fixed_length():
    one = [{"verdict_probabilities": {"SUPPORTS": .6, "REFUTES": .1, "NOT_ENOUGH_INFO": .3}, "retrieval_score": .2, "bm25_score": 5.0}]
    assert claim_features([]).shape == claim_features(one).shape == claim_features(one * 3).shape


def test_blend_support_keeps_a_distribution():
    p = {"SUPPORTS": 0.2, "REFUTES": 0.3, "NOT_ENOUGH_INFO": 0.5}
    for w, mc in [(0.0, 0.9), (0.5, 0.9), (1.0, 0.1)]:
        q = _blend_support(p, mc, w)
        assert abs(sum(q.values()) - 1.0) < 1e-9 and all(v >= 0 for v in q.values())
    assert _blend_support(p, 0.9, 0.0) == p


# ------------------------------------------------------------------ conformal gate
def test_conformal_gate_guarantee_by_simulation():
    rng = np.random.default_rng(0)
    for alpha in (0.1, 0.2):
        accepted = []
        for _ in range(1500):
            gate = ConformalGate().fit(rng.beta(2, 5, size=100))
            accepted.append(gate.accept(rng.beta(2, 5), alpha))
        assert np.mean(accepted) <= alpha + 0.03  # finite-sample guarantee, small Monte-Carlo slack


def test_conformal_gate_refuses_when_calibration_too_small():
    assert ConformalGate().fit([0.1, 0.2, 0.3]).threshold(0.05) == float("inf")
    assert ConformalGate().threshold(0.1) == float("inf")
    assert not ConformalGate().fit([0.1, 0.2]).accept(0.99, 0.01)


# ------------------------------------------------------------------ self-consistency
class _StubLLM:
    is_mock_mode = False

    def __init__(self):
        self.calls = 0

    def generate_content(self, prompt, system_instruction=None, response_schema=None, response_mime_type=None, temperature=None):
        self.calls += 1
        if response_mime_type == "application/json":
            return {"status": "SUCCESS", "text": json.dumps({"labels": ["SUPPORTED", "SUPPORTED" if self.calls % 4 == 0 else "NOT_MENTIONED"]})}
        return {"status": "SUCCESS", "text": f"sample answer {self.calls}"}


def test_consistency_stable_vs_unstable_claims():
    claims = [{"claim_id": 1, "claim_text": "A."}, {"claim_id": 2, "claim_text": "B."}]
    out = claim_consistency(claims, "Q?", _StubLLM(), n_samples=4)
    assert out[1]["consistency"] == 1.0 and out[1]["entropy_bits"] == 0.0
    assert out[2]["consistency"] < 0.5 and out[2]["entropy_bits"] > 0


def test_consistency_is_skipped_in_mock_mode_and_on_bad_json():
    class Mock:
        is_mock_mode = True
    assert claim_consistency([{"claim_id": 1, "claim_text": "A."}], "Q?", Mock()) == {}
    assert _parse_labels("not json", 2) is None and _parse_labels('{"labels": ["SUPPORTED"]}', 2) is None
    assert _parse_labels('```json\n{"labels": ["SUPPORTED", "CONTRADICTED"]}\n```', 2) == ["SUPPORTED", "CONTRADICTED"]


def test_risk_scoring_uses_self_consistency_only_when_present():
    base = {"claim_id": 1, "claim_text": "x", "predicted_label": "NOT_ENOUGH_INFO", "confidence": 0.9, "retrieval_status": "SUCCESS", "retrieved_documents": [{"doc_id": 1}]}
    plain = calculate_risk_score([dict(base)])["evaluated_claims"][0]
    shaky = calculate_risk_score([dict(base, self_consistency=0.0)])["evaluated_claims"][0]
    stable = calculate_risk_score([dict(base, self_consistency=1.0)])["evaluated_claims"][0]
    assert shaky["risk_weight"] > plain["risk_weight"] == stable["risk_weight"]
    assert "self_consistency" not in plain


# ------------------------------------------------------------------ optional neural parts (no torch needed)
def test_finetune_data_helpers():
    from src.finetune_nli import class_weights, dev_report, split_train_val

    rows = [{"claim": f"c{i}", "evidence": "e", "label": i % 3, "group": i // 3, "doc_id": i} for i in range(60)]
    tr, va = split_train_val(rows, 0.2, seed=1)
    assert {r["group"] for r in tr}.isdisjoint({r["group"] for r in va}) and len(tr) + len(va) == 60
    assert len(class_weights(rows)) == 3
    probs = np.eye(3)[[r["label"] for r in rows]]
    rep = dev_report(rows, probs, {0, 1, 2})
    assert rep["all_dev_pairs"]["macro_f1"] == 1.0 and rep["papers_never_seen_in_train"]["n_pairs"] == 60 - 3


def test_neural_verifier_reports_unavailable_without_model(tmp_path):
    from src.neural_verifier import NeuralNLIVerifier

    assert not NeuralNLIVerifier.available(tmp_path)


def test_medcpt_cache_roundtrip_and_pickle_safety(tmp_path):
    from src.dense_medcpt import MedCPTDense

    emb = MedCPTDense._normalise(np.random.default_rng(0).random((5, 4)))
    d = _FakeMedCPT(emb, [10, 11, 12, 13, 14])
    assert d.score("q").shape == (5,)
    d.save(tmp_path / "e.npz")
    assert MedCPTDense.load(tmp_path / "e.npz", [10, 11, 12, 13, 14]).embeddings.shape == (5, 4)
    with pytest.raises(ValueError):
        MedCPTDense.load(tmp_path / "e.npz", [1, 2, 3, 4, 5])
    d._q_model = object()
    assert pickle.loads(pickle.dumps(d))._q_model is None  # torch models are never pickled


def test_pipeline_uses_legacy_components_when_baseline_is_explicit():
    from src.answer_generator import GeminiClientManager
    from src.pipeline import ScientificHallucinationPipeline

    cm = GeminiClientManager()
    cm._is_mock_mode = True
    assert ScientificHallucinationPipeline(verifier_model="baseline", client_manager=cm)._get_engine() is None
    assert ScientificHallucinationPipeline(verifier_model="auto", client_manager=cm, use_improved=False)._get_engine() is None


# ------------------------------------------------------------------ slow: real SciFact data (RUN_SLOW_TESTS=1)
def test_slow_real_data_meets_measured_thresholds():
    if os.getenv("RUN_SLOW_TESTS") != "1":
        pytest.skip("set RUN_SLOW_TESTS=1 (loads/trains the real engine; first run can take ~4 minutes)")
    from src.improved_engine import claim_labels, get_improved_engine, load_claims, retrieval_records
    from sklearn.metrics import f1_score

    eng = get_improved_engine()
    r = eng.retriever.evaluate(retrieval_records("dev"))
    assert r["Recall@5"] >= 0.75 and r["MRR@5"] >= 0.60  # measured: ~0.81 / ~0.67
    claims, lab = load_claims("dev"), claim_labels("dev")
    y = [lab[c["id"]] for c in claims]
    pred = [eng.verify(c["claim"])["predicted_label"] for c in claims]
    assert f1_score(y, pred, average="macro") >= 0.45  # measured ~0.56 (legacy pipeline: 0.22)


# ------------------------------------------------------------------ out-of-scope gate
OFF_TOPIC = ["quicksort algorithm complexity", "jupiter planet orbit", "football world cup final", "bitcoin blockchain ledger", "eiffel tower paris",
             "python garbage collection memory", "federal reserve interest rate", "marathon distance kilometres", "chess board squares", "solar panels electricity"]


def _tiny_gate():
    r, _ = _tiny_retriever()
    in_scope = [f"{w} treatment effect in {t} patients" for t, ws in TOPICS.items() for w in ws for _ in range(2)]
    return r, ScopeGate(alpha=0.05).fit(r, in_scope, OFF_TOPIC)


def test_scope_gate_separates_clear_cases_on_tiny_corpus():
    r, gate = _tiny_gate()
    off_hits = sum(gate.out_of_scope(gate.score(r, c)) for c in ["quicksort sorting algorithm", "jupiter saturn planets", "olympic football tournament"])
    on_hits = sum(gate.out_of_scope(gate.score(r, c)) for c in ["statin lowers cholesterol in heart patients", "dopamine synapse memory cortex", "tumor chemotherapy metastasis"])
    assert off_hits == 3 and on_hits <= 1  # toy corpus: a 5% target is noisy, so allow one false abstain
    assert gate.n_in_scope == 30 and gate.n_off_topic == 10


def test_engine_abstains_out_of_scope_and_can_be_switched_off():
    r, gate = _tiny_gate()
    eng = ImprovedEngine(r, _tiny_verifier())
    eng.scope_gate = gate
    out = eng.verify("quicksort sorting algorithm complexity")
    assert out["out_of_scope"] is True and out["predicted_label"] == "NOT_ENOUGH_INFO" and out["status"] == "INSUFFICIENT_EVIDENCE"
    assert out["retrieved_documents"] == [] and out["warnings"]
    ok = eng.verify("statin lowers cholesterol in heart patients")
    assert ok["out_of_scope"] is False and ok["status"] == "SUCCESS"
    os.environ["IMPROVED_SCOPE_GATE"] = "0"
    try:
        assert eng.verify("quicksort sorting algorithm complexity").get("out_of_scope") is not True
    finally:
        os.environ["IMPROVED_SCOPE_GATE"] = "1"


def test_offtopic_claims_file_is_well_formed_and_disjoint_from_scifact():
    from src.improved_engine import load_claims
    from src.config import DATA_DIR

    rows = [json.loads(l) for l in open(Path(DATA_DIR) / "offtopic_claims.jsonl", encoding="utf-8") if l.strip()]
    claims = [r["claim"] for r in rows]
    assert len(claims) >= 50 and len(set(claims)) == len(claims)
    assert {r["split"] for r in rows} == {"select", "test"} and all(r["category"] for r in rows)
    scifact = {c["claim"].lower() for s in ("train", "dev") for c in load_claims(s)}
    assert not scifact & {c.lower() for c in claims}
