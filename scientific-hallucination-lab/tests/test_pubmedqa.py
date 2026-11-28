"""Tests for the PubMedQA integration (loader, split, corpus conversion, question-style prompts, benchmark mode)."""

import json
from pathlib import Path

import pytest

from experiments import answer_level_benchmark as bench
from src import pubmedqa as pq
from src.config import CORPUS_DIR


def test_loader_counts_and_official_split():
    allr = pq.load_pubmedqa("all")
    assert len(allr) == 1000 and len({r["id"] for r in allr}) == 1000
    labels = [r["label"] for r in allr]
    assert (labels.count("yes"), labels.count("no"), labels.count("maybe")) == (552, 338, 110)
    test, dev = pq.load_pubmedqa("test"), pq.load_pubmedqa("dev")
    assert len(test) == 500 and len(dev) == 500 and not {r["id"] for r in test} & {r["id"] for r in dev}
    gt = json.load(open(Path(pq.PUBMEDQA_DIR) / "test_ground_truth.json", encoding="utf-8"))
    assert {r["id"] for r in test} == set(gt) and all(gt[r["id"]] == r["label"] for r in test)
    with pytest.raises(ValueError):
        pq.load_pubmedqa("train")


def test_corpus_docs_schema_ids_and_no_title_leak():
    docs = pq.corpus_docs()
    assert len(docs) == 1000 and len({d["doc_id"] for d in docs}) == 1000
    sci = {json.loads(l)["doc_id"] for l in open(Path(CORPUS_DIR) / "corpus.jsonl", encoding="utf-8") if l.strip()}
    assert all(isinstance(d["doc_id"], int) and d["doc_id"] >= pq.DOC_ID_OFFSET for d in docs) and not sci & {d["doc_id"] for d in docs}
    assert all(d["title"] == "" and d["abstract"] and all(isinstance(x, str) and x.strip() for x in d["abstract"]) for d in docs)
    by_pmid = {r["pmid"]: r for r in pq.load_pubmedqa("all")}
    assert all(d["doc_id"] == pq.DOC_ID_OFFSET + d["pmid"] and by_pmid[d["pmid"]]["doc_id"] == d["doc_id"] for d in docs)


def test_conclusions_are_not_in_the_indexed_abstracts():
    """PubMedQA contexts exclude the conclusion; allow a tiny number of records where the abstract repeats it (checked: 5 of 1000)."""
    import re
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    leaks = sum(norm(r["long_answer"])[:60] in norm(" ".join(r["contexts"])) for r in pq.load_pubmedqa("all") if r["long_answer"])
    assert leaks <= 10


def test_switch_adds_abstracts_and_uses_a_separate_engine_file(monkeypatch):
    from src import improved_engine as ie

    monkeypatch.setenv("USE_PUBMEDQA_CORPUS", "0")
    assert len(ie.load_corpus()) == 5183 and ie.active_engine_path().name == "engine.joblib"
    monkeypatch.setenv("USE_PUBMEDQA_CORPUS", "1")
    assert len(ie.load_corpus()) == 6183 and ie.active_engine_path().name == "engine_pubmedqa.joblib"
    assert ie.ENGINE_PATH.name == "engine.joblib"  # the SciFact-only engine file is never overwritten by the PubMedQA one


def test_select_pubmedqa_questions_is_stratified_deterministic_and_excludes_maybe():
    qs = bench.select_pubmedqa_questions(60, seed=0, split="test")
    assert qs == bench.select_pubmedqa_questions(60, seed=0, split="test") and abs(len(qs) - 60) <= 1
    assert {q["gold"] for q in qs} == {"TRUE", "FALSE"}
    test_ids = {r["id"] for r in pq.load_pubmedqa("test")}
    labels = {r["id"]: r["label"] for r in pq.load_pubmedqa("all")}
    assert all(q["id"] in test_ids and labels[q["id"]] in ("yes", "no") and q["claim"].endswith("?") for q in qs)
    assert all(q["doc_id"] == pq.DOC_ID_OFFSET + int(q["id"]) for q in qs)
    share_true = sum(q["gold"] == "TRUE" for q in qs) / len(qs)
    assert 0.55 < share_true < 0.70  # PQA-L yes/(yes+no) = 552/890 = 0.62
    assert len(bench.select_pubmedqa_questions(10_000, split="test")) == 276 + 169


def test_question_mode_changes_prompts_only_when_on():
    claim = "Do statins reduce fractures?"
    a = {"verdict": "TRUE", "confidence": 80.0, "explanation": "x"}
    docs = [{"title": "", "selected_passage": "p"}]
    prompts = lambda: [bench.prompt_alone(claim), bench.prompt_evidence(claim, docs), bench.prompt_review(claim, a), bench.prompt_review(claim, a, docs),
                       bench.prompt_rarr(claim, a, docs), bench.prompt_cove_questions(claim), bench.prompt_cove_verify(claim, ["q"])]
    bench.set_question_mode(False)
    off = prompts()
    assert all("\nClaim: " in p and "QUESTION" not in p for p in off)
    bench.set_question_mode(True)
    try:
        on = prompts()
    finally:
        bench.set_question_mode(False)
    assert all(p.startswith("NOTE:") and "\nQuestion: " + claim in p and "\nClaim: " not in p and "YES" in p for p in on)
    assert prompts() == off  # reset works


def test_detection_skip_drops_engine_signal_only_when_asked():
    import random
    rng = random.Random(0)
    rows = []
    for i in range(60):
        v = "TRUE" if i % 2 else "FALSE"
        wrong = rng.random() < 0.4
        rows.append({"id": str(i), "gold": v if not wrong else ("FALSE" if v == "TRUE" else "TRUE"),
                     "A": {"verdict": v, "confidence": 70 + rng.random() * 25, "explanation": ""}, "engine": {"label": None, "probs": {}}})
    full = bench.detection_signals(rows)
    skipped = bench.detection_signals(rows, skip=("evidence_disagreement",))
    assert "evidence_disagreement" in full and "evidence_disagreement" not in skipped
    assert "combined_confidence+evidence_(cross-validated)" not in skipped and "_combined_scores" not in skipped
    assert "stated_confidence_(low=risky)" in skipped


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "models" / "improved" / "engine_pubmedqa.joblib").exists(),
                    reason="needs models/improved/engine_pubmedqa.joblib (python -m src.train_improved with USE_PUBMEDQA_CORPUS=1)")
def test_pubmedqa_benchmark_runs_end_to_end_with_simulated_llm(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_PUBMEDQA_CORPUS", "0")  # main() switches it on; monkeypatch restores the original afterwards
    monkeypatch.setenv("IMPROVED_AUTOTRAIN", "0")
    monkeypatch.setattr(bench, "RESULTS_DIR", tmp_path)
    try:
        bench.main(["--dataset", "pubmedqa", "--simulate", "--n", "24", "--arms", "A", "D1", "M1", "RARR"])
    finally:
        bench.set_question_mode(False)
    out = json.loads((tmp_path / "SIMULATED_pubmedqa_answer_benchmark_results.json").read_text())
    assert out["dataset"] == "pubmedqa" and out["simulated"] is True and out["excluded_maybe_label"] is True
    assert out["arms"]["D2"]["n"] == 0 and out["arms"]["A"]["n"] >= 20
    assert "evidence_disagreement" not in out["detection_of_A_errors"]
    assert 0.0 <= out["gold_abstract_in_top3_rate"] <= 1.0
    assert all(r["id"].isdigit() and "gold_doc_in_top3" in r for r in out["rows"])
