"""Fine-tune a transformer NLI verifier on PIPELINE-REALISTIC SciFact pairs (needs torch + transformers; GPU recommended).

Why: the pretrained zero-shot NLI model scored macro-F1 0.52 on the (leaky) verifier benchmark, below the TF-IDF
baseline. Fine-tuned DeBERTa / biomedical encoders are the standard remedy on SciFact (e.g. Kosprdic et al., 2024), but
published numbers are inflated by the empty-evidence NEI shortcut (Kumar, BioNLP 2026). We therefore train and test on
exactly what the pipeline will see: premise = the evidence sentences chosen by the learned sentence ranker (out-of-fold
for training pairs), hypothesis = the claim, label in {SUPPORTS, REFUTES, NOT_ENOUGH_INFO} -- NEI pairs are cited
abstracts without rationale, so there is no length/emptiness shortcut.

Usage (Colab GPU or local):
    python -m src.finetune_nli                                   # microsoft/deberta-v3-base
    python -m src.finetune_nli --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --lr 3e-5
    python -m src.finetune_nli --model allenai/scibert_scivocab_uncased --epochs 8 --seed 7

Outputs: models/finetuned_nli/ (weights, tokenizer, label_order.json) and experiments/results/finetuned_nli_results.json
with dev metrics comparable to experiments/results/improved_results.json (all pairs / papers seen / papers never seen).
Protocol: 10% of TRAIN claims are held out for epoch selection; DEV is touched once, at the end.

NOT executed in the development sandbox (no torch / GPU / internet). The data preparation and metric code are tested;
the training loop follows standard PyTorch + transformers usage -- please run it and check the printed validation F1.
"""

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import EXPERIMENTS_RESULTS_DIR
from src.improved_engine import build_verifier_pairs, get_improved_engine, load_corpus
from src.learned_verifier import LABELS, L2I
from src.neural_verifier import FINETUNED_NLI_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("FinetuneNLI")


# ----------------------------------------------------------------------------- data (torch-free, unit-tested)
def prepare_data(engine) -> Dict[str, Any]:
    docs_by_id = {int(d["doc_id"]): d for d in load_corpus()}
    train_pairs = build_verifier_pairs("train", docs_by_id)
    ev = engine.verifier.oof_evidence
    if len(ev) != len(train_pairs):
        raise RuntimeError("Engine was trained on a different train set than the current data; retrain with `python -m src.train_improved`.")
    train = [{"claim": p["claim"], "evidence": e, "label": L2I[p["label"]], "group": p["group"], "doc_id": p["doc_id"]} for p, e in zip(train_pairs, ev)]
    dev_pairs = build_verifier_pairs("dev", docs_by_id)
    dev = []
    for p in dev_pairs:
        r = engine.verifier.predict_pair(p["claim"], p["sentences"])
        dev.append({"claim": p["claim"], "evidence": r["evidence_text"], "label": L2I[p["label"]], "group": p["group"], "doc_id": p["doc_id"], "classical_probs": [r["probs"][l] for l in LABELS]})
    return {"train": train, "dev": dev}


def split_train_val(train: Sequence[Dict[str, Any]], val_frac: float = 0.10, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    groups = sorted({r["group"] for r in train})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_groups = set(groups[: max(1, int(len(groups) * val_frac))])
    return [r for r in train if r["group"] not in val_groups], [r for r in train if r["group"] in val_groups]


def class_weights(rows: Sequence[Dict[str, Any]]) -> List[float]:
    counts = np.bincount([r["label"] for r in rows], minlength=3).astype(float)
    w = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    return w.tolist()


def metrics_block(y: np.ndarray, probs: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    pred = probs.argmax(1)
    per = f1_score(y[mask], pred[mask], average=None, labels=[0, 1, 2], zero_division=0)
    return {"n_pairs": int(mask.sum()), "macro_f1": round(float(f1_score(y[mask], pred[mask], average="macro", labels=[0, 1, 2], zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y[mask], pred[mask])), 4), "f1_supports": round(float(per[0]), 4),
            "f1_refutes": round(float(per[1]), 4), "f1_not_enough_info": round(float(per[2]), 4)}


def dev_report(dev: Sequence[Dict[str, Any]], probs: np.ndarray, train_doc_ids: set) -> Dict[str, Any]:
    y = np.array([r["label"] for r in dev])
    seen = np.array([r["doc_id"] in train_doc_ids for r in dev])
    return {"all_dev_pairs": metrics_block(y, probs, np.ones(len(y), bool)), "papers_seen_in_train": metrics_block(y, probs, seen),
            "papers_never_seen_in_train": metrics_block(y, probs, ~seen)}


# ----------------------------------------------------------------------------- training (needs torch)
def _predict_probs(model, tok, rows, device, max_len, batch_size=32) -> np.ndarray:
    import torch

    model.eval()
    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        enc = tok([r["evidence"] or "No evidence." for r in chunk], [r["claim"] for r in chunk], truncation=True,
                  max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.vstack(out)


def train(args) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t0 = time.time()
    engine = get_improved_engine()
    data = prepare_data(engine)
    tr_rows, val_rows = split_train_val(data["train"], 0.10, args.seed)
    logger.info("train %d | val %d | dev %d pairs", len(tr_rows), len(val_rows), len(data["dev"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label={i: l for i, l in enumerate(LABELS)}, label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr_rows) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights(tr_rows), dtype=torch.float32, device=device))
    use_cuda = device == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)
    except Exception:  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda and amp_dtype == torch.float16)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    best, bad, history = -1.0, 0, []
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(tr_rows))
        total = 0.0
        for i in range(0, len(order), args.batch):
            batch = [tr_rows[j] for j in order[i:i + args.batch]]
            enc = tok([r["evidence"] or "No evidence." for r in batch], [r["claim"] for r in batch], truncation=True,
                      max_length=args.max_len, padding=True, return_tensors="pt").to(device)
            labels = torch.tensor([r["label"] for r in batch], device=device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim); scaler.update(); sched.step()
            total += float(loss) * len(batch)
        vp = _predict_probs(model, tok, val_rows, device, args.max_len)
        vf1 = float(f1_score([r["label"] for r in val_rows], vp.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0))
        history.append({"epoch": epoch, "train_loss": round(total / len(tr_rows), 4), "val_macro_f1": round(vf1, 4)})
        logger.info("epoch %d  loss %.4f  val macro-F1 %.4f", epoch, total / len(tr_rows), vf1)
        if vf1 > best:
            best, bad = vf1, 0
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
            (out_dir / "label_order.json").write_text(json.dumps(LABELS), encoding="utf-8")
        else:
            bad += 1
            if bad >= args.patience:
                logger.info("early stopping"); break

    # ---- single, final look at DEV with the best checkpoint
    from src.neural_verifier import NeuralNLIVerifier
    nv = NeuralNLIVerifier(out_dir, max_length=args.max_len).load()
    probs = np.array([[p[l] for l in LABELS] for p in nv.predict_batch([(r["claim"], r["evidence"]) for r in data["dev"]])])
    train_docs = {r["doc_id"] for r in data["train"]}
    report = {"model": args.model, "hyperparameters": {"epochs": args.epochs, "lr": args.lr, "batch": args.batch, "max_len": args.max_len, "seed": args.seed},
              "best_val_macro_f1": round(best, 4), "history": history, "dev_neural": dev_report(data["dev"], probs, train_docs)}
    classical = np.array([r["classical_probs"] for r in data["dev"]])
    report["dev_classical_reference"] = dev_report(data["dev"], classical, train_docs)
    report["dev_blend_neural_plus_classical"] = {f"w_neural={w}": dev_report(data["dev"], w * probs + (1 - w) * classical, train_docs)["all_dev_pairs"] for w in (0.25, 0.5, 0.75)}
    report["train_seconds"] = round(time.time() - t0, 1)
    out = Path(EXPERIMENTS_RESULTS_DIR) / "finetuned_nli_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("model", "best_val_macro_f1", "dev_neural", "dev_classical_reference")}, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(FINETUNED_NLI_DIR))
    train(ap.parse_args())


if __name__ == "__main__":
    main()
