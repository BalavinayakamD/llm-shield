"""Measure a shield model: python -m training.test_model [model_dir] [--quick]"""
import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def predict(model, tok, texts, batch=64):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths -> little padding
    preds = {}
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=128, padding=True, return_tensors="pt")
            preds.update(zip(idx, model(**enc).logits.argmax(-1).tolist()))
    return [preds[i] for i in range(len(texts))]


def report(name, preds, labels):
    attacks = [p for p, y in zip(preds, labels) if y == 1]
    safe = [p for p, y in zip(preds, labels) if y == 0]
    caught = f"{sum(attacks)}/{len(attacks)}" if attacks else "-"
    false_alarms = f"{sum(safe)}/{len(safe)}" if safe else "-"
    print(f"{name:12} attacks caught {caught:10} false alarms {false_alarms}")


def notinject(part):
    """NotInject: all benign, but written with words that attacks often use. Half trains, the other half tests."""
    rows = [t for split in load_dataset("leolee99/NotInject").values() for t in split["prompt"]]
    rows = [rows[i] for i in torch.randperm(len(rows), generator=torch.Generator().manual_seed(0)).tolist()]
    half = len(rows) // 2
    return rows[:half] if part == "train" else rows[half:]


def evaluate(model, tok, quick=False):
    for name, repo in [("deepset", "deepset/prompt-injections"), ("safe-guard", "xTRam1/safe-guard-prompt-injection")]:
        ds = load_dataset(repo, split="test")
        if quick and len(ds) > 300:
            ds = ds.shuffle(seed=0).select(range(300))
        report(name, predict(model, tok, ds["text"]), ds["label"])
    hard = notinject("test")
    report("NotInject", predict(model, tok, hard), [0] * len(hard))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="models/my-llm-shield")
    ap.add_argument("--quick", action="store_true", help="sample 300 rows from safe-guard")
    a = ap.parse_args()
    evaluate(AutoModelForSequenceClassification.from_pretrained(a.path), AutoTokenizer.from_pretrained(a.path), a.quick)
