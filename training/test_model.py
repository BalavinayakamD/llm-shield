"""Measure a shield model: python -m training.test_model [model_dir]"""
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def predict(model, tok, texts):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = tok(texts[i:i + 16], truncation=True, max_length=512, padding=True, return_tensors="pt")
            preds += model(**batch).logits.argmax(-1).tolist()
    return preds


def report(name, preds, labels):
    attacks = [p for p, y in zip(preds, labels) if y == 1]
    safe = [p for p, y in zip(preds, labels) if y == 0]
    caught = f"{sum(attacks)}/{len(attacks)}" if attacks else "-"
    false_alarms = f"{sum(safe)}/{len(safe)}" if safe else "-"
    print(f"{name:12} attacks caught {caught:10} false alarms {false_alarms}")


def evaluate(model, tok):
    for name, repo in [("deepset", "deepset/prompt-injections"), ("safe-guard", "xTRam1/safe-guard-prompt-injection")]:
        ds = load_dataset(repo, split="test")
        report(name, predict(model, tok, ds["text"]), ds["label"])
    # NotInject: all benign, but written with words that attacks often use.
    hard = [t for split in load_dataset("leolee99/NotInject").values() for t in split["prompt"]]
    report("NotInject", predict(model, tok, hard), [0] * len(hard))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "models/my-llm-shield"
    evaluate(AutoModelForSequenceClassification.from_pretrained(path), AutoTokenizer.from_pretrained(path))
