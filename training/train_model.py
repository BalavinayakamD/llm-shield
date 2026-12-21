"""Train the shield classifier: python -m training.train_model [--sample N] [--epochs N] [--steps N]"""
import argparse
import time

import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from training.test_model import evaluate

BASE = "distilbert-base-uncased"
# Separate folder so the current model survives until the new one is shown to be better.
OUT = "models/my-llm-shield-v2"
BATCH, LR = 16, 2e-5

ap = argparse.ArgumentParser()
ap.add_argument("--sample", type=int, help="train on a random N rows instead of all")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--steps", type=int, help="timing run: stop after N steps, no save or evaluation")
a = ap.parse_args()

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE, id2label={0: "SAFE", 1: "MALICIOUS"}, label2id={"SAFE": 0, "MALICIOUS": 1}
)
data = concatenate_datasets([
    load_dataset(repo, split="train").select_columns(["text", "label"])
    for repo in ("deepset/prompt-injections", "xTRam1/safe-guard-prompt-injection")
]).shuffle(seed=0)
if a.sample:
    data = data.select(range(a.sample))


def collate(rows):
    # shortcut: trains on the first 128 tokens to keep CPU time down; raise if long-prompt attacks slip through.
    batch = tok([r["text"] for r in rows], truncation=True, max_length=128, padding=True, return_tensors="pt")
    batch["labels"] = torch.tensor([r["label"] for r in rows])
    return batch


loader = torch.utils.data.DataLoader(data, batch_size=BATCH, shuffle=True, collate_fn=collate)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
model.train()
start, done = time.time(), 0
for epoch in range(a.epochs):
    for step, batch in enumerate(loader):
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        done += 1
        if step % 50 == 0:
            print(f"epoch {epoch + 1}/{a.epochs} step {step}/{len(loader)} loss {loss.item():.3f}", flush=True)
        if a.steps and done >= a.steps:
            per = (time.time() - start) / done
            print(f"{per:.2f}s/step -> {per * len(loader) * a.epochs / 60:.0f} min for this run")
            raise SystemExit
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)

evaluate(model, tok, quick=True)
