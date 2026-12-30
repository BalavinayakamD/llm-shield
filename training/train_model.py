"""Train the shield classifier: python -m training.train_model [--sample N] [--epochs N] [--steps N] [--resume DIR --out DIR]"""
import argparse
import time

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from training.test_model import evaluate, notinject

BASE = "distilbert-base-uncased"
# Separate folder so the current model survives until the new one is shown to be better.
OUT = "models/my-llm-shield-v3"
# deepset (546 rows) and NotInject (169) are tiny next to safe-guard (8236); repeat them so they still count.
REPEAT = 8
BATCH, LR = 16, 2e-5

ap = argparse.ArgumentParser()
ap.add_argument("--sample", type=int, help="train on a random N rows instead of all")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--steps", type=int, help="timing run: stop after N steps, no save or evaluation")
ap.add_argument("--resume", help="continue from this saved model instead of the untrained base")
ap.add_argument("--out", default=OUT, help="where to save after each epoch")
a = ap.parse_args()
if a.resume and a.resume.rstrip("/") == a.out.rstrip("/"):
    ap.error("--out must differ from --resume, so the model you start from survives until the new one is shown to be better")
OUT = a.out

# shortcut: optimizer state isn't saved, so a resumed run restarts AdamW's moments; fine with a fixed learning rate.
torch.manual_seed(1 if a.resume else 0)  # different shuffle order than the run being continued
tok = AutoTokenizer.from_pretrained(a.resume or BASE)
model = AutoModelForSequenceClassification.from_pretrained(
    a.resume or BASE, id2label={0: "SAFE", 1: "MALICIOUS"}, label2id={"SAFE": 0, "MALICIOUS": 1}
)
deepset = load_dataset("deepset/prompt-injections", split="train").select_columns(["text", "label"])
hard = notinject("train")
hard = Dataset.from_dict({"text": hard, "label": [0] * len(hard)})
data = concatenate_datasets(
    [load_dataset("xTRam1/safe-guard-prompt-injection", split="train").select_columns(["text", "label"])]
    + [deepset, hard] * REPEAT
).shuffle(seed=0)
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
