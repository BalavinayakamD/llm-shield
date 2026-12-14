"""Train the shield classifier: python -m training.train_model"""
import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from training.test_model import evaluate

BASE = "distilbert-base-uncased"
# Separate folder so the current model survives until the new one is shown to be better.
OUT = "models/my-llm-shield-v2"
EPOCHS, BATCH, LR = 3, 16, 2e-5

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE, id2label={0: "SAFE", 1: "MALICIOUS"}, label2id={"SAFE": 0, "MALICIOUS": 1}
)
data = concatenate_datasets([
    load_dataset(repo, split="train").select_columns(["text", "label"])
    for repo in ("deepset/prompt-injections", "xTRam1/safe-guard-prompt-injection")
])


def collate(rows):
    # shortcut: trains on the first 256 tokens to keep CPU time down; raise if long-prompt attacks slip through.
    batch = tok([r["text"] for r in rows], truncation=True, max_length=256, padding=True, return_tensors="pt")
    batch["labels"] = torch.tensor([r["label"] for r in rows])
    return batch


loader = torch.utils.data.DataLoader(data, batch_size=BATCH, shuffle=True, collate_fn=collate)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
model.train()
for epoch in range(EPOCHS):
    for step, batch in enumerate(loader):
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 50 == 0:
            print(f"epoch {epoch + 1}/{EPOCHS} step {step}/{len(loader)} loss {loss.item():.3f}", flush=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)

evaluate(model, tok)
