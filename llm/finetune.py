"""Fine-tune a pretrained transformer encoder (default: DistilRoBERTa) for 3-class rating prediction.

A plain PyTorch loop (no Trainer) keeps this stable across transformers versions.
Class-weighted cross-entropy mirrors the class_weight="balanced" logistic regression baseline.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class FinetuneConfig:
    model_name: str = "distilroberta-base"
    max_length: int = 256
    batch_size: int = 32
    epochs: int = 2
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    seed: int = 42
    eval_batch_size: int = 128


class _Texts(Dataset):
    def __init__(self, texts, labels=None):
        self.texts, self.labels = list(texts), None if labels is None else list(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], (-1 if self.labels is None else self.labels[i])


def _collate(tokenizer, max_length):
    def fn(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    return fn


def balanced_weights(labels: np.ndarray, n_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


@torch.no_grad()
def predict_proba(model, tokenizer, texts, cfg: FinetuneConfig, device) -> np.ndarray:
    model.eval()
    loader = DataLoader(_Texts(texts), batch_size=cfg.eval_batch_size, shuffle=False,
                        collate_fn=_collate(tokenizer, cfg.max_length))
    out = []
    for batch in loader:
        batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def finetune(train_texts, train_labels, val_texts, val_labels, cfg: FinetuneConfig, log=print):
    """Train; keep the epoch with the best validation macro-F1. Returns (model, tokenizer, history)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=3).to(device)

    train_labels = np.asarray(train_labels)
    loader = DataLoader(_Texts(train_texts, train_labels), batch_size=cfg.batch_size, shuffle=True,
                        collate_fn=_collate(tokenizer, cfg.max_length),
                        generator=torch.Generator().manual_seed(cfg.seed))
    loss_fn = torch.nn.CrossEntropyLoss(weight=balanced_weights(train_labels).to(device))
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    total = cfg.epochs * len(loader)
    warm = max(1, int(cfg.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best_f1, best_state = [], -1.0, None
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        t0, running = time.time(), 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(**batch).logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            step += 1
            if step % 200 == 0:
                log(f"  epoch {epoch + 1} step {step}/{total} loss {running / 200:.4f} ({time.time() - t0:,.0f}s)")
                running = 0.0
        val_pred = predict_proba(model, tokenizer, val_texts, cfg, device).argmax(1)
        f1 = f1_score(val_labels, val_pred, average="macro")
        history.append({"epoch": epoch + 1, "val_macro_f1": float(f1), "minutes": (time.time() - t0) / 60})
        log(f"epoch {epoch + 1}: validation macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tokenizer, history


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def n_steps(n_train: int, cfg: FinetuneConfig) -> int:
    return cfg.epochs * math.ceil(n_train / cfg.batch_size)
