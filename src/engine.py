"""Pętla treningowa i predykcja."""
import copy
import random

import numpy as np
import torch
from torch import nn

from .metrics import report
from .models import train_state


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    probs, labels = [], []
    for x, y in dl:
        probs.append(model(x.to(dev)).softmax(1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def fit(model, train_dl, val_dl, mode, epochs, lr, dev):
    """Trenuje i zostawia wagi z epoki o najlepszym macro F1 na walidacji."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state = -1.0, None
    for epoch in range(epochs):
        train_state(model, mode)
        total, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            seen += len(y)
        sched.step()
        probs, labels = predict(model, val_dl, dev)
        f1 = report(labels, probs.argmax(1), probs.shape[1])["macro_f1"]
        print(f"epoka {epoch + 1}/{epochs}  loss={total / seen:.4f}  val_f1={f1:.4f}")
        if f1 > best:
            best, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best
