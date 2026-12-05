"""Etap 1: trening na PlantVillage.

python -m scripts.train --model swin_tiny
"""
import argparse
from pathlib import Path

from src import engine, models
from src.data import loader
from src.files import list_samples, split

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=models.MODELS, required=True)
ap.add_argument("--data", default="data/PlantVillage-Dataset/raw/color")
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

engine.seed_all(args.seed)
dev = engine.device()
train, val = split(list_samples(args.data, "plantvillage"), seed=args.seed)
model = models.build(args.model).to(dev)
models.set_mode(model, "full")
engine.fit(model, loader(train, args.batch_size, train=True),
           loader(val, args.batch_size), "full", args.epochs, args.lr, dev)
out = Path("runs") / f"{args.model}_pv_s{args.seed}.pt"
out.parent.mkdir(exist_ok=True)
models.save(model, out, args.model, lora=False)
print("zapisano", out)
