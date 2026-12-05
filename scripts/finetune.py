"""Etap 2: douczanie na k zdjęciach terenowych (PlantDoc train) na klasę.

python -m scripts.finetune --checkpoint runs/swin_tiny_pv_s0.pt --mode lora --shots 5
"""
import argparse
from pathlib import Path

from src import engine, models
from src.data import loader
from src.files import few_shot, list_samples, split

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--mode", choices=["linear", "lora", "full"], required=True)
ap.add_argument("--shots", type=int, required=True, help="zdjęć na klasę, 0 = wszystkie")
ap.add_argument("--data", default="data/PlantDoc-Dataset/train")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--lr", type=float, help="domyślnie: linear 1e-3, lora 3e-4, full 1e-5")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

engine.seed_all(args.seed)
dev = engine.device()
model, ckpt = models.load(args.checkpoint, dev)
if ckpt["lora"]:
    raise SystemExit("podaj checkpoint z etapu 1 (bez LoRA)")
if args.mode == "lora":
    models.add_lora(model)
    model.to(dev)
models.set_mode(model, args.mode)

# walidacja wydzielona z PlantDoc train; PlantDoc test zostaje nietknięty
train, val = split(list_samples(args.data, "plantdoc"), seed=0)
train = few_shot(train, args.shots, seed=args.seed)
print(f"trening: {len(train)} zdjęć, walidacja: {len(val)}")
lr = args.lr or {"linear": 1e-3, "lora": 3e-4, "full": 1e-5}[args.mode]
engine.fit(model, loader(train, args.batch_size, train=True),
           loader(val, args.batch_size), args.mode, args.epochs, lr, dev)
out = Path("runs") / f"{ckpt['model']}_{args.mode}_k{args.shots}_s{args.seed}.pt"
models.save(model, out, ckpt["model"], lora=args.mode == "lora")
print("zapisano", out)
