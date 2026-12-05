"""Etap 3: test w terenie, odrzucanie niepewnych, zakłócenia.

python -m scripts.evaluate --checkpoint runs/swin_tiny_lora_k5_s0.pt --corruptions
"""
import argparse
import json
from pathlib import Path

from src import engine, models
from src.classes import CLASSES
from src.corruptions import NAMES
from src.data import loader
from src.files import list_samples, split
from src.metrics import pick_threshold, report, selective

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--test", default="data/PlantDoc-Dataset/test")
ap.add_argument("--dataset", choices=["plantdoc", "own", "plantvillage"], default="plantdoc")
ap.add_argument("--val-data", default="data/PlantDoc-Dataset/train")
ap.add_argument("--target-accuracy", type=float, default=0.9)
ap.add_argument("--corruptions", action="store_true")
args = ap.parse_args()

dev = engine.device()
model, _ = models.load(args.checkpoint, dev)
n = len(CLASSES)

# próg pewności dobierany na walidacji, nigdy na teście
_, val = split(list_samples(args.val_data, "plantdoc"), seed=0)
probs, y = engine.predict(model, loader(val, 32), dev)
threshold = pick_threshold(probs.max(1), probs.argmax(1) == y, args.target_accuracy)

test = list_samples(args.test, args.dataset)
if args.dataset == "plantvillage":
    # tylko część, której model nie widział w etapie 1 (seed musi być ten sam)
    seed = int(Path(args.checkpoint).stem.rsplit("_s", 1)[1])
    _, test = split(test, seed=seed)
probs, y = engine.predict(model, loader(test, 32), dev)
result = {"clean": report(y, probs.argmax(1), n), "threshold": None}
if threshold is None:
    print("nie da się osiągnąć celu na walidacji: brak progu")
else:
    result["threshold"] = selective(probs.max(1), probs.argmax(1) == y, threshold)

if args.corruptions:
    for name in NAMES:
        for level in (1, 2, 3):
            p, y = engine.predict(model, loader(test, 32, corruption=(name, level)), dev)
            r = report(y, p.argmax(1), n)
            result[f"{name}_{level}"] = {k: r[k] for k in ("accuracy", "macro_f1")}

out = Path(args.checkpoint).with_name(f"{Path(args.checkpoint).stem}_{args.dataset}.json")
out.write_text(json.dumps(result, indent=2))
for key, value in result.items():
    if value:
        print(key, {k: v for k, v in value.items() if k != "confusion_matrix"})
print("zapisano", out)
