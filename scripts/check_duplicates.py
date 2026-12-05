"""Szuka w data/own zdjęć, które są (prawie) takie same jak w PlantDoc.

python -m scripts.check_duplicates
"""
from pathlib import Path

import numpy as np
from PIL import Image

from src.files import EXT


def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((9, 8)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def images(root):
    return [p for p in Path(root).rglob("*") if p.suffix.lower() in EXT]


if __name__ == "__main__":
    known = [(p, dhash(p)) for p in images("data/PlantDoc-Dataset")]
    own = images("data/own")
    if not known or not own:
        raise SystemExit("brak zdjęć w data/PlantDoc-Dataset lub data/own")
    seen, hits = list(known), 0
    for p in own:
        h = dhash(p)
        for other, oh in seen:
            if np.count_nonzero(h != oh) <= 4:
                print(f"duplikat? {p}  <->  {other}")
                hits += 1
                break
        seen.append((p, h))
    print("podejrzanych:", hits)
