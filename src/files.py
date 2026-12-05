"""Listowanie zdjęć i podziały danych (bez PyTorcha)."""
import random
from collections import defaultdict
from pathlib import Path

from .classes import folder_map

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_samples(root, dataset):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"brak folderu: {root}")
    mapping = folder_map(dataset)
    samples = []
    found = set()
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name not in mapping:
            print(f"[pomijam] {folder.name}")
            continue
        found.add(folder.name)
        samples += [(str(f), mapping[folder.name])
                    for f in sorted(folder.iterdir()) if f.suffix.lower() in EXT]
    if not samples:
        raise RuntimeError(f"nie znaleziono zdjęć w {root}")
    if dataset != "own":
        for name in sorted(set(mapping) - found):
            print(f"[uwaga] brak klasy w {root}: {name}")
    return samples


def _by_class(samples, seed):
    groups = defaultdict(list)
    for s in samples:
        groups[s[1]].append(s)
    rng = random.Random(seed)
    for label in sorted(groups):
        rng.shuffle(groups[label])
        yield groups[label]


def split(samples, val_fraction=0.2, seed=0):
    """Podział warstwowy na (trening, walidacja)."""
    train, val = [], []
    for items in _by_class(samples, seed):
        n = max(1, round(len(items) * val_fraction)) if len(items) > 1 else 0
        val += items[:n]
        train += items[n:]
    return train, val


def few_shot(samples, k, seed=0):
    """Najwyżej k zdjęć na klasę; k=0 oznacza wszystkie. Zbiory dla mniejszego k zawierają się w większych."""
    return [s for items in _by_class(samples, seed) for s in (items[:k] if k else items)]
