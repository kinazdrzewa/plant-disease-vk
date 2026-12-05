"""Zakłócenia: jasność, rozmycie, szum (poziomy 1-3)."""
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

NAMES = ["dark", "bright", "blur", "noise"]


def corrupt(img, name, level, seed=0):
    i = level - 1
    if name == "dark":
        return ImageEnhance.Brightness(img).enhance([0.7, 0.5, 0.3][i])
    if name == "bright":
        return ImageEnhance.Brightness(img).enhance([1.3, 1.6, 1.9][i])
    if name == "blur":
        return img.filter(ImageFilter.GaussianBlur([1, 2, 4][i]))
    if name == "noise":
        arr = np.asarray(img, dtype=np.float32)
        noise = np.random.default_rng(seed).normal(0, [10, 25, 50][i], arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    raise ValueError(name)
