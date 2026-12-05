import numpy as np
from PIL import Image

from src.classes import CLASSES, PAIRS, folder_map
from src.corruptions import NAMES, corrupt
from src.files import few_shot, list_samples, split
from src.metrics import pick_threshold, report, selective


def test_classes_unique():
    assert len(PAIRS) == 27
    assert len(set(CLASSES)) == len(folder_map("plantdoc")) == 27


def test_listing_and_splits(tmp_path):
    for folder in ("Apple leaf", "grape leaf", "unknown"):
        (tmp_path / folder).mkdir()
        for i in range(10):
            Image.new("RGB", (8, 8)).save(tmp_path / folder / f"{i}.jpg")
    samples = list_samples(tmp_path, "plantdoc")
    assert len(samples) == 20
    train, val = split(samples)
    assert not set(train) & set(val) and len(val) == 4
    assert set(few_shot(train, 2)) <= set(few_shot(train, 5))
    assert len(few_shot(train, 5)) == 10 and len(few_shot(train, 0)) == 16


def test_corruptions_change_image():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    for name in NAMES:
        for level in (1, 2, 3):
            out = corrupt(img, name, level)
            assert out.size == img.size
            assert not np.array_equal(np.asarray(out), np.asarray(img))


def test_metrics_and_threshold():
    assert report([0, 1], [0, 1], 27)["macro_f1"] == 1.0
    conf, ok = [0.2, 0.5, 0.8, 0.9], [0, 0, 1, 1]
    t = pick_threshold(conf, ok, 0.9)
    assert t == 0.8
    assert selective(conf, ok, t)["coverage"] == 0.5
    assert pick_threshold([0.9], [0], 0.9) is None
