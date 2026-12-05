"""Prosta aplikacja: python app.py runs/<model>.pt --threshold 0.7"""
import argparse

import gradio as gr
import torch

from src import models
from src.classes import CLASSES
from src.data import NORMALIZE, RESIZE

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--threshold", type=float, required=True,
                help="próg wypisany przez scripts.evaluate")
args = ap.parse_args()
model, _ = models.load(args.checkpoint)


def classify(img):
    if img is None:
        return "Dodaj zdjęcie.", {}
    with torch.no_grad():
        probs = model(NORMALIZE(RESIZE(img.convert("RGB")))[None]).softmax(1)[0]
    top = {CLASSES[i]: float(probs[i]) for i in probs.topk(3).indices.tolist()}
    if float(probs.max()) < args.threshold:
        return "Nie jestem pewien. Zrób wyraźniejsze zdjęcie pojedynczego liścia.", top
    return CLASSES[int(probs.argmax())], top


gr.Interface(classify, gr.Image(type="pil", label="Zdjęcie liścia"),
             [gr.Textbox(label="Wynik"), gr.Label(label="Top 3")],
             title="Choroby liści").launch()
