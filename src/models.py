"""Modele z timm oraz trzy tryby transfer learningu: linear, lora, full."""
import math

import timm
import torch
from torch import nn

from .classes import CLASSES

MODELS = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "mobilenetv3": "mobilenetv3_large_100",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "dinov2_small": "vit_small_patch14_dinov2.lvd142m",
}
TRANSFORMERS = {"swin_tiny", "dinov2_small"}


def build(name, pretrained=True):
    kwargs = {"img_size": 224} if name == "dinov2_small" else {}
    return timm.create_model(MODELS[name], pretrained=pretrained,
                             num_classes=len(CLASSES), **kwargs)


class LoRALinear(nn.Module):
    """Zamrożona warstwa liniowa + mała, trenowana poprawka niskiego rzędu."""

    def __init__(self, base, rank=8, alpha=8):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.a.t() @ self.b.t()) * self.scale


def add_lora(model, rank=8):
    """Podmienia warstwy qkv w blokach uwagi (ViT i Swin)."""
    targets = [(m, n, c) for m in model.modules() for n, c in m.named_children()
               if n == "qkv" and isinstance(c, nn.Linear)]
    if not targets:
        raise ValueError("LoRA działa tu tylko z transformerami (brak warstw qkv)")
    for parent, child_name, child in targets:
        setattr(parent, child_name, LoRALinear(child, rank))


def set_mode(model, mode):
    """Ustawia, które wagi są trenowane. Dla 'lora' wywołać add_lora() wcześniej."""
    for p in model.parameters():
        p.requires_grad = mode == "full"
    if mode == "full":
        return
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    if mode == "lora":
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.a.requires_grad = True
                m.b.requires_grad = True


def train_state(model, mode):
    """Przy zamrożonym backbone BatchNorm i dropout muszą zostać w trybie eval."""
    if mode == "full":
        model.train()
    else:
        model.eval()


def save(model, path, name, lora):
    torch.save({"model": name, "lora": lora, "classes": CLASSES,
                "state": model.state_dict()}, path)


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise ValueError("checkpoint ma inną listę klas niż src/classes.py")
    model = build(ckpt["model"], pretrained=False)
    if ckpt["lora"]:
        add_lora(model)
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval(), ckpt
