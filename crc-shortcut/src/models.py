from __future__ import annotations

import time

import torch
import torch.nn as nn

from .labels import SHARED_CLASSES

MODEL_ZOO = {
    "resnet18": ("resnet18", "cnn"),
    "vit_small": ("vit_small_patch16_224", "transformer"),
    "vmamba_tiny": ("vmamba_tiny", "mamba"),
}


def build_model(
    name: str,
    num_classes: int = len(SHARED_CLASSES),
    pretrained: bool = True,
    freeze: str = "full",
) -> nn.Module:
    """Create a model with a fresh classification head.

    ``freeze`` controls how much of the backbone is trainable:
      - ``head``        linear probe only
      - ``last_block``  final stage plus head
      - ``full``        everything (default)
    """
    import timm

    if name not in MODEL_ZOO:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_ZOO)}.")
    timm_id, _ = MODEL_ZOO[name]

    model = timm.create_model(timm_id, pretrained=pretrained, num_classes=num_classes)

    if freeze != "full":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
        if freeze == "last_block":
            blocks = getattr(model, "blocks", None) or getattr(model, "layer4", None)
            if blocks is not None:
                target = blocks[-1] if hasattr(blocks, "__getitem__") else blocks
                for p in target.parameters():
                    p.requires_grad = True
    return model


def family(name: str) -> str:
    return MODEL_ZOO[name][1]


# --------------------------------------------------------------------------
# Efficiency: hardware-independent first, measured throughput second
# --------------------------------------------------------------------------
def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": total, "params_trainable": trainable}


def count_macs(model: nn.Module, img_size: int = 224) -> float | None:
    """Multiply-accumulate operations for one forward pass, in millions.

    Hardware-independent, so it is comparable across machines in a way latency
    is not. Returns None when `thop` is unavailable.
    """
    try:
        from thop import profile
    except ImportError:
        return None
    model = model.eval()
    # The dummy input must live on the SAME device as the weights. During
    # evaluation the model is already on the GPU, so a CPU tensor here raises
    # "Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)
    # should be the same".
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
    return float(macs) / 1e6


def measure_throughput(
    model: nn.Module,
    img_size: int = 224,
    batch_size: int = 32,
    warmup: int = 3,
    iters: int = 20,
    device: str | None = None,
) -> dict[str, float]:
    """Median images/second and ms/image on the current device.

    Reported alongside the hardware-independent figures, and always labelled with
    the device it was measured on, because a latency number without a device is
    meaningless.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    median = float(sorted(times)[len(times) // 2])
    return {
        "device": device,
        "ms_per_image": 1000.0 * median / batch_size,
        "images_per_sec": batch_size / median,
    }
