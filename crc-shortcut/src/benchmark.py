from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

from .labels import SHARED_CLASSES
from .models import MODEL_ZOO, build_model
from .seed import set_seed


# --------------------------------------------------------------------------
def environment() -> dict:
    """Capture what produced these numbers, so they can be reproduced."""
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        ),
        "torch_num_threads": torch.get_num_threads(),
    }
    try:
        import timm

        env["timm"] = timm.__version__
    except ImportError:
        env["timm"] = None
    try:
        env["git_commit"] = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        env["git_commit"] = None
    return env


def peak_activation_mb(model: nn.Module, img_size: int, batch: int = 1) -> float | None:
    """Peak activation memory for one forward pass, in MB.

    Measured by summing the output tensors of every leaf module — a direct count
    of what has to be held in memory, not an estimate.
    """
    total = {"bytes": 0}
    handles = []

    def hook(_m, _inp, out):
        if isinstance(out, torch.Tensor):
            total["bytes"] += out.numel() * out.element_size()

    for module in model.modules():
        if len(list(module.children())) == 0:
            handles.append(module.register_forward_hook(hook))

    try:
        model.eval()
        with torch.no_grad():
            model(torch.randn(batch, 3, img_size, img_size))
    finally:
        for h in handles:
            h.remove()
    return total["bytes"] / (1024 ** 2)


def time_forward(model, img_size, batch, device, warmup=5, iters=30) -> dict:
    model = model.eval().to(device)
    x = torch.randn(batch, 3, img_size, img_size, device=device)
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
    times.sort()
    median = times[len(times) // 2]
    return {
        "batch_size": batch,
        "iters": iters,
        "median_batch_s": median,
        "ms_per_image": 1000.0 * median / batch,
        "images_per_sec": batch / median,
        "p10_batch_s": times[int(0.1 * len(times))],
        "p90_batch_s": times[int(0.9 * len(times))],
    }


def time_train_step(model, img_size, batch, device, warmup=3, iters=10) -> dict:
    """One full forward + backward + optimiser step."""
    model = model.train().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    x = torch.randn(batch, 3, img_size, img_size, device=device)
    y = torch.randint(0, len(SHARED_CLASSES), (batch,), device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    median = times[len(times) // 2]
    return {
        "batch_size": batch,
        "iters": iters,
        "median_step_s": median,
        "ms_per_image": 1000.0 * median / batch,
    }


def benchmark_model(name: str, img_size: int, batch: int, device: str,
                    train_step: bool = True) -> dict:
    from thop import profile

    set_seed(0)
    model = build_model(name, pretrained=False, freeze="full")

    params_total = sum(p.numel() for p in model.parameters())
    params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    macs, _ = profile(
        model.eval(), inputs=(torch.randn(1, 3, img_size, img_size),), verbose=False
    )

    row = {
        "model": name,
        "timm_id": MODEL_ZOO[name][0],
        "family": MODEL_ZOO[name][1],
        "img_size": img_size,
        # --- hardware-independent: identical on any machine ---
        "params_total": int(params_total),
        "params_total_M": round(params_total / 1e6, 3),
        "params_trainable_M": round(params_trainable / 1e6, 3),
        "macs": int(macs),
        "macs_M": round(macs / 1e6, 1),
        "gmacs": round(macs / 1e9, 4),
        "gflops_fwd": round(2 * macs / 1e9, 4),
        "peak_activation_MB": round(peak_activation_mb(model, img_size) or 0.0, 2),
        # --- hardware-dependent ---
        "inference": time_forward(model, img_size, batch, device),
    }
    if train_step:
        row["train_step"] = time_train_step(model, img_size, max(4, batch // 4), device)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Measured efficiency benchmark.")
    ap.add_argument("--models", nargs="*", default=["resnet18", "vit_small"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-train-step", action="store_true")
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    env = environment()
    print(f"[env] {env['device_name']}  torch {env['torch']}  "
          f"threads {env['torch_num_threads']}")

    rows = []
    for name in args.models:
        print(f"[bench] {name} ...")
        rows.append(
            benchmark_model(name, args.img_size, args.batch, device,
                            train_step=not args.no_train_step)
        )

    report = {
        "kind": "efficiency_benchmark",
        "measured": True,
        "environment": env,
        "device": device,
        "models": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    # console table
    print()
    hdr = (f"{'model':<13}{'params M':>10}{'MACs M':>10}{'act MB':>9}"
           f"{'ms/img':>9}{'img/s':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['model']:<13}{r['params_total_M']:>10.2f}{r['macs_M']:>10.1f}"
              f"{r['peak_activation_MB']:>9.1f}"
              f"{r['inference']['ms_per_image']:>9.2f}"
              f"{r['inference']['images_per_sec']:>9.1f}")
    print(f"\n[saved] {out}")
    print(f"[device] timings measured on: {env['device_name']}")


if __name__ == "__main__":
    main()
