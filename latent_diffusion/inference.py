"""Config-driven inference for the autoencoders.

Tasks (``inference.task``):

* ``reconstruct``: images -> reconstructions (PNG) + ``metrics.json``.
* ``encode``: images -> latent shards ``latents_00000.pt`` (``{"latents",
  "names"}``) + ``meta.json`` with latent shape and statistics.
* ``decode``: latent shards -> images (PNG).

The model is rebuilt from the run config that ``main.py fit`` stores in every
checkpoint, so a checkpoint path is all inference needs. For checkpoints
without one, point ``inference.model_config`` at the training YAML.
Models must expose ``encode_latents(x, **kwargs)`` and ``decode_latents(z)``.
"""
import contextlib
import inspect
import json
import math
import os

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from latent_diffusion.config import get_obj_from_str, instantiate_from_config, load_config
from latent_diffusion.data import build_dataset
from latent_diffusion.hub import resolve_checkpoint

TASKS = ("reconstruct", "encode", "decode")


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast(device: torch.device, precision):
    dtype = {"bf16": torch.bfloat16, "bf16-mixed": torch.bfloat16,
             "16": torch.float16, "16-mixed": torch.float16}.get(str(precision))
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def ema_weights(ckpt: dict):
    """EMA weights stored by the EMA callback in a checkpoint, or None."""
    for state in (ckpt.get("callbacks") or {}).values():
        if isinstance(state, dict) and state.get("ema_state"):
            return state["ema_state"]
    return None


def load_model(checkpoint: str, model_config: str = None, device="cpu", use_ema: bool = True):
    """Rebuild a model from a checkpoint (local path or hf://...).

    With ``use_ema`` (default), parameters averaged by the EMA callback replace
    the raw training weights. Returns ``(model, run_cfg, weights)`` where
    ``weights`` is "ema" or "raw".
    """
    ckpt = torch.load(resolve_checkpoint(checkpoint), map_location="cpu", weights_only=False)
    run_cfg = load_config(model_config) if model_config else ckpt.get("config")
    if run_cfg is None:
        raise ValueError(
            f"{checkpoint} has no stored config (it was not written by main.py fit); "
            "set inference.model_config to the training YAML"
        )
    model = instantiate_from_config(run_cfg["model"])
    state = dict(ckpt["state_dict"])
    ema = ema_weights(ckpt) if use_ema else None
    if ema:
        unknown = set(ema) - set(state)
        if unknown:
            raise KeyError(f"EMA weights for unknown parameters: {sorted(unknown)[:5]}")
        state.update(ema)
    model.load_state_dict(state)
    return model.eval().to(device), run_cfg, "ema" if ema else "raw"


def _accepts(target: str, param: str) -> bool:
    try:
        return param in inspect.signature(get_obj_from_str(target)).parameters
    except (TypeError, ValueError):
        return False


def _default_transform(run_cfg: dict):
    """The training config's validation transform, if it has one."""
    try:
        return run_cfg["data"]["params"]["validation"]["params"]["transform"]
    except (KeyError, TypeError):
        return None


def _to_unit(x, value_range):
    low, high = value_range
    return ((x.float() - low) / (high - low)).clamp(0, 1)


def _out_path(out_dir, name, suffix):
    path = os.path.join(out_dir, name + suffix)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def run_inference(cfg: dict) -> dict:
    icfg = cfg["inference"]
    task = icfg["task"]
    if task not in TASKS:
        raise ValueError(f"inference.task must be one of {TASKS}, got {task!r}")

    device = resolve_device(icfg.get("device", "auto"))
    model, run_cfg, weights = load_model(icfg["checkpoint"], icfg.get("model_config"), device,
                                         use_ema=icfg.get("use_ema", True))
    value_range = icfg.get("value_range") or run_cfg.get("value_range") or [-1.0, 1.0]

    input_cfg = cfg["input"]
    params = dict(input_cfg.get("params") or {})
    if task != "decode" and "transform" not in params and _accepts(input_cfg["target"], "transform"):
        default = _default_transform(run_cfg)
        if default is not None:
            params["transform"] = default
    dataset = build_dataset({"target": input_cfg["target"], "params": params})
    loader = DataLoader(
        dataset,
        batch_size=icfg.get("batch_size", 16),
        shuffle=False,
        num_workers=icfg.get("num_workers", 0),
        pin_memory=device.type == "cuda",
    )
    names = getattr(dataset, "names", None)
    out_dir = icfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    runner = {"reconstruct": _reconstruct, "encode": _encode, "decode": _decode}[task]
    with torch.no_grad(), _autocast(device, icfg.get("precision")):
        summary = runner(model, loader, names, out_dir, icfg, value_range, device)
    summary.update({"task": task, "checkpoint": icfg["checkpoint"], "weights": weights, "output_dir": out_dir,
                    "device": str(device)})
    return summary


def _name(names, index):
    return names[index] if names is not None else f"{index:06d}"


def _reconstruct(model, loader, names, out_dir, icfg, value_range, device):
    encode_kwargs = icfg.get("encode_kwargs") or {}
    side_by_side = icfg.get("side_by_side", True)
    totals = {"l1": 0.0, "mse": 0.0, "psnr": 0.0}
    count = 0
    for images, indices in loader:
        images = images.to(device)
        recon = model.decode_latents(model.encode_latents(images, **encode_kwargs))
        x, y = _to_unit(images, value_range), _to_unit(recon, value_range)
        mse = ((x - y) ** 2).flatten(1).mean(1)
        totals["l1"] += (x - y).abs().flatten(1).mean(1).sum().item()
        totals["mse"] += mse.sum().item()
        totals["psnr"] += (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).sum().item()
        for i, idx in enumerate(indices.tolist()):
            img = torch.cat([x[i], y[i]], dim=2) if side_by_side else y[i]
            save_image(img.cpu(), _out_path(out_dir, _name(names, idx), ".png"))
        count += len(images)
    metrics = {k: v / max(count, 1) for k, v in totals.items()}
    metrics["num_images"] = count
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return {"metrics": metrics}


def _encode(model, loader, names, out_dir, icfg, value_range, device):
    encode_kwargs = icfg.get("encode_kwargs") or {}
    shard_size = int(icfg.get("shard_size", 4096))
    dtype = getattr(torch, icfg.get("latent_dtype", "float32"))
    buf_latents, buf_names, shard_id = [], [], 0
    count, total, total_sq, shape = 0, 0.0, 0.0, None

    def flush():
        nonlocal buf_latents, buf_names, shard_id
        if not buf_latents:
            return
        torch.save({"latents": torch.cat(buf_latents), "names": buf_names},
                   os.path.join(out_dir, f"latents_{shard_id:05d}.pt"))
        buf_latents, buf_names, shard_id = [], [], shard_id + 1

    for images, indices in loader:
        z = model.encode_latents(images.to(device), **encode_kwargs).float().cpu()
        shape = list(z.shape[1:])
        total += z.sum().item()
        total_sq += (z ** 2).sum().item()
        count += len(z)
        buf_latents.append(z.to(dtype))
        buf_names.extend(_name(names, i) for i in indices.tolist())
        if sum(len(b) for b in buf_latents) >= shard_size:
            flush()
    flush()

    n = max(count * math.prod(shape or [1]), 1)
    mean = total / n
    std = math.sqrt(max(total_sq / n - mean ** 2, 0.0))
    meta = {
        "num_latents": count,
        "latent_shape": shape,
        "latent_dtype": str(dtype).replace("torch.", ""),
        "num_shards": shard_id,
        "latent_mean": mean,
        "latent_std": std,
        "suggested_scale_factor": 1.0 / std if std > 0 else None,
        "encode_kwargs": encode_kwargs,
        "checkpoint": icfg["checkpoint"],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {"meta": meta}


def _decode(model, loader, names, out_dir, icfg, value_range, device):
    count = 0
    for latents, indices in loader:
        images = _to_unit(model.decode_latents(latents.to(device)), value_range)
        for i, idx in enumerate(indices.tolist()):
            save_image(images[i].cpu(), _out_path(out_dir, _name(names, idx), ".png"))
        count += len(latents)
    return {"num_images": count}
