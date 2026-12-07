"""Config-driven inference for the autoencoders.

Tasks (``inference.task``):

* ``reconstruct``: images -> reconstructions (PNG) + ``metrics.json``.
* ``encode``: images -> latent shards ``latents_00000.pt`` (``{"latents",
  "names"}``) + ``meta.json`` with latent shape and statistics.
* ``decode``: latent shards -> images (PNG).
* ``sample``: a diffusion checkpoint (``LatentDiffusion``) -> generated
  images (PNG), optionally also their latents as shards. Text-conditioned
  models take ``prompts`` (list or text file), ``guidance_scale``,
  ``negative_prompt`` and ``guidance_rescale``.
* ``evaluate``: a diffusion checkpoint + real images (``input``) ->
  ``metrics.json`` with FID and, for text-conditioned models, a prompt-match
  score (SigLIP / CLIP cosine similarity; prompts are the real images'
  captions from ``captions_file``). See ``configs/inference/evaluate.yaml``.

The model is rebuilt from the run config that ``main.py fit`` stores in every
checkpoint, so a checkpoint path is all inference needs. For checkpoints
without one, point ``inference.model_config`` at the training YAML.
Autoencoders must expose ``encode_latents(x, **kwargs)`` and
``decode_latents(z)``; diffusion models ``sample(num, generator, steps, eta)``,
``decode(latents)`` and ``to_unit(images)``.
"""
import contextlib
import hashlib
import inspect
import json
import math
import os

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from latent_diffusion.config import get_obj_from_str, instantiate_from_config, load_config
from latent_diffusion.data import FLIP_SUFFIX, build_dataset, caption_lookup
from latent_diffusion import metrics as metrics_lib
from latent_diffusion.hub import resolve_checkpoint

TASKS = ("reconstruct", "encode", "decode", "sample", "evaluate")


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


def checkpoint_sha256(checkpoint: str) -> str:
    """Content hash of a checkpoint file (local path or hf://...).

    ``encode`` records it in ``meta.json`` so a diffusion model can check that
    its latents came from the autoencoder it decodes with.
    """
    digest = hashlib.sha256()
    with open(resolve_checkpoint(checkpoint), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    # A slim checkpoint (latent_diffusion.export) has its EMA weights merged in and says so
    return model.eval().to(device), run_cfg, "ema" if ema else ckpt.get("weights", "raw")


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
    out_dir = icfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    if task == "sample":  # generates from noise: no input dataset
        with torch.no_grad(), _autocast(device, icfg.get("precision")):
            summary = _sample(model, out_dir, icfg, device)
    else:
        if task == "evaluate":   # real images: no stage-1 transform to follow, ToTensor gives [0, 1]
            value_range = icfg.get("value_range") or [0.0, 1.0]
        else:
            value_range = icfg.get("value_range") or run_cfg.get("value_range") or [-1.0, 1.0]
        input_cfg = cfg["input"]
        params = dict(input_cfg.get("params") or {})
        if task not in ("decode", "evaluate") and "transform" not in params \
                and _accepts(input_cfg["target"], "transform"):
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
        runner = {"reconstruct": _reconstruct, "encode": _encode, "decode": _decode,
                  "evaluate": _evaluate}[task]
        with torch.no_grad(), _autocast(device, icfg.get("precision")):
            summary = runner(model, loader, names, out_dir, icfg, value_range, device,
                             model_target=run_cfg["model"]["target"])
    summary.update({"task": task, "checkpoint": icfg["checkpoint"], "weights": weights, "output_dir": out_dir,
                    "device": str(device)})
    return summary


class _ShardWriter:
    """Writes latents in shards of ``shard_size`` (``latents_00000.pt`` ...)."""

    def __init__(self, out_dir: str, shard_size: int, dtype: torch.dtype):
        self.out_dir, self.shard_size, self.dtype = out_dir, int(shard_size), dtype
        self.latents, self.names, self.num_shards = [], [], 0

    def add(self, latents: torch.Tensor, names):
        self.latents.append(latents.to(self.dtype))
        self.names.extend(names)
        if sum(len(b) for b in self.latents) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.latents:
            return
        torch.save({"latents": torch.cat(self.latents), "names": self.names},
                   os.path.join(self.out_dir, f"latents_{self.num_shards:05d}.pt"))
        self.latents, self.names, self.num_shards = [], [], self.num_shards + 1


def _name(names, index):
    return names[index] if names is not None else f"{index:06d}"


def _reconstruct(model, loader, names, out_dir, icfg, value_range, device, **_):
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


def _encode(model, loader, names, out_dir, icfg, value_range, device, model_target=None):
    encode_kwargs = icfg.get("encode_kwargs") or {}
    dtype = getattr(torch, icfg.get("latent_dtype", "float32"))
    writer = _ShardWriter(out_dir, icfg.get("shard_size", 4096), dtype)
    count, shape = 0, None
    # Per-channel sums in float64: millions of values, so fp32 sums drift
    ch_sum = ch_sq = None

    flip = bool(icfg.get("flip", False))
    for images, indices in loader:
        images = images.to(device)
        batch_names = [_name(names, i) for i in indices.tolist()]
        variants = [(images, batch_names)]
        if flip:  # also store each image's horizontal mirror (flip augmentation for stage 2)
            variants.append((images.flip(-1), [n + FLIP_SUFFIX for n in batch_names]))
        for imgs, vnames in variants:
            z = model.encode_latents(imgs, **encode_kwargs).float().cpu()
            shape = list(z.shape[1:])
            zd = z.double().transpose(0, 1).flatten(1)      # (channels, values)
            ch_sum = zd.sum(1) if ch_sum is None else ch_sum + zd.sum(1)
            ch_sq = (zd ** 2).sum(1) if ch_sq is None else ch_sq + (zd ** 2).sum(1)
            count += len(z)
            writer.add(z, vnames)
    writer.flush()

    if ch_sum is None:
        raise ValueError("encode: the input dataset is empty")
    per_channel = max(count * math.prod(shape[1:]), 1)
    ch_mean = ch_sum / per_channel
    ch_var = (ch_sq / per_channel - ch_mean ** 2).clamp_min(0.0)
    mean = float(ch_mean.mean())                                    # all values
    std = math.sqrt(max(float((ch_var + ch_mean ** 2).mean()) - mean ** 2, 0.0))
    # Spread left after subtracting each channel's mean (pooled over channels)
    centered_std = math.sqrt(float(ch_var.mean()))
    meta = {
        "num_latents": count,
        "latent_shape": shape,
        "latent_dtype": str(dtype).replace("torch.", ""),
        "num_shards": writer.num_shards,
        "latent_mean": mean,
        "latent_std": std,
        "suggested_scale_factor": 1.0 / std if std > 0 else None,
        # Stage 2 centres latents per channel, then scales: (z - shift) * scale
        "latent_channel_mean": ch_mean.tolist(),
        "latent_channel_std": ch_var.sqrt().tolist(),
        "suggested_shift_factor": ch_mean.tolist(),
        "suggested_centered_scale_factor": 1.0 / centered_std if centered_std > 0 else None,
        "flip": flip,
        "encode_kwargs": encode_kwargs,
        "value_range": list(value_range),
        "checkpoint": icfg["checkpoint"],
        "checkpoint_sha256": checkpoint_sha256(icfg["checkpoint"]),
        "model_target": model_target,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {"meta": meta}


def _decode(model, loader, names, out_dir, icfg, value_range, device, **_):
    count = 0
    for latents, indices in loader:
        images = _to_unit(model.decode_latents(latents.to(device)), value_range)
        for i, idx in enumerate(indices.tolist()):
            save_image(images[i].cpu(), _out_path(out_dir, _name(names, idx), ".png"))
        count += len(latents)
    return {"num_images": count}


def _load_prompts(spec):
    """``inference.prompts``: a list of strings, or a text file with one per line."""
    if spec is None:
        return None
    if isinstance(spec, str):
        with open(spec, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return [str(p) for p in spec]


def _sample(model, out_dir, icfg, device):
    """Generate images with a diffusion model; optionally keep their latents.

    Unconditional: ``num_images`` samples. Text-conditioned: with
    ``prompts``, ``images_per_prompt`` samples per prompt (``prompts.json``
    maps each image to its prompt); without, ``num_images`` unconditional ones.
    """
    if not hasattr(model, "sample"):
        raise TypeError(f"task 'sample' needs a diffusion model, got {type(model).__name__}")
    prompts = _load_prompts(icfg.get("prompts"))
    if prompts:
        per_prompt = int(icfg.get("images_per_prompt", 1))
        jobs = [p for p in prompts for _ in range(per_prompt)]
    else:
        jobs = [None] * int(icfg.get("num_images", 16))
    batch_size = int(icfg.get("batch_size", 16))
    gen = torch.Generator().manual_seed(int(icfg.get("seed", 0)))
    extra = {}
    if prompts:
        extra.update(_guidance_kwargs(icfg))
    writer = None
    if icfg.get("save_latents", False):
        writer = _ShardWriter(out_dir, icfg.get("shard_size", 4096),
                              getattr(torch, icfg.get("latent_dtype", "float32")))
    prompt_of = {}
    for start in range(0, len(jobs), batch_size):
        batch_prompts = jobs[start:start + batch_size]
        n = len(batch_prompts)
        if prompts:
            extra["prompts"] = batch_prompts
        latents = model.sample(n, generator=gen, steps=icfg.get("steps"),
                               eta=float(icfg.get("eta", 0.0)), **extra)
        images = model.to_unit(model.decode(latents)).cpu()
        names = [f"sample_{start + i:05d}" for i in range(n)]
        for name, img in zip(names, images):
            save_image(img, _out_path(out_dir, name, ".png"))
        if prompts:
            prompt_of.update(zip(names, batch_prompts))
        if writer is not None:
            writer.add(latents.float().cpu(), names)
    if writer is not None:
        writer.flush()
    if prompt_of:
        with open(os.path.join(out_dir, "prompts.json"), "w", encoding="utf-8") as f:
            json.dump(prompt_of, f, indent=2)
    summary = {"num_images": len(jobs), "seed": int(icfg.get("seed", 0)),
               "steps": icfg.get("steps") or getattr(model, "num_inference_steps", None)}
    if prompts:
        summary.update({"num_prompts": len(prompts), **_guidance_summary(model, icfg)})
    return summary


def _guidance_kwargs(icfg):
    """Classifier-free guidance options of the sample / evaluate tasks."""
    return {"guidance_scale": icfg.get("guidance_scale"), "negative_prompt": icfg.get("negative_prompt"),
            "guidance_rescale": float(icfg.get("guidance_rescale") or 0.0)}


def _guidance_summary(model, icfg):
    scale = icfg.get("guidance_scale")
    return {"guidance_scale": getattr(model, "guidance_scale", None) if scale is None else float(scale),
            "negative_prompt": icfg.get("negative_prompt"),
            "guidance_rescale": float(icfg.get("guidance_rescale") or 0.0)}


def _no_autocast(device):
    """Metrics run in full precision even when sampling uses autocast."""
    return torch.autocast(device_type=device.type, enabled=False)


def _evaluate(model, loader, names, out_dir, icfg, value_range, device, **_):
    """FID and prompt-match score of generated images against real ones.

    The real images (``input``, e.g. the validation faces, transformed to the
    model's resolution) are the FID reference. For a text-conditioned model
    with ``captions_file``, the prompts are their captions: sample ``i`` uses
    caption ``i // R`` of real image ``i % R`` (R = real images with
    captions), so 5000 samples from 1000 faces use 5 captions of each. The
    real images scored against their first caption give the reference
    prompt-match score. Writes ``metrics.json``, and the first
    ``save_images`` samples as PNG (with ``prompts.json``).
    """
    if not hasattr(model, "sample"):
        raise TypeError(f"task 'evaluate' needs a diffusion model, got {type(model).__name__}")
    if names is None:
        raise ValueError("task 'evaluate' needs an input dataset with names (e.g. latent_diffusion.data.ImageFolder)")
    conditional = getattr(model, "conditional", False)
    captions = [None] * len(names)
    if conditional and icfg.get("captions_file"):
        lookup = caption_lookup(icfg["captions_file"])
        captions = [lookup(os.path.basename(n).removesuffix(FLIP_SUFFIX)) for n in names]
    captioned = [i for i, c in enumerate(captions) if c]
    if conditional and not captioned:
        print("evaluate: no captions for the real images; sampling with the empty prompt")

    fid_feature = icfg.get("fid_feature", 2048)
    fid = metrics_lib.build_fid(fid_feature, device) if fid_feature else None
    scorer = None
    if captioned and icfg.get("text_score"):
        scorer = instantiate_from_config(icfg["text_score"]).eval().to(device)

    num_real, real_scores = 0, []
    for images, indices in loader:
        unit = _to_unit(images, value_range)
        with _no_autocast(device):
            if fid is not None:
                fid.update(unit.to(fid.device), real=True)
            if scorer is not None:
                keep = [k for k, i in enumerate(indices.tolist()) if captions[i]]
                if keep:
                    texts = [captions[indices[k].item()][0] for k in keep]
                    real_scores.append(scorer(unit[keep].to(device), texts).float().cpu())
        num_real += len(images)

    num_images = int(icfg.get("num_images", 1000))
    if captioned:
        prompts = []
        for i in range(num_images):
            caps = captions[captioned[i % len(captioned)]]
            prompts.append(caps[(i // len(captioned)) % len(caps)])
    else:
        prompts = None
    batch_size = int(icfg.get("batch_size", 16))
    save_images = int(icfg.get("save_images", 0))
    gen = torch.Generator().manual_seed(int(icfg.get("seed", 0)))
    extra = _guidance_kwargs(icfg) if conditional else {}
    scores, prompt_of = [], {}
    for start in range(0, num_images, batch_size):
        n = min(batch_size, num_images - start)
        batch_prompts = prompts[start:start + n] if prompts else None
        latents = model.sample(n, generator=gen, steps=icfg.get("steps"), eta=float(icfg.get("eta", 0.0)),
                               prompts=batch_prompts, **extra)
        images = model.to_unit(model.decode(latents))
        with _no_autocast(device):
            if fid is not None:
                fid.update(images.float().to(fid.device), real=False)
            if scorer is not None:
                scores.append(scorer(images, batch_prompts).float().cpu())
        for i in range(max(0, min(n, save_images - start))):
            name = f"sample_{start + i:05d}"
            save_image(images[i].float().cpu(), _out_path(out_dir, name, ".png"))
            if batch_prompts:
                prompt_of[name] = batch_prompts[i]

    metrics = {"num_images": num_images, "num_real": num_real, "seed": int(icfg.get("seed", 0)),
               "steps": icfg.get("steps") or getattr(model, "num_inference_steps", None),
               "eta": float(icfg.get("eta", 0.0))}
    if conditional:
        metrics.update(_guidance_summary(model, icfg))
    if fid is not None:
        with _no_autocast(device):
            metrics["fid"] = float(fid.compute())
        metrics["fid_feature"] = int(fid_feature)
    if scores:
        scores = torch.cat(scores)
        metrics.update({"text_score": float(scores.mean()), "text_score_std": float(scores.std()),
                        "text_score_real": float(torch.cat(real_scores).mean()) if real_scores else None,
                        "text_score_model": (icfg["text_score"].get("params") or {}).get("version")})
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if prompt_of:
        with open(os.path.join(out_dir, "prompts.json"), "w", encoding="utf-8") as f:
            json.dump(prompt_of, f, indent=2)
    return dict(metrics)
