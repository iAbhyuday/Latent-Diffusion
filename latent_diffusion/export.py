"""Slim, inference-only checkpoints.

A training checkpoint holds much more than inference needs: the raw weights
and their EMA copy, optimizer state, and for an autoencoder the
discriminator and the perceptual loss (LPIPS, which also pulls in VGG
weights). `slim_checkpoint` keeps one set of weights (EMA by default) and
drops the rest:

* model parameters and buffers only (no optimizer, scheduler, callback or
  loop state, so training cannot resume from it);
* the run config, with the training-only components (discriminator,
  perceptual loss, optimizers, schedules) removed where the model class
  allows them to be left out, so loading builds no losses;
* optionally float16 weights (half the size again).

It loads anywhere a full checkpoint does (`latent_diffusion.inference.load_model`,
the ``first_stage`` of a diffusion model, the playground). For a diffusion
model, ``first_stage`` points its config at a slim autoencoder too.
"""
import copy
import inspect
import os

import torch

from latent_diffusion.config import get_obj_from_str, instantiate_from_config

# Constructor arguments only training uses; dropped when the class defaults them to None
TRAINING_ONLY = ("discriminator", "perceptual_loss", "optimizer", "disc_optimizer", "scheduler", "disc_scheduler")


def _optional_training_args(target: str):
    params = inspect.signature(get_obj_from_str(target)).parameters
    return [name for name in TRAINING_ONLY if name in params and params[name].default is None]


def slim_checkpoint(src: str, dst: str, use_ema: bool = True, half: bool = False, first_stage: str = None) -> dict:
    """Write an inference-only copy of checkpoint ``src`` (local or hf://) to ``dst``.

    Returns a summary: sizes, dropped config entries, parameter count.
    """
    from latent_diffusion.inference import checkpoint_sha256, ema_weights
    from latent_diffusion.hub import resolve_checkpoint

    path = resolve_checkpoint(src)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config")
    if config is None:
        raise ValueError(f"{src} has no stored config (not written by main.py fit)")
    config = copy.deepcopy(config)
    model_cfg = config["model"]
    params = model_cfg.setdefault("params", {})
    dropped = [name for name in _optional_training_args(model_cfg["target"]) if params.pop(name, None) is not None]
    if first_stage is not None:
        if not isinstance(params.get("first_stage"), dict):
            raise ValueError("first_stage given, but the model config has no first_stage")
        params["first_stage"] = {**params["first_stage"], "checkpoint": first_stage}

    state = dict(ckpt["state_dict"])
    ema = ema_weights(ckpt) if use_ema else None
    if ema:
        state.update(ema)
    model = instantiate_from_config(model_cfg)       # the slim model: tells which tensors to keep
    wanted = model.state_dict()
    missing = [k for k in wanted if k not in state]
    if missing:
        raise KeyError(f"{src}: no weights for {missing[:5]}")
    slim_state = {k: state[k] for k in wanted}
    if half:
        slim_state = {k: v.half() if v.is_floating_point() else v for k, v in slim_state.items()}
    model.load_state_dict(slim_state)                 # strict: the slim config and weights agree

    out = {
        "state_dict": slim_state,
        "config": config,
        "weights": "ema" if ema else "raw",
        "slim": {"source": src, "source_sha256": checkpoint_sha256(src), "half": bool(half),
                 "dropped_config": dropped, "first_stage": first_stage},
    }
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(out, dst)
    return {"source": src, "output": dst, "weights": out["weights"], "half": bool(half),
            "dropped_config": dropped, "dropped_tensors": len(state) - len(slim_state),
            "parameters": sum(v.numel() for v in slim_state.values()),
            "source_mb": round(os.path.getsize(path) / 1e6, 1), "output_mb": round(os.path.getsize(dst) / 1e6, 1)}
