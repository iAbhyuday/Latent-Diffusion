"""End-to-end: fit the debug configs on CPU, then run every inference task
on the resulting checkpoint. Takes well under a minute; no downloads except
the VGG weights used by the VQ-VAE perceptual loss (and lpips for the VAE)."""
import json
import os

import pytest
import torch

import main
from latent_diffusion.config import load_config
from latent_diffusion.inference import run_inference

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit(config_name, out_root, monkeypatch, extra=()):
    monkeypatch.setenv("OUTPUT_ROOT", str(out_root))
    main.main(["fit", "-c", os.path.join(REPO, "configs", "debug", config_name), *extra])
    name = load_config(os.path.join(REPO, "configs", "debug", config_name))["name"]
    return os.path.join(out_root, name)


def infer(task, ckpt, out_dir, input_cfg, **inference):
    cfg = {
        "inference": {"task": task, "checkpoint": ckpt, "output_dir": str(out_dir),
                      "device": "cpu", "batch_size": 4, **inference},
        "input": input_cfg,
    }
    return run_inference(cfg)


@pytest.mark.parametrize("config_name,encode_kwargs", [
    ("tiny-vae.yaml", {"sample": False}),
    ("tiny-vq.yaml", {}),
])
def test_fit_then_reconstruct_encode_decode(config_name, encode_kwargs, tmp_path, monkeypatch):
    if config_name == "tiny-vae.yaml":
        pytest.importorskip("lpips")
    run_dir = fit(config_name, tmp_path / "runs", monkeypatch)
    ckpt = os.path.join(run_dir, "checkpoints", "last.ckpt")
    assert os.path.exists(ckpt)

    # Checkpoint carries the resolved config and the EMA state
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["config"]["model"]["target"].startswith("latent_diffusion.models.")
    if "callbacks" in state["config"] and state["config"]["callbacks"].get("ema"):
        assert any("EMA" in k for k in state["callbacks"])
    assert os.path.exists(os.path.join(run_dir, "config.yaml"))

    images = {"target": "latent_diffusion.data.RandomImages",
              "params": {"num_images": 6, "resolution": 32,
                         "value_range": state["config"]["value_range"]}}

    rec = infer("reconstruct", ckpt, tmp_path / "rec", images, encode_kwargs=encode_kwargs)
    assert rec["metrics"]["num_images"] == 6
    assert len([f for f in os.listdir(tmp_path / "rec") if f.endswith(".png")]) == 6

    enc = infer("encode", ckpt, tmp_path / "lat", images, encode_kwargs=encode_kwargs, shard_size=4)
    meta = json.load(open(tmp_path / "lat" / "meta.json"))
    assert meta["num_latents"] == 6 and meta["num_shards"] == 2
    assert enc["meta"]["latent_shape"][1:] == [16, 16]  # one downsample: 32 -> 16

    dec = infer("decode", ckpt, tmp_path / "dec",
                {"target": "latent_diffusion.data.LatentShards",
                 "params": {"root": str(tmp_path / "lat")}})
    assert dec["num_images"] == 6
    assert sorted(os.listdir(tmp_path / "dec")) == [f"random_{i:05d}.png" for i in range(6)]


def test_resume_restores_ema(tmp_path, monkeypatch):
    pytest.importorskip("lpips")
    run_dir = fit("tiny-vae.yaml", tmp_path / "runs", monkeypatch)
    ckpt = os.path.join(run_dir, "checkpoints", "last.ckpt")
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    # last.ckpt must hold the final epoch even when val_loss did not improve
    # (2 epochs x 4 batches: 4 generator steps + discriminator steps after disc_start)
    first = load(ckpt)
    assert first["epoch"] >= 1, first["epoch"]
    fit("tiny-vae.yaml", tmp_path / "runs", monkeypatch,
        ["--resume", ckpt, "--set", "trainer.max_epochs=3"])
    state = load(ckpt)
    assert state["global_step"] > first["global_step"]   # resumed run kept training
    ema = next(v for k, v in state["callbacks"].items() if "EMA" in k)
    assert len(ema["ema_state"]) > 0
