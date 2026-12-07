"""Slim inference-only checkpoints (latent_diffusion/export.py) give the same outputs as the full ones."""
import os

import pytest
import torch

pytest.importorskip("diffusers")

import main
from latent_diffusion.export import slim_checkpoint
from latent_diffusion.inference import load_model

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEBUG = os.path.join(REPO, "configs", "debug")


def _ckpt(tmp_path, name):
    return str(tmp_path / "runs" / name / "checkpoints" / "last.ckpt")


@pytest.mark.parametrize("config_name, run_name", [("tiny-vae.yaml", "debug-tiny-vae"),
                                                    ("tiny-vq.yaml", "debug-tiny-vq")])
def test_slim_autoencoder_matches_full(config_name, run_name, tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    main.main(["fit", "-c", os.path.join(DEBUG, config_name)])
    full_path, slim_path = _ckpt(tmp_path, run_name), str(tmp_path / "slim" / "ae.ckpt")
    summary = slim_checkpoint(full_path, slim_path)
    assert "perceptual_loss" in summary["dropped_config"] and "optimizer" in summary["dropped_config"]
    assert summary["output_mb"] < summary["source_mb"]

    full, _, full_weights = load_model(full_path)
    slim, run_cfg, slim_weights = load_model(slim_path)
    assert slim_weights == full_weights                             # EMA merged in, and labelled so
    assert "perceptual_loss" not in run_cfg["model"]["params"]
    assert not any(k.startswith(("discriminator.", "perceptual_loss")) for k in slim.state_dict())
    x = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0)) * 2 - 1
    with torch.no_grad():
        z = full.encode_latents(x)
        assert torch.allclose(slim.encode_latents(x), z, atol=1e-6)
        assert torch.allclose(slim.decode_latents(z), full.decode_latents(z), atol=1e-6)
    with pytest.raises(RuntimeError, match="inference-only"):
        slim.configure_optimizers()

    half_path = str(tmp_path / "slim" / "ae-half.ckpt")
    half = slim_checkpoint(full_path, half_path, half=True)
    assert half["output_mb"] < summary["output_mb"]
    slim_half, _, _ = load_model(half_path)                        # loads into a float32 model
    with torch.no_grad():
        assert torch.allclose(slim_half.decode_latents(z), full.decode_latents(z), atol=0.05)


def test_slim_text_ldm_with_slim_first_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    main.main(["fit", "-c", os.path.join(DEBUG, "tiny-vq.yaml")])
    vq = _ckpt(tmp_path, "debug-tiny-vq")
    main.main(["fit", "-c", os.path.join(DEBUG, "tiny-ldm-text.yaml"), "--set",
               "model.params.unet.params.in_channels=4", "model.params.unet.params.out_channels=4",
               "data.params.train.params.channels=4", "data.params.validation.params.channels=4",
               f"model.params.first_stage={{checkpoint: '{vq}'}}", "callbacks.samples=null"])
    ldm = _ckpt(tmp_path, "debug-tiny-ldm-text")

    slim_vq = str(tmp_path / "slim" / "vq.ckpt")
    slim_checkpoint(vq, slim_vq)
    slim_ldm = str(tmp_path / "slim" / "ldm.ckpt")
    summary = slim_checkpoint(ldm, slim_ldm, first_stage=slim_vq)
    assert summary["output_mb"] < summary["source_mb"]

    full, _, full_weights = load_model(ldm)
    slim, run_cfg, weights = load_model(slim_ldm)
    assert run_cfg["model"]["params"]["first_stage"]["checkpoint"] == slim_vq and weights == full_weights
    kw = dict(steps=3, prompts=["a red bus", "a cat"], guidance_scale=2.0)
    a = full.sample(2, generator=torch.Generator().manual_seed(0), **kw)
    b = slim.sample(2, generator=torch.Generator().manual_seed(0), **kw)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(slim.decode(b), full.decode(a), atol=1e-5)   # slim autoencoder decodes the same
    with pytest.raises(ValueError, match="no first_stage"):
        slim_checkpoint(vq, str(tmp_path / "x.ckpt"), first_stage=slim_vq)
