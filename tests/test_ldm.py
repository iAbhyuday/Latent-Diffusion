"""Stage 2 (latent diffusion): model, latent metadata checks, sampling, end to end."""
import glob
import json
import os

import pytest
import torch

pytest.importorskip("diffusers")

import main
from latent_diffusion.config import instantiate_from_config, load_config
from latent_diffusion.inference import checkpoint_sha256, run_inference

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY_LDM = os.path.join(REPO, "configs", "debug", "tiny-ldm.yaml")
TINY_VQ = os.path.join(REPO, "configs", "debug", "tiny-vq.yaml")


def tiny_ldm(**params):
    cfg = load_config(TINY_LDM)
    cfg["model"]["params"].update(params)
    return instantiate_from_config(cfg["model"])


def test_training_targets_match_scheduler():
    model = tiny_ldm()
    z0, noise = torch.randn(3, 8, 16, 16), torch.randn(3, 8, 16, 16)
    t = torch.tensor([10, 400, 900])
    assert torch.equal(model._target(z0, noise, t), noise)                       # epsilon
    v_model = tiny_ldm(noise_scheduler={
        "target": "diffusers.DDPMScheduler",
        "params": {"num_train_timesteps": 1000, "prediction_type": "v_prediction"}})
    expected = v_model.noise_scheduler.get_velocity(z0, noise, t)
    assert torch.allclose(v_model._target(z0, noise, t), expected)


def test_min_snr_weights():
    model = tiny_ldm(snr_gamma=5.0)
    t = torch.tensor([0, 500, 999])
    alphas = model.noise_scheduler.alphas_cumprod[t]
    snr = alphas / (1 - alphas)
    assert torch.allclose(model._snr_weights(t), torch.clamp(snr, max=5.0) / snr)
    assert tiny_ldm()._snr_weights(t) is None


def test_validation_loss_is_deterministic():
    model = tiny_ldm().eval()
    batch = (torch.randn(4, 8, 16, 16), None)
    with torch.no_grad():
        assert torch.equal(model.validation_step(batch, 0), model.validation_step(batch, 0))


def test_sampling_shape_and_seed():
    model = tiny_ldm().eval()
    a = model.sample(2, generator=torch.Generator().manual_seed(0), steps=3)
    b = model.sample(2, generator=torch.Generator().manual_seed(0), steps=3)
    assert a.shape == (2, 8, 16, 16) and torch.equal(a, b)


def test_scale_factor_and_checkpoint_hash_check(tmp_path):
    good, other = tmp_path / "encoder.ckpt", tmp_path / "other.ckpt"
    good.write_bytes(b"autoencoder weights")
    other.write_bytes(b"different weights")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"suggested_scale_factor": 0.5,
                                "checkpoint": str(good), "checkpoint_sha256": checkpoint_sha256(str(good))}))

    model = tiny_ldm(scale_factor=None, latent_meta=str(meta), first_stage={"checkpoint": str(good)})
    assert torch.isnan(model.scale_factor)          # unknown until fit setup
    model.setup("fit")
    assert float(model.scale_factor) == 0.5

    wrong = tiny_ldm(scale_factor=None, latent_meta=str(meta), first_stage={"checkpoint": str(other)})
    with pytest.raises(ValueError, match="different autoencoder"):
        wrong.setup("fit")

    explicit = tiny_ldm(scale_factor=0.25, latent_meta=str(meta), first_stage={"checkpoint": str(good)})
    explicit.setup("fit")
    assert float(explicit.scale_factor) == 0.25     # explicit value wins

    with pytest.raises(RuntimeError, match="scale_factor is unknown"):
        tiny_ldm(scale_factor=None).sample(1, steps=1)


def test_end_to_end_encode_train_sample_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    # 1. stage 1: tiny VQ-VAE (latents 4 x 16 x 16)
    main.main(["fit", "-c", TINY_VQ])
    vq_ckpt = str(tmp_path / "runs" / "debug-tiny-vq" / "checkpoints" / "last.ckpt")

    # 2. encode with flips
    lat = tmp_path / "latents"
    images = {"target": "latent_diffusion.data.RandomImages",
              "params": {"num_images": 6, "resolution": 32, "value_range": [0.0, 1.0]}}
    run_inference({"inference": {"task": "encode", "checkpoint": vq_ckpt, "output_dir": str(lat),
                                 "device": "cpu", "batch_size": 4, "flip": True, "shard_size": 4},
                   "input": images})
    meta = json.load(open(lat / "meta.json"))
    assert meta["num_latents"] == 12 and meta["flip"] is True
    assert meta["checkpoint_sha256"] == checkpoint_sha256(vq_ckpt)
    assert meta["model_target"] == "latent_diffusion.models.VQVAE"
    names = sum((torch.load(p, weights_only=False)["names"] for p in sorted(glob.glob(str(lat / "*.pt")))), [])
    assert sum(n.endswith("__flip") for n in names) == 6

    # 3. stage 2 on those latents, checked against the VQ checkpoint
    shards = f"{{target: latent_diffusion.data.LatentShards, params: {{root: '{lat}'}}}}"
    main.main(["fit", "-c", TINY_LDM, "--set",
               "model.params.unet.params.in_channels=4", "model.params.unet.params.out_channels=4",
               "model.params.scale_factor=null", f"model.params.latent_meta={lat}/meta.json",
               f"model.params.first_stage={{checkpoint: '{vq_ckpt}', use_ema: true}}",
               f"data.params.train={shards}", f"data.params.validation={shards}",
               "callbacks.ema={target: latent_diffusion.callbacks.EMA, params: {decay: 0.5}}",
               "callbacks.samples={target: latent_diffusion.callbacks.SampleImages, "
               "params: {num_images: 2, steps: 2}}"])
    ldm_ckpt = str(tmp_path / "runs" / "debug-tiny-ldm" / "checkpoints" / "last.ckpt")
    state = torch.load(ldm_ckpt, map_location="cpu", weights_only=False)
    assert all(k.startswith("unet.") or k == "scale_factor" for k in state["state_dict"])   # no first stage
    assert abs(float(state["state_dict"]["scale_factor"]) - meta["suggested_scale_factor"]) < 1e-5

    # 4. sample from the checkpoint alone, then decode the sampled latents
    out = tmp_path / "samples"
    summary = run_inference({"inference": {"task": "sample", "checkpoint": ldm_ckpt, "output_dir": str(out),
                                           "device": "cpu", "num_images": 3, "batch_size": 2, "steps": 2,
                                           "save_latents": True}})
    assert summary["weights"] == "ema" and summary["num_images"] == 3
    assert sorted(f for f in os.listdir(out) if f.endswith(".png")) == [f"sample_{i:05d}.png" for i in range(3)]

    dec = tmp_path / "decoded"
    run_inference({"inference": {"task": "decode", "checkpoint": vq_ckpt, "output_dir": str(dec), "device": "cpu"},
                   "input": {"target": "latent_diffusion.data.LatentShards", "params": {"root": str(out)}}})
    assert len([f for f in os.listdir(dec) if f.endswith(".png")]) == 3
