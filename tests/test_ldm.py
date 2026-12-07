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


def test_latents_are_centred_per_channel_from_meta(tmp_path):
    shift = [float(c) for c in range(8)]
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"suggested_scale_factor": 0.1, "suggested_centered_scale_factor": 0.5,
                                "suggested_shift_factor": shift}))

    model = tiny_ldm(scale_factor=None, latent_meta=str(meta))
    model.setup("fit")
    assert model.shift_factor.tolist() == shift and float(model.scale_factor) == 0.5
    latents = torch.randn(2, 8, 16, 16) + torch.tensor(shift).view(1, 8, 1, 1)
    z = model.to_model_space(latents)
    assert torch.allclose(z.mean(dim=(0, 2, 3)), torch.zeros(8), atol=0.15)   # centred
    assert torch.allclose(model.from_model_space(z), latents, atol=1e-5)       # exact inverse

    # Sampling undoes the shift: the U-Net's output space is centred
    sampled = model.eval().sample(2, generator=torch.Generator().manual_seed(0), steps=2)
    model.shift_factor.zero_()
    unshifted = model.sample(2, generator=torch.Generator().manual_seed(0), steps=2)
    assert torch.allclose(sampled - unshifted, torch.tensor(shift).view(1, 8, 1, 1).expand_as(sampled), atol=1e-4)

    plain = tiny_ldm(scale_factor=None, latent_meta=str(meta), center_latents=False)
    plain.setup("fit")
    assert plain.shift_factor.abs().sum() == 0 and float(plain.scale_factor) == pytest.approx(0.1)

    explicit = tiny_ldm(scale_factor=None, latent_meta=str(meta), shift_factor=2.0)
    explicit.setup("fit")
    assert explicit.shift_factor.tolist() == [2.0] * 8 and float(explicit.scale_factor) == 0.5

    with pytest.raises(ValueError, match="3 values for 8"):
        tiny_ldm(shift_factor=[1.0, 2.0, 3.0])


def test_old_meta_and_old_checkpoints_still_work(tmp_path):
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"suggested_scale_factor": 0.25}))   # encoded before per-channel stats
    model = tiny_ldm(scale_factor=None, latent_meta=str(meta))
    model.setup("fit")
    assert model.shift_factor.abs().sum() == 0 and float(model.scale_factor) == 0.25

    old_state = {k: v for k, v in model.state_dict().items() if k != "shift_factor"}
    fresh = tiny_ldm(shift_factor=5.0)
    fresh.load_state_dict(old_state)                                # strict: no missing-key error
    assert fresh.shift_factor.abs().sum() == 0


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
    all_latents = torch.cat([torch.load(p, weights_only=False)["latents"].float()
                             for p in sorted(glob.glob(str(lat / "*.pt")))])
    ch_mean = all_latents.mean(dim=(0, 2, 3))
    assert torch.allclose(torch.tensor(meta["suggested_shift_factor"]), ch_mean, atol=1e-4)
    assert torch.allclose(torch.tensor(meta["latent_channel_std"]),
                          all_latents.transpose(0, 1).flatten(1).std(1, unbiased=False), atol=1e-4)
    assert meta["latent_mean"] == pytest.approx(all_latents.mean().item(), abs=1e-4)
    assert meta["latent_std"] == pytest.approx(all_latents.std(unbiased=False).item(), abs=1e-4)
    centred_std = (all_latents - ch_mean.view(1, -1, 1, 1)).std(unbiased=False).item()
    assert meta["suggested_centered_scale_factor"] == pytest.approx(1 / centred_std, rel=1e-4)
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
    assert all(k.startswith("unet.") or k in ("scale_factor", "shift_factor")
               for k in state["state_dict"])                                               # no first stage
    sd = state["state_dict"]
    assert float(sd["scale_factor"]) == pytest.approx(meta["suggested_centered_scale_factor"], rel=1e-5)
    assert torch.allclose(sd["shift_factor"], torch.tensor(meta["suggested_shift_factor"]))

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


# ---- Part 2: caption conditioning and classifier-free guidance -------------------
TINY_LDM_TEXT = os.path.join(REPO, "configs", "debug", "tiny-ldm-text.yaml")


def tiny_text_ldm(**params):
    cfg = load_config(TINY_LDM_TEXT)
    cfg["model"]["params"].update(params)
    return instantiate_from_config(cfg["model"])


def test_toy_text_encoder_is_deterministic():
    from latent_diffusion.modules import ToyTextEncoder

    enc = ToyTextEncoder(embed_dim=16, max_length=6)
    a, b = enc(["a red bus", "a cat"]), enc(["a red bus", "a cat"])
    assert a.shape == (2, 6, 16) and torch.equal(a, b)
    assert not torch.equal(a[0], a[1])
    assert torch.count_nonzero(enc([""])) == 0          # the null prompt


def test_captioned_latents_maps_names_and_flips(tmp_path):
    from latent_diffusion.data import CaptionedLatents

    names = ["000000000001", "000000000001__flip", "000000000002", "000000000099"]
    torch.save({"latents": torch.randn(4, 4, 2, 2), "names": names}, tmp_path / "latents_00000.pt")
    caps = tmp_path / "captions.json"
    caps.write_text(json.dumps({"annotations": [
        {"id": 2, "image_id": 1, "caption": "second caption of one "},
        {"id": 1, "image_id": 1, "caption": "first caption of one"},
        {"id": 3, "image_id": 2, "caption": "only caption of two"}]}))
    ds = CaptionedLatents(str(tmp_path), str(caps), random_caption=False)
    assert len(ds) == 3                                  # image 99 has no captions
    assert [ds[i][1] for i in range(3)] == ["first caption of one", "first caption of one", "only caption of two"]
    rand = CaptionedLatents(str(tmp_path), str(caps), random_caption=True)
    assert {rand[0][1] for _ in range(50)} == {"first caption of one", "second caption of one"}


def test_captioned_latents_reads_a_plain_caption_mapping(tmp_path):
    from latent_diffusion.data import CaptionedLatents

    names = ["9", "9__flip", "29000", "5"]
    torch.save({"latents": torch.randn(4, 4, 2, 2), "names": names}, tmp_path / "latents_00000.pt")
    caps = tmp_path / "captions.json"
    caps.write_text(json.dumps({"9": ["man, beard"], "29000": ["woman, smiling", "lady, grinning"]}))
    ds = CaptionedLatents(str(tmp_path), str(caps), random_caption=False)
    assert ds.names == ["9", "9__flip", "29000"]          # "5" has no caption
    assert [ds[i][1] for i in range(3)] == ["man, beard", "man, beard", "woman, smiling"]
    rand = CaptionedLatents(str(tmp_path), str(caps), random_caption=True)
    assert {rand[2][1] for _ in range(50)} == {"woman, smiling", "lady, grinning"}
    caps.write_text(json.dumps(["not", "a", "mapping"]))
    with pytest.raises(ValueError, match="expected COCO captions JSON"):
        CaptionedLatents(str(tmp_path), str(caps))


def _load_faces_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "prepare_faces_captions", os.path.join(REPO, "scripts", "prepare_faces_captions.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_faces_csv(path, ids):
    rows = ["image,caption"] + [f'{i:05d}.jpg,"{"male" if i % 2 else "female"},small Nose,Smiling."' for i in ids]
    path.write_text("\n".join(rows) + "\n")


def _write_faces_txt(folder, ids):
    folder.mkdir(parents=True, exist_ok=True)
    for i in ids:
        who = "man" if i % 2 else "woman"
        (folder / f"{i}.txt").write_text(f"This {who} is smiling. \n\nThe {who}  has brown hair.\n")


def test_prepare_faces_captions_from_txt_files(tmp_path):
    script = _load_faces_script()
    _write_faces_txt(tmp_path / "celeba-caption", [0, 1, 9, 10, 29000])
    stats = script.convert(str(tmp_path / "out"), txt_dir=str(tmp_path / "celeba-caption"), val_start=29000)
    assert stats == {"images": 5, "train": 4, "val": 1, "captions_per_image": [2, 2]}
    captions = json.load(open(tmp_path / "out" / "captions.json"))
    assert list(captions) == ["0", "1", "9", "10", "29000"]                 # numeric order
    assert captions["9"] == ["This man is smiling.", "The man has brown hair."]   # blank lines dropped, spaces tidied
    assert (tmp_path / "out" / "val.txt").read_text().split() == ["29000"]
    with pytest.raises(ValueError, match="exactly one"):
        script.convert(str(tmp_path / "out"))


def test_prepare_faces_captions_from_csv(tmp_path):
    script = _load_faces_script()
    _write_faces_csv(tmp_path / "caps.csv", [0, 1, 9, 10, 29000, 29001])
    stats = script.convert(str(tmp_path / "out"), csv_path=str(tmp_path / "caps.csv"), val_start=29000)
    assert stats == {"images": 6, "train": 4, "val": 2, "captions_per_image": [1, 1]}
    captions = json.load(open(tmp_path / "out" / "captions.json"))
    assert list(captions) == ["0", "1", "9", "10", "29000", "29001"]       # 00009.jpg -> "9", numeric order
    assert captions["9"] == ["male, small nose, smiling"]                   # lower case, spaced, no full stop
    assert (tmp_path / "out" / "train.txt").read_text().split() == ["0", "1", "9", "10"]
    assert (tmp_path / "out" / "val.txt").read_text().split() == ["29000", "29001"]


def test_image_folder_names_file_and_draft(tmp_path):
    from PIL import Image
    from latent_diffusion.data import ImageFolder

    for i in range(4):
        Image.new("RGB", (64, 64), (i * 60, 0, 0)).save(tmp_path / f"{i}.jpg")
    (tmp_path / "keep.txt").write_text("1\n3\n7\n")                     # 7 does not exist
    ds = ImageFolder(str(tmp_path), names_file=str(tmp_path / "keep.txt"), draft_size=16)
    assert ds.names == ["1", "3"]
    img, index = ds[0]
    assert index == 0 and min(img.size) >= 16 and max(img.size) <= 64   # drafted, never below draft_size


def test_faces_stage1_config_trains_from_scratch_on_faces():
    cfg = load_config(os.path.join(REPO, "configs", "kaggle", "faces-kl.yaml"))
    assert "init_from" not in cfg                                         # no COCO autoencoder
    assert cfg["model"]["target"] == "latent_diffusion.models.VAE"
    for split, names in (("train", "train.txt"), ("validation", "val.txt")):
        params = cfg["data"]["params"][split]["params"]
        assert params["root"] == cfg["faces_root"] and params["names_file"].endswith(names)
    # lr 2.9e-4 assumes effective batch 64: 16 per GPU x 2 GPUs x 2 accumulation
    assert cfg["data"]["params"]["batch_size"] * cfg["trainer"]["devices"] * cfg["model"]["params"]["grad_acc_steps"] == 64


def test_faces_text_config_builds_cross_attention_unet():
    cfg = load_config(os.path.join(REPO, "configs", "ldm", "faces-kl-text.yaml"))
    params = cfg["model"]["params"]
    assert params["conditioning"]["target"] == "latent_diffusion.modules.FrozenSiglipTextEncoder"
    unet = instantiate_from_config(params["unet"])
    assert unet.config.cross_attention_dim == 768
    assert 26e6 < sum(p.numel() for p in unet.parameters()) < 28e6
    assert cfg["data"]["params"]["train"]["target"] == "latent_diffusion.data.CaptionedLatents"


def test_faces_style_end_to_end(tmp_path, monkeypatch):
    """Image folder + names_file split -> encode with flips -> text LDM on a plain
    caption mapping -> prompted samples (tiny models, toy text encoder)."""
    from PIL import Image

    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    faces = tmp_path / "faces"
    faces.mkdir()
    gen = torch.Generator().manual_seed(0)
    for i in range(8):
        pixels = (torch.rand(40, 40, 3, generator=gen) * 255).to(torch.uint8).numpy()
        Image.fromarray(pixels).save(faces / f"{i}.jpg")
    _write_faces_txt(tmp_path / "celeba-caption", range(8))
    prep = tmp_path / "prep"
    _load_faces_script().convert(str(prep), txt_dir=str(tmp_path / "celeba-caption"), val_start=6)

    main.main(["fit", "-c", TINY_VQ])                                       # 4 x 16 x 16 latents
    vq_ckpt = str(tmp_path / "runs" / "debug-tiny-vq" / "checkpoints" / "last.ckpt")
    transform = [{"target": "torchvision.transforms.Resize", "params": {"size": 32}},
                 {"target": "torchvision.transforms.CenterCrop", "params": {"size": 32}},
                 {"target": "torchvision.transforms.ToTensor"}]
    for split, flip in (("train", True), ("val", False)):
        run_inference({"inference": {"task": "encode", "checkpoint": vq_ckpt, "output_dir": str(tmp_path / "lat" / split),
                                     "device": "cpu", "batch_size": 4, "flip": flip},
                       "input": {"target": "latent_diffusion.data.ImageFolder",
                                 "params": {"root": str(faces), "names_file": str(prep / f"{split}.txt"),
                                            "draft_size": 32, "transform": transform}}})
    meta = json.load(open(tmp_path / "lat" / "train" / "meta.json"))
    assert meta["num_latents"] == 12 and len(meta["suggested_shift_factor"]) == 4    # 6 train faces x 2

    def captioned(split, random_caption):
        return (f"{{target: latent_diffusion.data.CaptionedLatents, params: {{root: '{tmp_path / 'lat' / split}', "
                f"captions_file: '{prep / 'captions.json'}', random_caption: {str(random_caption).lower()}}}}}")
    main.main(["fit", "-c", TINY_LDM_TEXT, "--set",
               "model.params.unet.params.in_channels=4", "model.params.unet.params.out_channels=4",
               "model.params.scale_factor=null", f"model.params.latent_meta={tmp_path / 'lat' / 'train' / 'meta.json'}",
               f"model.params.first_stage={{checkpoint: '{vq_ckpt}'}}",
               f"data.params.train={captioned('train', True)}", f"data.params.validation={captioned('val', False)}",
               "data.params.batch_size=4",
               "callbacks.samples={target: latent_diffusion.callbacks.SampleImages, "
               "params: {steps: 2, prompts: [This man is smiling., This woman is smiling.]}}"])
    ldm_ckpt = str(tmp_path / "runs" / "debug-tiny-ldm-text" / "checkpoints" / "last.ckpt")
    sd = torch.load(ldm_ckpt, map_location="cpu", weights_only=False)["state_dict"]
    assert torch.allclose(sd["shift_factor"], torch.tensor(meta["suggested_shift_factor"]))

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("This woman is smiling, young.\nThe man has brown hair.\n")   # commas: from a file
    out = tmp_path / "samples"
    summary = run_inference({"inference": {"task": "sample", "checkpoint": ldm_ckpt, "output_dir": str(out),
                                           "device": "cpu", "prompts": str(prompts), "images_per_prompt": 2,
                                           "steps": 2, "guidance_scale": 3.0}})
    assert summary["num_images"] == 4 and summary["num_prompts"] == 2


def test_caption_dropout_rate():
    torch.manual_seed(0)
    model = tiny_text_ldm(cond_drop_prob=0.3)
    dropped = model._drop_captions(["x"] * 10000)
    assert abs(dropped.count("") / 10000 - 0.3) < 0.02
    assert tiny_text_ldm(cond_drop_prob=0.0)._drop_captions(["a", "b"]) == ["a", "b"]


def test_sampler_does_not_clip_latents():
    # diffusers defaults to clip_sample=True, which clamps predicted latents to [-1, 1]
    model = tiny_ldm()
    assert model.noise_scheduler.config.clip_sample          # the default we must override
    assert model.make_sampler().config.clip_sample is False

    ddpm = {"target": "diffusers.DDPMScheduler", "params": {"num_train_timesteps": 1000}}
    assert tiny_ldm(sampler=ddpm).make_sampler().config.clip_sample is False
    explicit = {"target": "diffusers.DDIMScheduler",
                "params": {"num_train_timesteps": 1000, "clip_sample": True}}
    assert tiny_ldm(sampler=explicit).make_sampler().config.clip_sample is True   # explicit wins

    # Samples can leave [-1, 1]: with clipping, a large prediction would be clamped
    model = model.eval()
    model.denoise = lambda x, t, cond=None: torch.zeros_like(x)   # x0 estimate = x / sqrt(alpha_bar)
    x = model.to_model_space(model.sample(1, generator=torch.Generator().manual_seed(0), steps=3))
    assert x.abs().max() > 1.0


def test_guided_sampling_matches_cfg_formula():
    model = tiny_text_ldm().eval()
    prompts = ["a red bus", "a cat on a couch"]
    scale = 3.0
    got = model.sample(2, generator=torch.Generator().manual_seed(0), steps=1,
                       prompts=prompts, guidance_scale=scale)

    sampler = model.make_sampler()
    sampler.set_timesteps(1)
    x = torch.randn((2, *model.latent_shape), generator=torch.Generator().manual_seed(0))
    t = sampler.timesteps[0]
    tb = torch.full((2,), int(t), dtype=torch.long)
    out_c = model.denoise(x, tb, model.encode_text(prompts))
    out_u = model.denoise(x, tb, model.encode_text(["", ""]))
    expected = sampler.step(out_u + scale * (out_c - out_u), t, x).prev_sample / model.scale_factor
    assert torch.allclose(got, expected, atol=1e-5)


def test_prompt_handling():
    cond = tiny_text_ldm().eval()
    assert cond.sample(2, steps=1).shape == (2, 8, 16, 16)                   # no prompts: unconditional
    assert cond.sample(2, steps=1, prompts="a red bus").shape[0] == 2         # one prompt, repeated
    with pytest.raises(ValueError, match="prompts for"):
        cond.sample(3, steps=1, prompts=["a", "b"])
    with pytest.raises(ValueError, match="unconditional"):
        tiny_ldm().sample(1, steps=1, prompts=["a"])
    bad = tiny_text_ldm(conditioning={"target": "latent_diffusion.modules.ToyTextEncoder",
                                      "params": {"embed_dim": 16}})
    with pytest.raises(ValueError, match="cross_attention_dim"):
        bad.encode_text(["a"])


def test_coco_text_config_builds_cross_attention_unet():
    cfg = load_config(os.path.join(REPO, "configs", "ldm", "coco17-kl-text.yaml"))
    unet_cfg = cfg["model"]["params"]["unet"]
    assert unet_cfg["target"] == "diffusers.UNet2DConditionModel"
    unet = instantiate_from_config(unet_cfg)
    assert unet.config.cross_attention_dim == 768
    assert cfg["model"]["params"]["conditioning"]["target"].endswith("FrozenCLIPTextEncoder")
    assert cfg["data"]["params"]["validation"]["params"]["random_caption"] is False


def test_text_end_to_end_train_and_prompted_sampling(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    main.main(["fit", "-c", TINY_VQ])                                         # first stage: 4 x 16 x 16 latents
    vq_ckpt = str(tmp_path / "runs" / "debug-tiny-vq" / "checkpoints" / "last.ckpt")
    main.main(["fit", "-c", TINY_LDM_TEXT, "--set",
               "model.params.unet.params.in_channels=4", "model.params.unet.params.out_channels=4",
               "data.params.train.params.channels=4", "data.params.validation.params.channels=4",
               f"model.params.first_stage={{checkpoint: '{vq_ckpt}'}}",
               "callbacks.samples={target: latent_diffusion.callbacks.SampleImages, "
               "params: {steps: 2, prompts: [a red bus, a cat on a couch]}}"])
    ldm_ckpt = str(tmp_path / "runs" / "debug-tiny-ldm-text" / "checkpoints" / "last.ckpt")
    state = torch.load(ldm_ckpt, map_location="cpu", weights_only=False)
    assert all(k.startswith("unet.") or k in ("scale_factor", "shift_factor")
               for k in state["state_dict"])                                               # no text encoder

    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("a red bus\n\na cat on a couch\n")
    out = tmp_path / "samples"
    summary = run_inference({"inference": {"task": "sample", "checkpoint": ldm_ckpt, "output_dir": str(out),
                                           "device": "cpu", "prompts": str(prompts_file),
                                           "images_per_prompt": 2, "batch_size": 3, "steps": 2,
                                           "guidance_scale": 2.0}})
    assert summary["num_images"] == 4 and summary["num_prompts"] == 2
    mapping = json.load(open(out / "prompts.json"))
    assert mapping == {"sample_00000": "a red bus", "sample_00001": "a red bus",
                       "sample_00002": "a cat on a couch", "sample_00003": "a cat on a couch"}
    assert len([f for f in os.listdir(out) if f.endswith(".png")]) == 4


def test_frozen_siglip_text_encoder_wrapper():
    """Real transformers SigLIP path, on HF's tiny random-weight test model.
    Skips when it cannot be downloaded (offline)."""
    pytest.importorskip("transformers")
    from latent_diffusion.modules import FrozenSiglipTextEncoder

    try:
        enc = FrozenSiglipTextEncoder(version="hf-internal-testing/tiny-random-SiglipModel")
    except Exception as err:  # no network / hub unavailable
        pytest.skip(f"tiny SigLIP test model unavailable: {err}")
    out = enc(["woman, smiling, blonde hair", ""])
    assert out.shape == (2, 64, enc.embed_dim)          # always padded to the full 64 tokens
    assert not any(p.requires_grad for p in enc.parameters())
    assert torch.equal(out, enc(["woman, smiling, blonde hair", ""]))
    assert enc(["word " * 200]).shape == (1, 64, enc.embed_dim)         # truncated


def test_frozen_clip_text_encoder_wrapper():
    """Real transformers CLIP path, on HF's tiny random-weight test model (~640 KB).
    Skips when it cannot be downloaded (offline)."""
    pytest.importorskip("transformers")
    from latent_diffusion.modules import FrozenCLIPTextEncoder

    try:
        enc = FrozenCLIPTextEncoder(version="hf-internal-testing/tiny-random-CLIPModel", max_length=16)
    except Exception as err:  # no network / hub unavailable
        pytest.skip(f"tiny CLIP test model unavailable: {err}")
    out = enc(["a cat sleeping on a couch", ""])
    assert out.shape == (2, 16, enc.embed_dim)
    assert not any(p.requires_grad for p in enc.parameters())
    assert torch.equal(out, enc(["a cat sleeping on a couch", ""]))
    assert enc(["word " * 100]).shape == (1, 16, enc.embed_dim)          # truncated to max_length


def test_negative_prompt_replaces_the_empty_prompt_in_guidance():
    model = tiny_text_ldm().eval()
    prompts, negative, scale = ["a red bus", "a cat on a couch"], "a plate of food", 3.0
    got = model.sample(2, generator=torch.Generator().manual_seed(0), steps=1,
                       prompts=prompts, guidance_scale=scale, negative_prompt=negative)

    sampler = model.make_sampler()
    sampler.set_timesteps(1)
    x = torch.randn((2, *model.latent_shape), generator=torch.Generator().manual_seed(0))
    t = sampler.timesteps[0]
    tb = torch.full((2,), int(t), dtype=torch.long)
    out_c = model.denoise(x, tb, model.encode_text(prompts))
    out_n = model.denoise(x, tb, model.encode_text([negative] * 2))
    expected = sampler.step(out_n + scale * (out_c - out_n), t, x).prev_sample / model.scale_factor
    assert torch.allclose(got, expected, atol=1e-5)

    plain = model.sample(2, generator=torch.Generator().manual_seed(0), steps=1, prompts=prompts,
                         guidance_scale=scale)
    assert not torch.allclose(got, plain)
    with pytest.raises(ValueError, match="negative prompts for"):
        model.sample(2, steps=1, prompts=prompts, negative_prompt=["a", "b", "c"])
    with pytest.raises(ValueError, match="unconditional"):
        tiny_ldm().sample(1, steps=1, negative_prompt="blurry")


def test_guidance_rescale():
    from latent_diffusion.models import LatentDiffusion

    gen = torch.Generator().manual_seed(0)
    cond = torch.randn(3, 4, 8, 8, generator=gen)
    guided = 4 * torch.randn(3, 4, 8, 8, generator=gen) + 1
    full = LatentDiffusion._rescale_guidance(guided, cond, 1.0)
    assert torch.allclose(full.std(dim=(1, 2, 3)), cond.std(dim=(1, 2, 3)), atol=1e-5)   # per-sample std matched
    assert torch.allclose(full / guided, (full / guided)[:, :1, :1, :1].expand_as(full), atol=1e-5)   # only scaled
    half = LatentDiffusion._rescale_guidance(guided, cond, 0.5)
    assert torch.allclose(half, 0.5 * full + 0.5 * guided, atol=1e-5)

    model = tiny_text_ldm().eval()
    kw = dict(steps=2, prompts=["a red bus", "a cat"], guidance_scale=5.0)
    base = model.sample(2, generator=torch.Generator().manual_seed(0), **kw)
    off = model.sample(2, generator=torch.Generator().manual_seed(0), guidance_rescale=0.0, **kw)
    on = model.sample(2, generator=torch.Generator().manual_seed(0), guidance_rescale=0.7, **kw)
    assert torch.equal(base, off) and not torch.allclose(base, on)


class _ToyFeatures(torch.nn.Module):
    """Stand-in for Inception in FID: 2x2 average colours (12 features), no download."""

    def forward(self, images):
        return torch.nn.functional.adaptive_avg_pool2d(images.float(), 2).flatten(1)


class _ToyTextScore(torch.nn.Module):
    """Stand-in for SigLIP: mean brightness, plus 1 for prompts about a man."""

    def forward(self, images, texts):
        return images.float().mean(dim=(1, 2, 3)) + torch.tensor([float("man" in t.split()) for t in texts])


def test_evaluate_task_fid_and_text_score(tmp_path, monkeypatch):
    """Fit a tiny VQ + text LDM, then score samples against an image folder
    with a captions mapping (toy FID features and text scorer, no downloads)."""
    from PIL import Image
    from torchmetrics.image.fid import FrechetInceptionDistance

    import latent_diffusion.metrics as metrics

    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(metrics, "build_fid",
                        lambda feature, device: FrechetInceptionDistance(feature=_ToyFeatures(), normalize=True))
    monkeypatch.setattr(metrics, "ToyTextScore", _ToyTextScore, raising=False)

    main.main(["fit", "-c", TINY_VQ])
    vq_ckpt = str(tmp_path / "runs" / "debug-tiny-vq" / "checkpoints" / "last.ckpt")
    main.main(["fit", "-c", TINY_LDM_TEXT, "--set",
               "model.params.unet.params.in_channels=4", "model.params.unet.params.out_channels=4",
               "data.params.train.params.channels=4", "data.params.validation.params.channels=4",
               f"model.params.first_stage={{checkpoint: '{vq_ckpt}'}}", "callbacks.samples=null"])
    ldm_ckpt = str(tmp_path / "runs" / "debug-tiny-ldm-text" / "checkpoints" / "last.ckpt")

    real = tmp_path / "real"
    real.mkdir()
    gen = torch.Generator().manual_seed(0)
    for i in range(5):
        pixels = (torch.rand(40, 40, 3, generator=gen) * 255).to(torch.uint8).numpy()
        Image.fromarray(pixels).save(real / f"{i}.png")
    captions = {str(i): [f"This {'man' if i % 2 else 'woman'} is smiling.", f"Face {i}, second caption."]
                for i in range(4)}                                    # image 4 has no caption
    (tmp_path / "captions.json").write_text(json.dumps(captions))
    transform = [{"target": "torchvision.transforms.Resize", "params": {"size": 32}},
                 {"target": "torchvision.transforms.ToTensor"}]
    out = tmp_path / "eval"
    summary = run_inference({
        "inference": {"task": "evaluate", "checkpoint": ldm_ckpt, "output_dir": str(out), "device": "cpu",
                      "num_images": 6, "batch_size": 4, "steps": 2, "guidance_scale": 2.0,
                      "negative_prompt": "blurry", "guidance_rescale": 0.5,
                      "captions_file": str(tmp_path / "captions.json"), "save_images": 5,
                      "text_score": {"target": "latent_diffusion.metrics.ToyTextScore"}},
        "input": {"target": "latent_diffusion.data.ImageFolder",
                  "params": {"root": str(real), "transform": transform}}})

    metrics_file = json.load(open(out / "metrics.json"))
    assert summary["task"] == "evaluate" and metrics_file["fid"] == summary["fid"]
    assert metrics_file["num_images"] == 6 and metrics_file["num_real"] == 5
    assert metrics_file["fid"] >= 0 and metrics_file["guidance_rescale"] == 0.5
    assert metrics_file["negative_prompt"] == "blurry" and metrics_file["guidance_scale"] == 2.0
    # sample i uses caption i // 4 of captioned real image i % 4
    prompts = json.load(open(out / "prompts.json"))
    assert prompts == {"sample_00000": "This woman is smiling.", "sample_00001": "This man is smiling.",
                       "sample_00002": "This woman is smiling.", "sample_00003": "This man is smiling.",
                       "sample_00004": "Face 0, second caption."}
    assert len(glob.glob(str(out / "*.png"))) == 5
    # real images vs their first caption: brightness + 1 for the 2 "man" captions out of 4
    assert 0.5 < metrics_file["text_score_real"] < 1.5 and "text_score" in metrics_file
