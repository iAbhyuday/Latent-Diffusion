"""The playground's functions (latent_diffusion/playground.py) on tiny models."""
import os

import pytest
import torch

pytest.importorskip("diffusers")

import main
from latent_diffusion.config import instantiate_from_config, load_config
from latent_diffusion.playground import Playground, build_caption, grid, save_gif, slerp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY_VQ = os.path.join(REPO, "configs", "debug", "tiny-vq.yaml")
TINY_LDM_TEXT = os.path.join(REPO, "configs", "debug", "tiny-ldm-text.yaml")


def test_build_caption_matches_the_training_style():
    assert build_caption("man", ["smiling"], ["a goatee"], ["eyeglasses"]) == \
        "This man is smiling and has a goatee. He wears eyeglasses."
    assert build_caption("woman", ["smiling", "young"], ["blond hair", "wavy hair", "bangs"]) == \
        "This woman is smiling and young and has blond hair, wavy hair, and bangs."
    assert build_caption("woman", wears_attrs=["a hat", "lipstick"]) == "This woman. She wears a hat and lipstick."


def test_slerp_keeps_the_noise_norm():
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(1, 4, 16, 16, generator=gen), torch.randn(1, 4, 16, 16, generator=gen)
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5) and torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)
    mid = slerp(a, b, 0.5)
    assert abs(mid.norm() - (a.norm() + b.norm()) / 2) < 0.05 * a.norm()      # lerp would shrink it by ~30%
    assert torch.equal(slerp(a, a, 0.3), a)


def test_playground_functions(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    main.main(["fit", "-c", TINY_VQ])                                          # 32px images -> 4 x 16 x 16
    cfg = load_config(TINY_LDM_TEXT)
    params = cfg["model"]["params"]
    params["unet"]["params"].update(in_channels=4, out_channels=4)
    params["first_stage"] = {"checkpoint": str(tmp_path / "runs" / "debug-tiny-vq" / "checkpoints" / "last.ckpt")}
    pg = Playground(model=instantiate_from_config(cfg["model"]))
    assert pg.resolution == 32 and pg.latent_shape == (4, 16, 16) and pg.channels == 4

    images = pg.generate("a red bus", n=3, seed=7, steps=2, guidance=3.0, negative="blurry", rescale=0.5)
    assert len(images) == 3 and images[0].size == (32, 32)
    first = pg.generate("a red bus", n=1, seed=7, steps=2, guidance=3.0, negative="blurry", rescale=0.5)[0]
    assert list(first.getdata()) == list(images[0].getdata())                 # image k does not depend on n

    sweep = pg.guidance_sweep("a cat", scales=(1, 4), steps=2)
    assert [caption for _, caption in sweep] == ["guidance 1", "guidance 4"]

    noisy, predicted = pg.trajectory("a cat", steps=5, frames=3)
    assert [c.split(" (")[0] for _, c in noisy] == ["step 1/5", "step 3/5", "step 5/5"]
    assert len(predicted) == 3
    final = pg.generate("a cat", n=1, seed=0, steps=5)[0]
    assert list(noisy[-1][0].getdata()) == list(final.getdata())               # the run ends at the sample

    frames = pg.interpolate("a cat", "a red bus", seed_a=0, seed_b=1, frames=4, steps=2)
    assert len(frames) == 4
    ends = pg.generate("a cat", n=1, seed=0, steps=2)[0]
    assert list(frames[0].getdata()) == list(ends.getdata())                  # frame 0 = (prompt A, seed A)
    gif = save_gif(frames, str(tmp_path / "walk.gif"))
    assert Image.open(gif).n_frames == 6                                      # 4 forwards + 2 back
    assert grid(frames, nrow=2).size == (2 * 32 + 3 * 2, 2 * 32 + 3 * 2)

    face = Image.fromarray((torch.rand(48, 40, 3) * 255).to(torch.uint8).numpy())
    inp, recon, psnr, latents = pg.reconstruct(face)
    assert inp.size == recon.size == (32, 32) and latents.shape == (1, 4, 16, 16) and psnr > 0
    maps = pg.latent_maps(latents)
    assert len(maps) == 4 and maps[0][0].size == (32, 32) and maps[0][1].startswith("channel 0: mean")
    assert list(pg.edit_latents(latents).getdata()) == list(recon.getdata())  # no edits = plain decode
    assert list(pg.edit_latents(latents, gains=[0, 1, 1, 1], offsets=[0, 0, 1, 0]).getdata()) != \
        list(recon.getdata())

    unchanged = pg.img2img(face, "a cat", strength=0.0, n=2, steps=4)
    assert len(unchanged) == 2 and list(unchanged[0].getdata()) == list(recon.getdata())
    edits = pg.img2img(face, "a cat", strength=0.5, n=2, seed=3, steps=4)
    assert len(edits) == 2 and list(edits[0].getdata()) != list(recon.getdata())
