"""Interactive playground for a trained text-to-image latent diffusion model.

`Playground` wraps a `LatentDiffusion` checkpoint (local path or hf://...)
with functions that return PIL images:

* `generate`: text -> images (guidance, negative prompt, rescale, seed).
* `guidance_sweep`: one seed at several guidance scales.
* `trajectory`: the noisy latents and the model's guess of the final image
  at steps along the sampling run.
* `interpolate`: walk between two prompts (text embeddings) and/or two
  seeds (starting noise), with everything else fixed.
* `reconstruct` / `latent_maps` / `edit_latents`: a face through the
  autoencoder, its latent channels as heatmaps, and decoding after scaling
  channels.
* `img2img`: noise a face's latents part-way and denoise with a new prompt
  (SDEdit): low strength keeps the face, high strength follows the prompt.

`build_app(playground)` puts them in a Gradio UI (needs ``pip install
gradio``); ``notebooks/faces-playground.ipynb`` is the notebook that runs it.
"""
import os
import random
import tempfile

import torch
from PIL import Image
from torchvision.transforms.functional import center_crop, pil_to_tensor, resize, to_pil_image
from torchvision.utils import make_grid

from latent_diffusion.inference import load_model, resolve_device

# Attribute phrases in the style of the MM-CelebA-HQ captions the faces LDM learned
IS_ATTRIBUTES = ["smiling", "young", "old", "bald", "chubby", "attractive"]
HAS_ATTRIBUTES = ["blond hair", "black hair", "brown hair", "gray hair", "wavy hair", "straight hair", "bangs",
                  "a receding hairline", "a goatee", "a mustache", "a beard", "no beard", "sideburns",
                  "high cheekbones", "big lips", "big nose", "pointy nose", "arched eyebrows", "bushy eyebrows",
                  "rosy cheeks", "pale skin", "a double chin", "bags under eyes", "an oval face",
                  "narrow eyes", "mouth slightly open"]
WEARS_ATTRIBUTES = ["eyeglasses", "a hat", "lipstick", "heavy makeup", "earrings", "a necklace", "a necktie"]


def _join(items):
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def build_caption(gender: str = "woman", is_attrs=(), has_attrs=(), wears_attrs=()) -> str:
    """A caption like the training ones, e.g. ``build_caption("man", ["smiling"],
    ["a goatee"], ["eyeglasses"])`` -> "This man is smiling and has a goatee. He wears eyeglasses."."""
    subject, pronoun = {"woman": ("This woman", "She"), "man": ("This man", "He")}.get(gender, ("This person", "They"))
    clauses = []
    if is_attrs:
        clauses.append("is " + _join(is_attrs))
    if has_attrs:
        clauses.append("has " + _join(has_attrs))
    caption = f"{subject} {' and '.join(clauses)}." if clauses else f"{subject}."
    if wears_attrs:
        caption += f" {pronoun} {'wear' if pronoun == 'They' else 'wears'} {_join(wears_attrs)}."
    return caption


def slerp(a, b, t: float):
    """Spherical interpolation between two noise tensors (keeps their norm, so
    every frame looks like a valid starting noise; plain lerp shrinks it)."""
    if t <= 0 or t >= 1:
        return (a if t <= 0 else b).clone()
    a64, b64 = a.detach().cpu().double(), b.detach().cpu().double()   # on the CPU: MPS has no float64
    cos = torch.dot(a64.flatten(), b64.flatten()) / (a64.norm() * b64.norm())
    omega = torch.arccos(cos.clamp(-1, 1))
    if omega.abs() < 1e-4:
        return torch.lerp(a, b, t)
    so = torch.sin(omega)
    out = (torch.sin((1 - t) * omega) / so) * a64 + (torch.sin(t * omega) / so) * b64
    return out.to(device=a.device, dtype=a.dtype)


def save_gif(frames, path=None, duration_ms: int = 120, bounce: bool = True) -> str:
    """Write PIL frames as a looping GIF (forwards then back with ``bounce``)."""
    frames = list(frames)
    if bounce and len(frames) > 2:
        frames = frames + frames[-2:0:-1]
    path = path or tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return path


def _heatmap(z, limit: float = 3.0):
    """[h, w] values -> RGB in [0, 1]: blue negative, white zero, red positive."""
    v = (z / limit).clamp(-1, 1)
    return torch.stack([1 - (-v).clamp(min=0), 1 - v.abs(), 1 - v.clamp(min=0)])


class Playground:
    """A text-to-image LDM checkpoint, ready to play with.

    Args:
        checkpoint: local path or ``hf://owner/repo[@revision]/path``. The
            autoencoder that decodes the samples comes from the checkpoint's
            stored config.
        device: ``auto`` (cuda > mps > cpu), or e.g. ``cuda``.
        use_ema: use the EMA weights (as for sampling and evaluation).
        model: an already built `LatentDiffusion` instead of ``checkpoint``.
    """

    def __init__(self, checkpoint: str = None, device: str = "auto", use_ema: bool = True, model=None):
        if model is None:
            model, _, self.weights = load_model(checkpoint, device=resolve_device(device), use_ema=use_ema)
        else:
            self.weights = "given"
        self.model = model.eval()
        self.checkpoint = checkpoint
        self.device = self.model.device
        self.latent_shape = tuple(self.model.latent_shape)
        with torch.no_grad():
            self.resolution = int(self.model.decode(torch.zeros(1, *self.latent_shape, device=self.device)).shape[-1])

    @property
    def channels(self) -> int:
        return self.latent_shape[0]

    # ---- helpers ---------------------------------------------------------------
    def _prompts(self, prompt):
        return prompt if self.model.conditional else None

    def _negative(self, negative):
        return (negative or None) if self.model.conditional else None

    def _noise(self, n: int, seed: int):
        gen = torch.Generator().manual_seed(int(seed))
        return torch.randn((n, *self.latent_shape), generator=gen).to(self.device)

    def _sampler(self, steps: int):
        sampler = self.model.make_sampler()
        sampler.set_timesteps(int(steps), device=self.device)
        return sampler

    @torch.no_grad()
    def to_pil(self, latents):
        """Unscaled latents -> PIL images."""
        images = self.model.to_unit(self.model.decode(latents)).cpu()
        return [to_pil_image(img) for img in images]

    @torch.no_grad()
    def _model_space_to_pil(self, x):
        return self.to_pil(self.model.from_model_space(x))

    # ---- text to image -----------------------------------------------------------
    @torch.no_grad()
    def generate_latents(self, prompt: str = "", n: int = 4, seed: int = 0, steps: int = 50, guidance: float = 5.0,
                         negative: str = "", rescale: float = 0.0, eta: float = 0.0):
        gen = torch.Generator().manual_seed(int(seed))
        return self.model.sample(int(n), generator=gen, steps=int(steps), eta=float(eta),
                                 prompts=self._prompts(prompt), guidance_scale=float(guidance),
                                 negative_prompt=self._negative(negative), guidance_rescale=float(rescale))

    def generate(self, prompt: str = "", n: int = 4, seed: int = 0, steps: int = 50, guidance: float = 5.0,
                 negative: str = "", rescale: float = 0.0, eta: float = 0.0):
        """``n`` images for one prompt. The same seed gives the same images
        (image ``k`` does not depend on ``n``)."""
        return self.to_pil(self.generate_latents(prompt, n, seed, steps, guidance, negative, rescale, eta))

    def guidance_sweep(self, prompt: str, scales=(1, 2, 3, 5, 7.5, 10), seed: int = 0, steps: int = 50,
                       negative: str = "", rescale: float = 0.0):
        """One seed at several guidance scales: ``[(image, "guidance 3"), ...]``."""
        return [(self.generate(prompt, 1, seed, steps, float(s), negative, rescale)[0], f"guidance {s:g}")
                for s in scales]

    @torch.no_grad()
    def trajectory(self, prompt: str = "", seed: int = 0, steps: int = 50, guidance: float = 5.0, frames: int = 8,
                   negative: str = "", rescale: float = 0.0):
        """How one sample forms: ``(noisy, predicted)``, each a list of
        ``(image, caption)`` at ``frames`` steps. ``noisy`` decodes the
        current latents; ``predicted`` the model's estimate of the final
        latents at that step (coarse layout first, details last)."""
        steps, frames = int(steps), max(2, int(frames))
        keep = sorted({round(i * (steps - 1) / (frames - 1)) for i in range(frames)})
        sampler = self._sampler(steps)
        cond, uncond, scale = self.model.guidance_inputs(1, self._prompts(prompt), float(guidance),
                                                         self._negative(negative))
        x = self._noise(1, seed) * sampler.init_noise_sigma
        noisy, predicted = [], []

        def record(i, t, x_t, x0):
            if i in keep:
                noisy.append((x_t, f"step {i + 1}/{steps} (t={int(t)})"))
                if x0 is not None:
                    predicted.append((x0, f"step {i + 1}/{steps}: predicted"))

        self.model.denoise_loop(x, sampler, sampler.timesteps, cond, uncond, scale, guidance_rescale=float(rescale),
                                callback=record)

        def decode(items):
            if not items:
                return []
            images = self._model_space_to_pil(torch.cat([x for x, _ in items]))
            return list(zip(images, [caption for _, caption in items]))

        return decode(noisy), decode(predicted)

    @torch.no_grad()
    def interpolate(self, prompt_a: str, prompt_b: str = None, seed_a: int = 0, seed_b: int = None, frames: int = 8,
                    steps: int = 50, guidance: float = 5.0, negative: str = "", rescale: float = 0.0):
        """Frames walking from (prompt_a, seed_a) to (prompt_b, seed_b): text
        embeddings are blended linearly, starting noise spherically. Keep one
        of the two fixed to see the effect of the other alone."""
        frames = max(2, int(frames))
        prompt_b = prompt_a if prompt_b in (None, "") else prompt_b
        seed_b = seed_a if seed_b is None else seed_b
        ts = [i / (frames - 1) for i in range(frames)]
        sampler = self._sampler(steps)
        noise_a, noise_b = self._noise(1, seed_a), self._noise(1, seed_b)
        x = torch.cat([slerp(noise_a, noise_b, t) for t in ts]) * sampler.init_noise_sigma
        cond = uncond = None
        scale = float(guidance)
        if self.model.conditional:
            cond_a, uncond, scale = self.model.guidance_inputs(1, prompt_a, scale, self._negative(negative))
            cond_b = self.model.encode_text([prompt_b])
            cond = torch.cat([torch.lerp(cond_a, cond_b, t) for t in ts])
            uncond = uncond.repeat(frames, 1, 1) if uncond is not None else None
        x = self.model.denoise_loop(x, sampler, sampler.timesteps, cond, uncond, scale,
                                    guidance_rescale=float(rescale))
        return self._model_space_to_pil(x)

    # ---- the autoencoder and its latents ------------------------------------------------
    def preprocess(self, image: Image.Image):
        """PIL image -> [1, 3, R, R] tensor in the autoencoder's value range
        (short side resized to the model's resolution, centre crop)."""
        x = pil_to_tensor(image.convert("RGB")).float() / 255
        x = center_crop(resize(x, self.resolution, antialias=True), self.resolution)
        low, high = self.model._first_stage_value_range
        return (x * (high - low) + low).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def encode(self, image: Image.Image):
        """PIL image -> unscaled latents [1, C, h, w] (the posterior mean for a KL-VAE)."""
        return self.model.first_stage.encode_latents(self.preprocess(image))

    @torch.no_grad()
    def reconstruct(self, image: Image.Image):
        """``(input, reconstruction, psnr_db, latents)`` at the model's resolution."""
        x = self.preprocess(image)
        latents = self.model.first_stage.encode_latents(x)
        recon = self.model.to_unit(self.model.decode(latents))
        target = self.model.to_unit(x)
        mse = torch.mean((recon - target) ** 2).item()
        psnr = 10 * torch.log10(torch.tensor(1.0 / max(mse, 1e-10))).item()
        return to_pil_image(target[0].cpu()), to_pil_image(recon[0].cpu()), psnr, latents

    @torch.no_grad()
    def latent_maps(self, latents, limit: float = 3.0):
        """Each latent channel as a heatmap, in the U-Net's normalized space
        (centred, unit variance on average: blue < 0 < red, clipped at
        +/-``limit``): ``[(image, "channel 0: mean 0.12, std 0.98"), ...]``."""
        z = self.model.to_model_space(latents)[0].float().cpu()
        size = self.resolution
        out = []
        for c, channel in enumerate(z):
            rgb = torch.nn.functional.interpolate(_heatmap(channel, limit)[None], size=(size, size),
                                                  mode="nearest")[0]
            out.append((to_pil_image(rgb), f"channel {c}: mean {channel.mean():.2f}, std {channel.std():.2f}"))
        return out

    @torch.no_grad()
    def edit_latents(self, latents, gains=None, offsets=None):
        """Decode after scaling (``gains``) and shifting (``offsets``) each
        channel in the normalized space: gain 0 removes a channel, 2 doubles
        it, an offset moves its mean."""
        z = self.model.to_model_space(latents).clone()
        if gains is not None:
            z = z * torch.tensor([float(g) for g in gains], device=z.device).view(1, -1, 1, 1)
        if offsets is not None:
            z = z + torch.tensor([float(o) for o in offsets], device=z.device).view(1, -1, 1, 1)
        return self._model_space_to_pil(z)[0]

    @torch.no_grad()
    def img2img(self, image: Image.Image, prompt: str = "", strength: float = 0.5, n: int = 4, seed: int = 0,
                steps: int = 50, guidance: float = 5.0, negative: str = "", rescale: float = 0.0):
        """SDEdit: noise the image's latents to ``strength`` of the schedule
        (0 = unchanged, 1 = pure noise) and denoise towards ``prompt``."""
        steps, n = int(steps), int(n)
        z0 = self.model.to_model_space(self.encode(image)).repeat(n, 1, 1, 1)
        k = round(steps * min(max(float(strength), 0.0), 1.0))
        if k == 0:
            return self._model_space_to_pil(z0)
        sampler = self._sampler(steps)
        timesteps = sampler.timesteps[steps - k:]
        x = sampler.add_noise(z0, self._noise(n, seed), timesteps[:1].repeat(n))
        cond, uncond, scale = self.model.guidance_inputs(n, self._prompts(prompt), float(guidance),
                                                         self._negative(negative))
        x = self.model.denoise_loop(x, sampler, timesteps, cond, uncond, scale, guidance_rescale=float(rescale))
        return self._model_space_to_pil(x)


def grid(images, nrow: int = 4) -> Image.Image:
    """PIL images (or ``(image, caption)`` pairs) -> one grid image."""
    tensors = [pil_to_tensor(img[0] if isinstance(img, tuple) else img).float() / 255 for img in images]
    return to_pil_image(make_grid(torch.stack(tensors), nrow=nrow, padding=2, pad_value=1.0))


def build_app(pg: Playground, example_images=None):
    """A Gradio UI over ``pg``. ``example_images``: optional image paths
    offered as examples in the tabs that take a face."""
    import gradio as gr

    example_images = [p for p in (example_images or []) if os.path.exists(p)]

    def seed_row(value=0):
        with gr.Row():
            seed = gr.Number(value=value, precision=0, label="seed")
            dice = gr.Button("random seed", size="sm")
        dice.click(lambda: random.randint(0, 2 ** 31 - 1), outputs=seed)
        return seed

    def sampling_controls(guidance=5.0):
        with gr.Accordion("sampling", open=False):
            steps = gr.Slider(5, 200, value=50, step=1, label="DDIM steps")
            guidance = gr.Slider(1, 15, value=guidance, step=0.5, label="guidance scale")
            negative = gr.Textbox(label="negative prompt", placeholder="e.g. blurry, distorted face")
            rescale = gr.Slider(0, 1, value=0.0, step=0.05, label="guidance rescale")
        return steps, guidance, negative, rescale

    with gr.Blocks(title="Faces LDM playground") as app:
        gr.Markdown(f"## Faces LDM playground\n`{pg.checkpoint}` ({pg.weights} weights) · "
                    f"{pg.resolution}px images · latents {'x'.join(map(str, pg.latent_shape))} · {pg.device}")

        with gr.Tab("Text to image"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Accordion("caption builder", open=True):
                        gender = gr.Radio(["woman", "man"], value="woman", label="subject")
                        is_attrs = gr.CheckboxGroup(IS_ATTRIBUTES, label="is")
                        has_attrs = gr.CheckboxGroup(HAS_ATTRIBUTES, label="has")
                        wears_attrs = gr.CheckboxGroup(WEARS_ATTRIBUTES, label="wears")
                        build = gr.Button("build caption", size="sm")
                    prompt = gr.Textbox(label="prompt", lines=3,
                                        value="This woman is smiling and has blond hair and wavy hair. She is young.")
                    n = gr.Slider(1, 16, value=4, step=1, label="images")
                    seed = seed_row()
                    steps, guidance, negative, rescale = sampling_controls()
                    go = gr.Button("generate", variant="primary")
                gallery = gr.Gallery(label="samples", columns=4, scale=2)
            build.click(build_caption, [gender, is_attrs, has_attrs, wears_attrs], prompt)
            go.click(pg.generate, [prompt, n, seed, steps, guidance, negative, rescale], gallery)

        with gr.Tab("Guidance sweep"):
            with gr.Row():
                with gr.Column(scale=1):
                    sw_prompt = gr.Textbox(label="prompt", lines=3, value="This man is bald and smiling.")
                    sw_scales = gr.Textbox(label="guidance scales", value="1, 2, 3, 5, 7.5, 10")
                    sw_seed = seed_row()
                    sw_steps, _, sw_negative, sw_rescale = sampling_controls()
                    sw_go = gr.Button("sweep", variant="primary")
                sw_gallery = gr.Gallery(label="same seed, rising guidance", columns=6, scale=2)

            def sweep(prompt, scales, seed, steps, negative, rescale):
                values = [float(s) for s in scales.replace(",", " ").split()]
                return pg.guidance_sweep(prompt, values, seed, steps, negative, rescale)

            sw_go.click(sweep, [sw_prompt, sw_scales, sw_seed, sw_steps, sw_negative, sw_rescale], sw_gallery)

        with gr.Tab("Denoising steps"):
            with gr.Row():
                with gr.Column(scale=1):
                    tr_prompt = gr.Textbox(label="prompt", lines=3,
                                           value="This man has black hair and a goatee. He wears eyeglasses.")
                    tr_frames = gr.Slider(2, 16, value=8, step=1, label="frames")
                    tr_seed = seed_row()
                    tr_steps, tr_guidance, tr_negative, tr_rescale = sampling_controls()
                    tr_go = gr.Button("run", variant="primary")
                with gr.Column(scale=2):
                    tr_noisy = gr.Gallery(label="current latents, decoded", columns=8)
                    tr_pred = gr.Gallery(label="predicted final image at each step", columns=8)
            tr_go.click(pg.trajectory, [tr_prompt, tr_seed, tr_steps, tr_guidance, tr_frames, tr_negative, tr_rescale],
                        [tr_noisy, tr_pred])

        with gr.Tab("Interpolate"):
            gr.Markdown("Blend two prompts (same seed) or two seeds (same prompt), or both at once.")
            with gr.Row():
                with gr.Column(scale=1):
                    in_a = gr.Textbox(label="prompt A", lines=2, value="This woman has black hair and straight hair.")
                    in_b = gr.Textbox(label="prompt B (empty: same as A)", lines=2,
                                      value="This woman has blond hair and wavy hair. She is smiling.")
                    with gr.Row():
                        in_seed_a = gr.Number(value=0, precision=0, label="seed A")
                        in_seed_b = gr.Number(value=0, precision=0, label="seed B")
                    in_frames = gr.Slider(2, 16, value=8, step=1, label="frames")
                    in_steps, in_guidance, in_negative, in_rescale = sampling_controls()
                    in_go = gr.Button("interpolate", variant="primary")
                with gr.Column(scale=2):
                    in_gallery = gr.Gallery(label="frames", columns=8)
                    in_gif = gr.Image(label="animation", type="filepath")

            def interpolate(a, b, sa, sb, frames, steps, guidance, negative, rescale):
                images = pg.interpolate(a, b, sa, sb, frames, steps, guidance, negative, rescale)
                return images, save_gif(images)

            in_go.click(interpolate, [in_a, in_b, in_seed_a, in_seed_b, in_frames, in_steps, in_guidance,
                                      in_negative, in_rescale], [in_gallery, in_gif])

        with gr.Tab("Latents"):
            gr.Markdown("Encode a face (or generate one), see its latent channels, and decode after "
                        "scaling or shifting channels.")
            latents = gr.State(None)
            with gr.Row():
                with gr.Column(scale=1):
                    la_image = gr.Image(label="face", type="pil")
                    if example_images:
                        gr.Examples(example_images, la_image)
                    la_encode = gr.Button("encode", variant="primary")
                    la_prompt = gr.Textbox(label="...or generate from a prompt", lines=2,
                                           value="This young man has brown hair and a mustache.")
                    la_seed = seed_row()
                    la_generate = gr.Button("generate face")
                with gr.Column(scale=2):
                    with gr.Row():
                        la_input = gr.Image(label="input", type="pil")
                        la_recon = gr.Image(label="decoded", type="pil")
                        la_edited = gr.Image(label="decoded after edits", type="pil")
                    la_info = gr.Markdown()
                    la_maps = gr.Gallery(label="latent channels (normalized; blue < 0 < red)", columns=pg.channels)
            with gr.Row():
                gains = [gr.Slider(-2, 3, value=1.0, step=0.1, label=f"gain {c}") for c in range(pg.channels)]
            with gr.Row():
                offsets = [gr.Slider(-3, 3, value=0.0, step=0.1, label=f"offset {c}") for c in range(pg.channels)]
            with gr.Row():
                la_apply = gr.Button("decode with edits", variant="primary")
                la_reset = gr.Button("reset sliders")

            def encode(image):
                if image is None:
                    raise gr.Error("upload a face first")
                inp, recon, psnr, z = pg.reconstruct(image)
                return z, inp, recon, f"reconstruction PSNR **{psnr:.2f} dB**", pg.latent_maps(z)

            def generate_face(prompt, seed):
                z = pg.generate_latents(prompt, 1, seed)
                return z, None, pg.to_pil(z)[0], "generated latents", pg.latent_maps(z)

            def apply(z, *values):
                if z is None:
                    raise gr.Error("encode or generate a face first")
                return pg.edit_latents(z, values[:pg.channels], values[pg.channels:])

            la_encode.click(encode, la_image, [latents, la_input, la_recon, la_info, la_maps])
            la_generate.click(generate_face, [la_prompt, la_seed], [latents, la_input, la_recon, la_info, la_maps])
            la_apply.click(apply, [latents, *gains, *offsets], la_edited)
            la_reset.click(lambda: [1.0] * pg.channels + [0.0] * pg.channels, outputs=[*gains, *offsets])

        with gr.Tab("Edit a face"):
            gr.Markdown("Image-to-image (SDEdit): the face's latents are noised to *strength* and denoised "
                        "towards the prompt. ~0.3 keeps the person, ~0.7 mostly follows the prompt.")
            with gr.Row():
                with gr.Column(scale=1):
                    ed_image = gr.Image(label="face", type="pil")
                    if example_images:
                        gr.Examples(example_images, ed_image)
                    ed_prompt = gr.Textbox(label="prompt", lines=2, value="This woman is smiling. She wears eyeglasses.")
                    ed_strength = gr.Slider(0, 1, value=0.5, step=0.05, label="strength")
                    ed_n = gr.Slider(1, 8, value=4, step=1, label="images")
                    ed_seed = seed_row()
                    ed_steps, ed_guidance, ed_negative, ed_rescale = sampling_controls()
                    ed_go = gr.Button("edit", variant="primary")
                ed_gallery = gr.Gallery(label="edits", columns=4, scale=2)

            def edit(image, *args):
                if image is None:
                    raise gr.Error("upload a face first")
                return pg.img2img(image, *args)

            ed_go.click(edit, [ed_image, ed_prompt, ed_strength, ed_n, ed_seed, ed_steps, ed_guidance,
                               ed_negative, ed_rescale], ed_gallery)
    return app
