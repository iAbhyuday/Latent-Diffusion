"""Stage 2: a diffusion model trained on a frozen autoencoder's latents."""
import json
import os

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_info, rank_zero_warn

from latent_diffusion.config import call_with_supported_kwargs, instantiate_from_config


class LatentDiffusion(pl.LightningModule):
    """Denoising diffusion on latents of a frozen stage-1 autoencoder.

    Training works on precomputed latents (``encode`` inference task), so the
    autoencoder is only needed to turn samples into images. With
    ``conditioning`` set, batches are ``(latent, caption)`` and the U-Net
    cross-attends to frozen text embeddings (classifier-free guidance).

    Args:
        unet: config for the denoiser, called as ``unet(x, t).sample``
            (e.g. ``diffusers.UNet2DModel``), or with
            ``encoder_hidden_states=`` when conditioned
            (``diffusers.UNet2DConditionModel``). Its ``config.in_channels``
            and ``config.sample_size`` give the latent shape for sampling.
        noise_scheduler: config for the training noise schedule
            (e.g. ``diffusers.DDPMScheduler``). Its ``prediction_type``
            ("epsilon" or "v_prediction") sets the training target.
        optimizer: optimizer config; the model passes the U-Net parameters.
        scheduler: optional LR schedule config (receives ``total_steps``).
        sampler: optional config for the sampling scheduler; default
            ``DDIMScheduler`` built from the noise scheduler's config. Either
            way ``clip_sample`` is turned off unless the sampler config sets it
            (see `make_sampler`).
        first_stage: ``{checkpoint, use_ema}`` of the stage-1 autoencoder used
            to decode samples. Loaded lazily and kept out of this model's
            checkpoints. Pin it (``hf://owner/repo@<revision>/...`` or a fixed
            file) so it always matches the latents.
        latent_meta: path to the latent shards' ``meta.json``. At fit time it
            sets ``shift_factor`` and ``scale_factor`` and the model refuses to
            train if its ``checkpoint_sha256`` differs from ``first_stage``'s.
        scale_factor: explicit scale factor; overrides ``latent_meta``.
            Stored in checkpoints, so inference needs neither.
        shift_factor: explicit per-channel latent mean (a number or one value
            per channel); overrides ``latent_meta``. The U-Net works on
            ``(latents - shift_factor) * scale_factor``: diffusion assumes
            roughly zero-mean data, and a weak-KL autoencoder's latents are
            often off-centre. Stored in checkpoints.
        center_latents: read the per-channel shift (and the matching scale)
            from ``latent_meta``. False: scale only, no shift (the original
            LDM convention).
        snr_gamma: Min-SNR loss weighting (Hang et al., 2023); null disables.
        num_inference_steps: default number of sampling steps.
        val_timesteps: fixed timesteps at which validation loss is measured;
            each gets its own ``val_loss_t<step>`` curve.
        val_seed: seed for validation noise, so ``val_loss`` is deterministic.
        conditioning: optional text-encoder config (e.g.
            ``latent_diffusion.modules.FrozenCLIPTextEncoder``). Built lazily,
            frozen, and kept out of checkpoints like ``first_stage``. Its
            ``embed_dim`` must equal the U-Net's ``cross_attention_dim``.
        cond_drop_prob: fraction of training captions replaced by the empty
            prompt, so one model learns conditional and unconditional
            denoising (needed for classifier-free guidance; 0.1 is standard).
        guidance_scale: default classifier-free guidance scale for sampling
            (1 = plain conditional sampling, higher = closer to the prompt).
    """

    def __init__(
        self,
        unet: dict,
        noise_scheduler: dict,
        optimizer: dict,
        scheduler: dict = None,
        sampler: dict = None,
        first_stage: dict = None,
        latent_meta: str = None,
        scale_factor: float = None,
        shift_factor=None,
        center_latents: bool = True,
        snr_gamma: float = None,
        num_inference_steps: int = 50,
        val_timesteps: tuple = (100, 500, 900),
        val_seed: int = 0,
        conditioning: dict = None,
        cond_drop_prob: float = 0.0,
        guidance_scale: float = 7.5,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.unet = instantiate_from_config(unet)
        self.noise_scheduler = instantiate_from_config(noise_scheduler)
        self.sampler_config = sampler
        self.optimizer_config = optimizer
        self.scheduler_config = scheduler
        self.first_stage_config = first_stage
        self.latent_meta = latent_meta
        self.snr_gamma = snr_gamma
        self.num_inference_steps = num_inference_steps
        self.val_timesteps = [int(t) for t in val_timesteps]
        self.val_seed = val_seed
        self.prediction_type = self.noise_scheduler.config.prediction_type
        if self.prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError(f"unsupported prediction_type {self.prediction_type!r}")
        # Saved in checkpoints; NaN until fixed by `scale_factor` or `latent_meta`
        self.register_buffer("scale_factor", torch.tensor(float("nan") if scale_factor is None
                                                          else float(scale_factor)))
        # Per-channel latent mean, subtracted before scaling (zeros = no shift)
        channels = self.unet.config.in_channels
        self.register_buffer("shift_factor", self._channel_vector(0.0 if shift_factor is None else shift_factor,
                                                                  channels))
        self.center_latents = bool(center_latents)
        # Checkpoints from before shift_factor existed load with no shift
        self.register_load_state_dict_pre_hook(LatentDiffusion._add_missing_shift)
        # The frozen autoencoder is not a registered submodule: it is not
        # trained, not averaged by EMA, and not saved in this model's checkpoints.
        object.__setattr__(self, "_first_stage", None)
        object.__setattr__(self, "_first_stage_value_range", (-1.0, 1.0))
        # Same for the frozen text encoder
        self.conditioning_config = conditioning
        self.cond_drop_prob = float(cond_drop_prob)
        self.guidance_scale = float(guidance_scale)
        object.__setattr__(self, "_text_encoder", None)

    # ---- text conditioning -------------------------------------------------------
    @property
    def conditional(self) -> bool:
        return self.conditioning_config is not None

    @property
    def text_encoder(self):
        """The frozen text encoder (built on first use), or None if unconditional."""
        if self._text_encoder is None and self.conditional:
            encoder = instantiate_from_config(self.conditioning_config).eval()
            for p in encoder.parameters():
                p.requires_grad = False
            cross_dim = getattr(self.unet.config, "cross_attention_dim", None)
            if cross_dim is not None and cross_dim != encoder.embed_dim:
                raise ValueError(f"text encoder embed_dim {encoder.embed_dim} != "
                                 f"unet cross_attention_dim {cross_dim}")
            object.__setattr__(self, "_text_encoder", encoder)
        if self._text_encoder is not None:
            self._text_encoder.to(self.device)
        return self._text_encoder

    @torch.no_grad()
    def encode_text(self, prompts):
        return self.text_encoder(list(prompts)).to(self.device)

    def _drop_captions(self, captions):
        """Replace a ``cond_drop_prob`` fraction of captions with the null prompt."""
        if not self.cond_drop_prob:
            return list(captions)
        drop = torch.rand(len(captions)) < self.cond_drop_prob
        return ["" if d else c for c, d in zip(captions, drop.tolist())]

    # ---- latent shape / scale ------------------------------------------------
    @property
    def latent_shape(self):
        cfg = self.unet.config
        size = cfg.sample_size
        h, w = (size, size) if isinstance(size, int) else tuple(size)
        return cfg.in_channels, h, w

    @staticmethod
    def _channel_vector(value, channels: int) -> torch.Tensor:
        vec = torch.as_tensor(value, dtype=torch.float32).flatten()
        if vec.numel() == 1:
            vec = vec.repeat(channels)
        if vec.numel() != channels:
            raise ValueError(f"shift_factor has {vec.numel()} values for {channels} latent channels")
        return vec.clone()

    @staticmethod
    def _add_missing_shift(module, state_dict, prefix, *args):
        state_dict.setdefault(prefix + "shift_factor", torch.zeros_like(module.shift_factor))

    def _scale(self) -> torch.Tensor:
        if torch.isnan(self.scale_factor):
            raise RuntimeError("scale_factor is unknown: set model.params.scale_factor or latent_meta")
        return self.scale_factor

    def to_model_space(self, latents):
        """Autoencoder latents -> the centred, scaled space the U-Net works in."""
        shift = self.shift_factor.to(latents).view(1, -1, 1, 1)
        return (latents - shift) * self._scale().to(latents)

    def from_model_space(self, x):
        """Inverse of `to_model_space`: U-Net space -> autoencoder latents."""
        shift = self.shift_factor.to(x).view(1, -1, 1, 1)
        return x / self._scale().to(x) + shift

    def _read_latent_meta(self):
        if not self.latent_meta:
            return
        if not os.path.exists(self.latent_meta):
            raise FileNotFoundError(f"latent_meta {self.latent_meta!r} not found (run the encode task first)")
        with open(self.latent_meta, encoding="utf-8") as f:
            meta = json.load(f)
        centred = self.center_latents and self.hparams.shift_factor is None
        if centred and meta.get("suggested_shift_factor") is None:
            rank_zero_warn(f"{self.latent_meta} has no per-channel statistics (old encode run): "
                           "training on uncentred latents; re-encode to centre them")
            centred = False
        if centred:
            self.shift_factor.copy_(self._channel_vector(meta["suggested_shift_factor"], self.shift_factor.numel()))
        if self.hparams.scale_factor is None:
            # A shifted model needs the spread around the channel means
            shifted = centred or self.hparams.shift_factor is not None
            key = ("suggested_centered_scale_factor"
                   if shifted and meta.get("suggested_centered_scale_factor") else "suggested_scale_factor")
            scale = meta.get(key)
            if not scale:
                raise ValueError(f"{self.latent_meta} has no {key}")
            self.scale_factor.fill_(float(scale))
        shift = ", ".join(f"{v:.3f}" for v in self.shift_factor.tolist())
        rank_zero_info(f"latent scale_factor = {float(self.scale_factor):.5f}, shift_factor = [{shift}]")

        if self.first_stage_config:
            expected = meta.get("checkpoint_sha256")
            if expected is None:
                rank_zero_warn(f"{self.latent_meta} has no checkpoint_sha256 (old encode run): "
                               "cannot verify the latents match first_stage")
                return
            from latent_diffusion.inference import checkpoint_sha256

            actual = checkpoint_sha256(self.first_stage_config["checkpoint"])
            if actual != expected:
                raise ValueError(
                    "the latents were encoded with a different autoencoder than first_stage:\n"
                    f"  {self.latent_meta}: {meta.get('checkpoint')} (sha256 {expected[:12]}...)\n"
                    f"  first_stage: {self.first_stage_config['checkpoint']} (sha256 {actual[:12]}...)\n"
                    "re-encode with this checkpoint, or point first_stage at the one used for encoding"
                )

    def setup(self, stage):
        if stage == "fit":
            self._read_latent_meta()

    # ---- first stage -----------------------------------------------------------
    @property
    def first_stage(self):
        """The frozen autoencoder (loaded on first use), or None if not configured."""
        if self._first_stage is None and self.first_stage_config:
            from latent_diffusion.inference import load_model

            model, run_cfg, weights = load_model(self.first_stage_config["checkpoint"],
                                                 use_ema=self.first_stage_config.get("use_ema", True))
            for p in model.parameters():
                p.requires_grad = False
            object.__setattr__(self, "_first_stage", model.eval())
            object.__setattr__(self, "_first_stage_value_range",
                               tuple(run_cfg.get("value_range") or (-1.0, 1.0)))
            rank_zero_info(f"loaded first stage ({weights} weights) from {self.first_stage_config['checkpoint']}")
        if self._first_stage is not None and self._first_stage.device != self.device:
            self._first_stage.to(self.device)
        return self._first_stage

    @torch.no_grad()
    def decode(self, latents):
        """Unscaled latents -> images in the first stage's value range."""
        if self.first_stage is None:
            raise RuntimeError("decoding needs model.params.first_stage")
        return self.first_stage.decode_latents(latents)

    def to_unit(self, images):
        low, high = self._first_stage_value_range
        return ((images.float() - low) / (high - low)).clamp(0, 1)

    # ---- diffusion -------------------------------------------------------------
    def _target(self, z0, noise, t):
        if self.prediction_type == "epsilon":
            return noise
        return self.noise_scheduler.get_velocity(z0, noise, t)

    def _snr_weights(self, t):
        if not self.snr_gamma:
            return None
        alphas = self.noise_scheduler.alphas_cumprod.to(t.device)[t]
        snr = alphas / (1 - alphas)
        clipped = torch.clamp(snr, max=self.snr_gamma)
        return clipped / snr if self.prediction_type == "epsilon" else clipped / (snr + 1)

    def denoise(self, x, t, cond=None):
        if cond is None:
            return self.unet(x, t).sample
        return self.unet(x, t, encoder_hidden_states=cond).sample

    def diffusion_loss(self, latents, noise, t, cond=None):
        """Per-sample loss at timesteps ``t``."""
        z0 = self.to_model_space(latents)
        noisy = self.noise_scheduler.add_noise(z0, noise, t)
        pred = self.denoise(noisy, t, cond)
        loss = F.mse_loss(pred.float(), self._target(z0, noise, t).float(), reduction="none")
        loss = loss.mean(dim=list(range(1, loss.ndim)))
        weights = self._snr_weights(t)
        return loss * weights if weights is not None else loss

    def training_step(self, batch, batch_idx):
        latents = batch[0]
        cond = self.encode_text(self._drop_captions(batch[1])) if self.conditional else None
        noise = torch.randn_like(latents)
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (latents.shape[0],),
                          device=latents.device)
        loss = self.diffusion_loss(latents, noise, t, cond).mean()
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Deterministic: fixed noise per batch and fixed timesteps."""
        latents = batch[0]
        cond = self.encode_text(batch[1]) if self.conditional else None   # no caption dropout
        gen = torch.Generator().manual_seed(self.val_seed + batch_idx)
        noise = torch.randn(latents.shape, generator=gen).to(latents)
        losses = []
        for step in self.val_timesteps:
            t = torch.full((latents.shape[0],), step, device=latents.device, dtype=torch.long)
            loss = self.diffusion_loss(latents, noise, t, cond).mean()
            self.log(f"val_loss_t{step}", loss, on_epoch=True, sync_dist=True)
            losses.append(loss)
        val_loss = torch.stack(losses).mean()
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, sync_dist=True)
        return val_loss

    # ---- sampling --------------------------------------------------------------
    def make_sampler(self):
        """The sampling scheduler, with ``clip_sample`` off.

        diffusers schedulers default to ``clip_sample=True``: every step
        clamps the predicted clean sample to [-1, 1]. That suits pixels, not
        latents: scaled latents have std ~1 with tails well past 1, so each
        step would cut off about a third of the values and push the sample
        off the decoder's distribution (patchy, broken images while the
        training loss looks fine). Stable Diffusion turns it off too. Done
        here rather than in configs so checkpoints that embed the old config
        sample correctly. A ``sampler`` config that sets ``clip_sample``
        explicitly is left as written.
        """
        if self.sampler_config:
            sampler = instantiate_from_config(self.sampler_config)
            if "clip_sample" in (self.sampler_config.get("params") or {}):
                return sampler
        else:
            from diffusers import DDIMScheduler

            sampler = DDIMScheduler.from_config(self.noise_scheduler.config)
        if getattr(sampler.config, "clip_sample", False):
            sampler = type(sampler).from_config(sampler.config, clip_sample=False)
        return sampler

    @torch.no_grad()
    def sample(self, num: int, generator: torch.Generator = None, steps: int = None, eta: float = 0.0,
               prompts=None, guidance_scale: float = None, negative_prompt=None,
               guidance_rescale: float = 0.0):
        """Generate ``num`` latents (unscaled, ready for ``decode``).

        For a conditioned model, ``prompts`` is one string per sample (a
        single string is repeated; none means unconditional samples), and
        ``guidance_scale`` (default: the model's) mixes the conditional and
        unconditional predictions: ``uncond + scale * (cond - uncond)``.

        ``negative_prompt`` (a string, or one per sample) replaces the empty
        prompt as ``uncond``, so guidance also pushes away from it (e.g.
        "blurry, distorted face"). It has no effect at ``guidance_scale`` 1.

        ``guidance_rescale`` (0 = off; ~0.7 typical) scales the guided
        prediction back towards the conditional one's standard deviation,
        then blends: ``rescale * rescaled + (1 - rescale) * guided``. It curbs
        the over-saturated colours of high guidance scales (Lin et al. 2023,
        "Common Diffusion Noise Schedules and Sample Steps are Flawed").
        """
        cond, uncond, scale = self.guidance_inputs(num, prompts, guidance_scale, negative_prompt)
        sampler = self.make_sampler()
        sampler.set_timesteps(steps or self.num_inference_steps, device=self.device)
        x = torch.randn((num, *self.latent_shape), generator=generator).to(self.device)
        x = x * sampler.init_noise_sigma
        x = self.denoise_loop(x, sampler, sampler.timesteps, cond, uncond, scale,
                              guidance_rescale=guidance_rescale, eta=eta, generator=generator)
        return self.from_model_space(x)

    @torch.no_grad()
    def guidance_inputs(self, num: int, prompts=None, guidance_scale: float = None, negative_prompt=None):
        """Text embeddings for `sample` / `denoise_loop`: ``(cond, uncond, scale)``.

        ``uncond`` is None when no unconditional pass is needed (scale 1, or an
        unconditional model, where ``cond`` is None too).
        """
        cond = uncond = None
        scale = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        if self.conditional:
            if prompts is None:
                prompts = [""] * num
            elif isinstance(prompts, str):
                prompts = [prompts] * num
            if len(prompts) != num:
                raise ValueError(f"got {len(prompts)} prompts for {num} samples")
            cond = self.encode_text(prompts)
            if scale != 1.0:
                negative = "" if negative_prompt is None else negative_prompt
                if isinstance(negative, str):
                    negative = [negative] * num
                if len(negative) != num:
                    raise ValueError(f"got {len(negative)} negative prompts for {num} samples")
                uncond = self.encode_text(negative)
        elif prompts is not None or negative_prompt is not None:
            raise ValueError("this model is unconditional: prompts are not supported")
        return cond, uncond, scale

    @torch.no_grad()
    def denoise_loop(self, x, sampler, timesteps, cond=None, uncond=None, scale: float = 1.0,
                     guidance_rescale: float = 0.0, eta: float = 0.0, generator=None, callback=None):
        """Run ``sampler`` over ``timesteps`` from ``x`` (U-Net space), with
        classifier-free guidance when ``uncond`` is given. ``callback(i, t, x,
        x0)`` sees each new ``x`` and the sampler's prediction of the clean
        latents ``x0`` (None if the sampler gives none), both in U-Net space.
        Starting part-way down the schedule (noised real latents, fewer
        timesteps) gives image-to-image editing."""
        num = x.shape[0]
        for i, t in enumerate(timesteps):
            model_in = sampler.scale_model_input(x, t)
            t_batch = torch.full((num,), int(t), device=self.device, dtype=torch.long)
            if uncond is not None:  # one batched pass for both predictions
                out_u, out_c = self.denoise(torch.cat([model_in, model_in]), torch.cat([t_batch, t_batch]),
                                            torch.cat([uncond, cond])).chunk(2)
                out = out_u + scale * (out_c - out_u)
                if guidance_rescale:
                    out = self._rescale_guidance(out, out_c, guidance_rescale)
            else:
                out = self.denoise(model_in, t_batch, cond)
            step = sampler.step(out, t, x, eta=eta, generator=generator)
            x = step.prev_sample
            if callback is not None:
                callback(i, t, x, getattr(step, "pred_original_sample", None))
        return x

    @staticmethod
    def _rescale_guidance(guided, cond, rescale: float):
        """Guidance rescale (as diffusers' ``rescale_noise_cfg``): match the
        per-sample std of the guided prediction to the conditional one's."""
        dims = list(range(1, guided.ndim))
        std_cond = cond.float().std(dim=dims, keepdim=True)
        std_guided = guided.float().std(dim=dims, keepdim=True)
        rescaled = guided.float() * (std_cond / std_guided)
        return (rescale * rescaled + (1 - rescale) * guided.float()).to(guided.dtype)

    # ---- optimization ----------------------------------------------------------
    def configure_optimizers(self):
        optimizer = instantiate_from_config(self.optimizer_config, params=self.unet.parameters())
        if self.scheduler_config is None:
            return optimizer
        scheduler = call_with_supported_kwargs(
            self.scheduler_config, optimizer=optimizer, total_steps=self.trainer.estimated_stepping_batches
        )
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}
