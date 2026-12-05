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
    autoencoder is only needed to turn samples into images.

    Args:
        unet: config for the denoiser, called as ``unet(x, t).sample``
            (e.g. ``diffusers.UNet2DModel``). Its ``config.in_channels`` and
            ``config.sample_size`` give the latent shape for sampling.
        noise_scheduler: config for the training noise schedule
            (e.g. ``diffusers.DDPMScheduler``). Its ``prediction_type``
            ("epsilon" or "v_prediction") sets the training target.
        optimizer: optimizer config; the model passes the U-Net parameters.
        scheduler: optional LR schedule config (receives ``total_steps``).
        sampler: optional config for the sampling scheduler; default
            ``DDIMScheduler`` built from the noise scheduler's config.
        first_stage: ``{checkpoint, use_ema}`` of the stage-1 autoencoder used
            to decode samples. Loaded lazily and kept out of this model's
            checkpoints. Pin it (``hf://owner/repo@<revision>/...`` or a fixed
            file) so it always matches the latents.
        latent_meta: path to the latent shards' ``meta.json``. At fit time it
            sets ``scale_factor`` (1 / latent std) and the model refuses to
            train if its ``checkpoint_sha256`` differs from ``first_stage``'s.
        scale_factor: explicit scale factor; overrides ``latent_meta``.
            Stored in checkpoints, so inference needs neither.
        snr_gamma: Min-SNR loss weighting (Hang et al., 2023); null disables.
        num_inference_steps: default number of sampling steps.
        val_timesteps: fixed timesteps at which validation loss is measured;
            each gets its own ``val_loss_t<step>`` curve.
        val_seed: seed for validation noise, so ``val_loss`` is deterministic.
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
        snr_gamma: float = None,
        num_inference_steps: int = 50,
        val_timesteps: tuple = (100, 500, 900),
        val_seed: int = 0,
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
        # The frozen autoencoder is not a registered submodule: it is not
        # trained, not averaged by EMA, and not saved in this model's checkpoints.
        object.__setattr__(self, "_first_stage", None)
        object.__setattr__(self, "_first_stage_value_range", (-1.0, 1.0))

    # ---- latent shape / scale ------------------------------------------------
    @property
    def latent_shape(self):
        cfg = self.unet.config
        size = cfg.sample_size
        h, w = (size, size) if isinstance(size, int) else tuple(size)
        return cfg.in_channels, h, w

    def _scale(self) -> torch.Tensor:
        if torch.isnan(self.scale_factor):
            raise RuntimeError("scale_factor is unknown: set model.params.scale_factor or latent_meta")
        return self.scale_factor

    def _read_latent_meta(self):
        if not self.latent_meta:
            return
        if not os.path.exists(self.latent_meta):
            raise FileNotFoundError(f"latent_meta {self.latent_meta!r} not found (run the encode task first)")
        with open(self.latent_meta, encoding="utf-8") as f:
            meta = json.load(f)
        if self.hparams.scale_factor is None:
            scale = meta.get("suggested_scale_factor")
            if not scale:
                raise ValueError(f"{self.latent_meta} has no suggested_scale_factor")
            self.scale_factor.fill_(float(scale))
        rank_zero_info(f"latent scale_factor = {float(self.scale_factor):.5f}")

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
        return self.unet(x, t).sample

    def diffusion_loss(self, latents, noise, t, cond=None):
        """Per-sample loss at timesteps ``t``."""
        z0 = latents * self._scale()
        noisy = self.noise_scheduler.add_noise(z0, noise, t)
        pred = self.denoise(noisy, t, cond)
        loss = F.mse_loss(pred.float(), self._target(z0, noise, t).float(), reduction="none")
        loss = loss.mean(dim=list(range(1, loss.ndim)))
        weights = self._snr_weights(t)
        return loss * weights if weights is not None else loss

    def training_step(self, batch, batch_idx):
        latents = batch[0]
        noise = torch.randn_like(latents)
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (latents.shape[0],),
                          device=latents.device)
        loss = self.diffusion_loss(latents, noise, t).mean()
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Deterministic: fixed noise per batch and fixed timesteps."""
        latents = batch[0]
        gen = torch.Generator().manual_seed(self.val_seed + batch_idx)
        noise = torch.randn(latents.shape, generator=gen).to(latents)
        losses = []
        for step in self.val_timesteps:
            t = torch.full((latents.shape[0],), step, device=latents.device, dtype=torch.long)
            loss = self.diffusion_loss(latents, noise, t).mean()
            self.log(f"val_loss_t{step}", loss, on_epoch=True)
            losses.append(loss)
        val_loss = torch.stack(losses).mean()
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True)
        return val_loss

    # ---- sampling --------------------------------------------------------------
    def make_sampler(self):
        if self.sampler_config:
            return instantiate_from_config(self.sampler_config)
        from diffusers import DDIMScheduler

        return DDIMScheduler.from_config(self.noise_scheduler.config)

    @torch.no_grad()
    def sample(self, num: int, generator: torch.Generator = None, steps: int = None, eta: float = 0.0):
        """Generate ``num`` latents (unscaled, ready for ``decode``)."""
        sampler = self.make_sampler()
        sampler.set_timesteps(steps or self.num_inference_steps, device=self.device)
        x = torch.randn((num, *self.latent_shape), generator=generator).to(self.device)
        x = x * sampler.init_noise_sigma
        for t in sampler.timesteps:
            model_in = sampler.scale_model_input(x, t)
            t_batch = torch.full((num,), int(t), device=self.device, dtype=torch.long)
            out = self.denoise(model_in, t_batch)
            x = sampler.step(out, t, x, eta=eta, generator=generator).prev_sample
        return x / self._scale()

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
