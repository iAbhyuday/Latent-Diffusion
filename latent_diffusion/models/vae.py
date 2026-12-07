import contextlib
import math

import torch
import torch.distributed as dist
from torch import nn
import pytorch_lightning as pl
from latent_diffusion.config import call_with_supported_kwargs, instantiate_from_config
from latent_diffusion.modules import KLBottleNeck
from latent_diffusion.losses.loss import gan_loss_hinge_dis


class FIDMetric:
    """
    Wrapper for FID (Fréchet Inception Distance) metric computation.

    Handles proper preprocessing of images for FID calculation.

    Currently unused: measuring is disabled (see `measure`), so the VAE does
    not build or log it. Re-enable `measure`/`compute` before wiring it back
    in and monitoring "fid" for checkpoints.
    """
    def __init__(self, dim: int = 2048):
        # Imported lazily: needs torch-fidelity and downloads Inception weights
        from torchmetrics.image.fid import FrechetInceptionDistance
        self.fid = FrechetInceptionDistance(feature=dim).to(
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
    
    def measure(self, x, y):
        pass
        # Disabled due to MKL Segfault on current environment
        # Map from [-1,1] → [0,1]
        # x = (x.clamp(-1, 1) + 1) / 2
        # y = (y.clamp(-1, 1) + 1) / 2
        # Resize to 299x299 for Inception (if not already)
        # if x.shape[-1] != 299:
        #     x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        #     y = F.interpolate(y, size=(299, 299), mode="bilinear", align_corners=False)

        # Convert to uint8 [0,255]
        # x = (x * 255).to(torch.uint8)
        # y = (y * 255).to(torch.uint8)
        # Update FID
        # self.fid.update(x, real=True)
        # self.fid.update(y, real=False)

    def compute(self):
        return 0.0
        # fid_score = self.fid.compute()
        # self.fid.reset()
        # return fid_score


class VAE(pl.LightningModule):
    """
    Variational Autoencoder with KL regularization and GAN-based discriminator.

    This model uses a KL bottleneck for continuous latent space regularization
    and includes a PatchGAN discriminator for adversarial training.

    Every component is given as a ``{target, params}`` config, so architecture,
    losses and optimizers are chosen from YAML.

    Loss (per image, generator side)::

        rec = L1(x, x_) + perceptual_weight * perceptual(x, x_)    # means over pixels
        nll = rec / exp(logvar) + logvar                           # learned output scale
        loss = nll + kl_weight * KL / num_pixels + d_weight * g_loss

    ``KL`` is summed over all latent elements and divided by the number of
    image values (C*H*W), so ``kl_weight`` means the same as in the original
    Latent Diffusion code (which sums the reconstruction over pixels instead):
    1e-6 is its standard value. The adaptive adversarial weight is invariant
    to this scaling.

    Args:
        encoder, decoder: configs for the encoder/decoder modules. The model
            reads ``encoder.out_channels`` and ``decoder.in_channels`` from the
            built modules to size the 1x1 convs around the bottleneck.
        discriminator: config for the patch discriminator.
        perceptual_loss: config for a frozen perceptual metric called as
            ``fn(input, reconstruction)`` returning per-sample values
            (e.g. ``lpips.LPIPS``).
        embed_dim: latent channels.
        optimizer, disc_optimizer: optimizer configs for the autoencoder and
            discriminator; the model passes the parameters.
        scheduler: optional LR schedule config for the autoencoder optimizer.
            Receives ``optimizer`` and, if it accepts it, ``total_steps``.
        disc_scheduler: schedule for the discriminator (default: same config).
            Its ``total_steps`` counts only steps after ``disc_start``.
        kl_weight: KL weight in Latent Diffusion's convention (see above).
        perceptual_weight: weight of the perceptual term.
        disc_start: generator steps before the adversarial loss is enabled.
        disc_weight: scale on the adaptive adversarial weight.
        adversarial_weight: fixed adversarial weight when not adaptive.
        use_adaptive_weight: balance adversarial vs reconstruction gradients
            at the decoder's last layer (as in Latent Diffusion).
        d_weight_max: clamp for the adaptive weight.
        grad_acc_steps: micro-batches per optimizer step. Losses are averaged
            over the micro-batches of a step, and the last (possibly smaller)
            group of every epoch also steps.
        gradient_clip_val: max gradient norm per optimizer (0 disables).
            The VAE uses manual optimization, so set clipping here, not on
            the Trainer.
        logvar_init: initial value of the learnable output log-variance.
        posterior_logvar_max: upper bound on the posterior log-variance
            (default 4, i.e. std <= ~7.4). Out-of-range values keep their
            gradient, so the KL term pulls them back (see
            `modules.kl.clamp_keep_grad`).
        max_nonfinite_steps: a micro-batch whose loss is NaN/inf on any GPU
            is skipped on every GPU; after this many in a row, training stops
            with an error instead of silently freezing (0 disables the stop).
        value_range: range of the input images; only used for PSNR.
    """
    def __init__(
        self,
        encoder: dict,
        decoder: dict,
        embed_dim: int,
        discriminator: dict = None,
        perceptual_loss: dict = None,
        optimizer: dict = None,
        disc_optimizer: dict = None,
        scheduler: dict = None,
        disc_scheduler: dict = None,
        kl_weight: float = 1e-6,
        perceptual_weight: float = 1.0,
        disc_start: int = 10000,
        disc_weight: float = 0.5,
        adversarial_weight: float = 0.1,
        use_adaptive_weight: bool = True,
        d_weight_max: float = 1e4,
        grad_acc_steps: int = 1,
        gradient_clip_val: float = 1.0,
        logvar_init: float = 0.0,
        value_range: tuple = (-1.0, 1.0),
        posterior_logvar_max: float = 4.0,
        max_nonfinite_steps: int = 20,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False

        self.optimizer_config = optimizer
        self.disc_optimizer_config = disc_optimizer
        self.scheduler_config = scheduler
        self.disc_scheduler_config = disc_scheduler or scheduler

        self.disc_start = disc_start
        self.grad_acc_steps = max(int(grad_acc_steps), 1)
        self.disc_weight = disc_weight
        self.adversarial_weight = adversarial_weight
        self.use_adaptive_weight = use_adaptive_weight
        self.gradient_clip_val = gradient_clip_val
        self.d_weight_max = d_weight_max
        self.beta = float(kl_weight)
        self.p_weight = float(perceptual_weight)
        self.data_span = float(value_range[1]) - float(value_range[0])
        self.max_nonfinite_steps = int(max_nonfinite_steps)
        self._nonfinite_streak = 0
        self._nonfinite_total = 0

        self.encoder = instantiate_from_config(encoder)
        # One 1x1 conv from encoder features to (mean, logvar); a separate
        # pre-bottleneck 1x1 conv in front of it added nothing (linear o linear).
        self.kl = KLBottleNeck(self.encoder.out_channels, out_channels=embed_dim,
                               logvar_max=posterior_logvar_max)
        self.decoder = instantiate_from_config(decoder)
        self.post_quant = nn.Conv2d(embed_dim, self.decoder.in_channels, kernel_size=1)

        # Training-only parts: a slim checkpoint (scripts/slim_checkpoint.py)
        # leaves them out, giving an inference-only model (no LPIPS / VGG).
        self.discriminator = instantiate_from_config(discriminator) if discriminator else None
        # Multi-GPU (DDP): keep the discriminator out of DDP's gradient
        # bookkeeping. DDP then only manages the autoencoder, whose parameters
        # are all used every step, so plain `ddp` works (no
        # find_unused_parameters for the idle discriminator before disc_start),
        # and the discriminator's own backward pass does not re-enter DDP.
        # Its weights and gradients are synced by hand instead (see
        # on_fit_start and _sync_discriminator_grads).
        self._ddp_params_and_buffers_to_ignore = [] if self.discriminator is None else [
            f"discriminator.{name}" for name, _ in self.discriminator.named_parameters()
        ] + [f"discriminator.{name}" for name, _ in self.discriminator.named_buffers()]

        # Learnable log-variance for uncertainty weighting
        self.logvar = nn.Parameter(torch.ones(size=()) * logvar_init)

        self.perceptual_loss_fn = instantiate_from_config(perceptual_loss) if perceptual_loss else None
        if self.perceptual_loss_fn is not None:
            for param in self.perceptual_loss_fn.parameters():
                param.requires_grad = False  # Frozen metric

    # ---- model -------------------------------------------------------------
    def encode(self, x, sample: bool = True):
        """Returns (z, per-sample KL summed over latents, mean of mu, mean of sigma).

        The posterior (sampling and KL) is computed in fp32, see KLBottleNeck.
        """
        mean, logvar = self.kl.moments(self.encoder(x))
        std = torch.exp(0.5 * logvar)
        z = self.kl.sample(mean, std) if sample else mean
        kl = self.kl.kl_divergence(mean, logvar)
        # Extremes, for monitoring: averages hide a few runaway latents
        self._posterior_extremes = (logvar.detach().max(), mean.detach().abs().max())
        return z, kl, mean.mean(), std.mean()

    def decode(self, z):
        return self.decoder(self.post_quant(z))

    def forward(self, input_image):
        """Samples the posterior while training, uses its mean otherwise."""
        z, kl, mean, std = self.encode(input_image, sample=self.training)
        x_ = self.decode(z)
        return x_, z, kl.mean(), mean, std

    def _reconstruction_terms(self, x, x_):
        """Per-sample L1 and perceptual distances (means over pixels)."""
        l1 = torch.abs(x.contiguous() - x_.contiguous()).mean(dim=[1, 2, 3])
        lp = self.perceptual_loss_fn(x.contiguous(), x_.contiguous()).reshape(x.shape[0])
        return l1, lp

    def discriminate(self, real, fake):
        """Discriminator logits for real and fake images, from ONE forward pass.

        Both the generator's adversarial loss and the discriminator update go
        through here. Batch-statistics layers (the default BatchNorm) normalize
        a sample by the rest of its batch, so a fakes-only batch would be scored
        differently from the real+fake batch the discriminator learns on: the
        generator would be optimizing against a different discriminator.
        """
        logits = self.discriminator(torch.cat([real.contiguous(), fake.contiguous()]))
        return logits[: real.shape[0]], logits[real.shape[0]:]

    def _nll(self, rec):
        return rec / torch.exp(self.logvar) + self.logvar

    # ---- step bookkeeping (manual optimization) ----------------------------
    def _batches_per_epoch(self) -> int:
        return int(self.trainer.num_training_batches)

    def _steps_per_epoch(self) -> int:
        return math.ceil(self._batches_per_epoch() / self.grad_acc_steps)

    def _is_last_micro_batch(self, batch_idx: int) -> bool:
        return (batch_idx + 1) % self.grad_acc_steps == 0 or batch_idx + 1 == self._batches_per_epoch()

    def _group_size(self, batch_idx: int) -> int:
        """Micro-batches in the accumulation group containing ``batch_idx``."""
        start = (batch_idx // self.grad_acc_steps) * self.grad_acc_steps
        return min(self.grad_acc_steps, self._batches_per_epoch() - start)

    def _generator_steps(self, batch_idx: int) -> int:
        """Generator optimizer steps taken so far (resume-safe).

        `trainer.global_step` is not used because in manual optimization it
        counts steps of *every* optimizer, so it speeds up once the
        discriminator starts stepping.
        """
        return self.current_epoch * self._steps_per_epoch() + batch_idx // self.grad_acc_steps

    def _total_generator_steps(self) -> int:
        batches = self.trainer.estimated_stepping_batches
        epochs = self.trainer.max_epochs
        if self.trainer.max_steps in (None, -1) and epochs and epochs > 0:
            return max(epochs * math.ceil((batches // epochs) / self.grad_acc_steps), 1)
        return max(math.ceil(batches / self.grad_acc_steps), 1)

    # ---- multi-GPU -----------------------------------------------------------
    @staticmethod
    def _world_size() -> int:
        return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    def on_fit_start(self):
        """Start every GPU from the same discriminator (DDP broadcasts only the
        parameters it manages, and the discriminator is excluded)."""
        if self._world_size() > 1:
            for tensor in list(self.discriminator.parameters()) + list(self.discriminator.buffers()):
                dist.broadcast(tensor.data, src=0)

    def _sync_discriminator_grads(self):
        """Average discriminator gradients over GPUs, as DDP would.

        Runs before the optimizer step, i.e. before AMP unscales, so every GPU
        sees the same gradients and makes the same skip-on-overflow decision.
        """
        world = self._world_size()
        if world == 1:
            return
        for p in self.discriminator.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world)

    def _grad_sync(self, step_now: bool):
        """Skip DDP's gradient all-reduce on accumulation micro-batches that do
        not step; gradients are synced once, on the micro-batch that steps."""
        strategy = self.trainer.strategy
        if step_now or self._world_size() == 1 or not hasattr(strategy, "block_backward_sync"):
            return contextlib.nullcontext()
        return strategy.block_backward_sync()

    def on_before_optimizer_step(self, optimizer):
        """Clip gradients of the optimizer about to step.

        Lightning calls this hook after AMP gradients are unscaled, so the
        threshold applies to true gradient norms. Clipping inside
        `training_step` would see loss-scaled gradients under 16-bit AMP.
        """
        params = [
            p for group in optimizer.param_groups for p in group["params"]
            if p.grad is not None
        ]
        if params and self.gradient_clip_val:
            torch.nn.utils.clip_grad_norm_(params, max_norm=self.gradient_clip_val)

    def _all_finite(self, *tensors) -> bool:
        """True if every tensor is finite on every GPU.

        The decision is shared (one all-reduce), so all GPUs take the same
        branch: skipping on one GPU only would deadlock DDP.
        """
        local = all(bool(torch.isfinite(t).all()) for t in tensors)
        if self._world_size() == 1:
            return local
        return bool(self.trainer.strategy.reduce_boolean_decision(local, all=True))

    def _skip_nonfinite(self, g_opt, d_opt):
        """Drop the current accumulation group and count the skip."""
        g_opt.zero_grad()
        d_opt.zero_grad()
        self._nonfinite_streak += 1
        self._nonfinite_total += 1
        self.log("nonfinite_skips", float(self._nonfinite_total), on_step=True, on_epoch=False, logger=True)
        if self.max_nonfinite_steps and self._nonfinite_streak >= self.max_nonfinite_steps:
            raise FloatingPointError(
                f"training loss was NaN/inf for {self._nonfinite_streak} micro-batches in a row "
                f"(step {self.global_step}); the model has diverged. Check the 'posterior_logvar_max' and "
                "'posterior_mu_absmax' charts, lower the learning rate, or restart from an earlier checkpoint."
            )

    # ---- training ----------------------------------------------------------
    def training_step(self, batch, batch_idx):
        input_image, _ = batch
        g_opt, d_opt = self.optimizers()
        g_sched, d_sched = self.lr_schedulers() or (None, None)
        use_disc = self._generator_steps(batch_idx) > self.disc_start
        step_now = self._is_last_micro_batch(batch_idx)
        group = self._group_size(batch_idx)
        num_pixels = input_image[0].numel()

        # Generator update. Toggling freezes every parameter outside g_opt
        # (the discriminator), so the adversarial term does not leave
        # gradients on the discriminator that d_opt would later apply.
        self.toggle_optimizer(g_opt)
        x_, _, kl_loss, mean, std = self(input_image)
        l1, lp = self._reconstruction_terms(input_image, x_)
        w_nll = self._nll(l1 + self.p_weight * lp).mean()
        kl_term = self.beta * kl_loss / num_pixels
        total_loss = w_nll + kl_term

        # NaN/inf guard. Checked before the discriminator sees the fakes: its
        # BatchNorm would otherwise store NaN in its running statistics.
        # The backward pass still runs (DDP expects one on every GPU), but its
        # gradients are thrown away instead of stepped.
        if not self._all_finite(total_loss.detach(), x_.detach()):
            with self._grad_sync(step_now):
                self.manual_backward(total_loss / group)
            self.untoggle_optimizer(g_opt)
            self._skip_nonfinite(g_opt, d_opt)
            return None
        self._nonfinite_streak = 0

        # Discriminator adversarial loss (only after warm-up). Reals go through
        # with the fakes (detached: no gradient needed) so the generator is scored
        # by the same discriminator view the discriminator is trained on.
        if use_disc:
            _, dis_fake = self.discriminate(input_image.detach(), x_)
            g_loss = -torch.mean(dis_fake)
            if self.use_adaptive_weight:
                d_weight = self.calculate_adaptive_weight(w_nll, g_loss, self.get_last_layer())
            else:
                d_weight = torch.tensor(self.adversarial_weight, device=self.device)
            total_loss = total_loss + d_weight * g_loss
            self.log("g_loss", g_loss.detach(), on_step=True, on_epoch=True, prog_bar=True)
            self.log("d_weight", d_weight, on_step=True, on_epoch=False, logger=True)

        with self._grad_sync(step_now):
            self.manual_backward(total_loss / group)
        if step_now:
            # Gradient clipping happens in on_before_optimizer_step
            g_opt.step()
            if g_sched is not None:
                g_sched.step()  # manual optimization steps schedules itself
            g_opt.zero_grad()
        self.untoggle_optimizer(g_opt)

        # Discriminator update, on the same real+fake batch layout
        if use_disc:
            dis_real, dis_fake = self.discriminate(input_image.detach(), x_.detach())
            d_loss = gan_loss_hinge_dis(dis_fake, dis_real)
            self.manual_backward(d_loss / group)
            if step_now:
                self._sync_discriminator_grads()
                d_opt.step()
                if d_sched is not None:
                    d_sched.step()
                d_opt.zero_grad()
            self.log("d_loss", d_loss.detach(), prog_bar=True, on_epoch=True, on_step=True)
            self.log("logits_real", dis_real.mean().detach(), on_step=True, on_epoch=False)
            self.log("logits_fake", dis_fake.mean().detach(), on_step=True, on_epoch=False)

        self.log("lr", g_opt.param_groups[0]["lr"], on_step=True, prog_bar=True, on_epoch=False)
        # Generator optimizer steps so far: what disc_start counts. W&B's x-axis
        # (trainer/global_step) counts batches per GPU instead.
        self.log("generator_step", float(self._generator_steps(batch_idx)), on_step=True, on_epoch=False)
        self.log("gan_active", float(use_disc), on_step=True, on_epoch=False)
        self.log("logvar", self.logvar.detach(), on_step=True, on_epoch=False, logger=True)
        self.log("mu", mean, on_step=True, prog_bar=True, on_epoch=False, logger=True)
        self.log("std", std, on_step=True, prog_bar=True, on_epoch=False, logger=True)
        logvar_max, mu_absmax = self._posterior_extremes
        self.log("posterior_logvar_max", logvar_max, on_step=True, on_epoch=False, logger=True)
        self.log("posterior_mu_absmax", mu_absmax, on_step=True, on_epoch=False, logger=True)
        self.log("kl", kl_loss.detach(), on_step=True, on_epoch=True, logger=True)
        self.log("kl_loss", kl_term.detach(), on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("l1", l1.mean().detach(), on_step=True, on_epoch=True, logger=True)
        self.log("lpips", lp.mean().detach(), on_step=True, on_epoch=True, logger=True)
        self.log("recon_loss", w_nll.detach(), on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("loss", total_loss.detach(), on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        """Deterministic: decodes the posterior mean."""
        x, _ = batch
        z, kl, _, _ = self.encode(x, sample=False)
        x_ = self.decode(z)
        l1, lp = self._reconstruction_terms(x, x_)
        rec = l1 + self.p_weight * lp
        mse = (((x - x_) / self.data_span) ** 2).mean(dim=[1, 2, 3])
        psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-10))
        val_loss = self._nll(rec).mean() + self.beta * kl.mean() / x[0].numel()
        self.log("val_l1", l1.mean(), on_epoch=True, logger=True, sync_dist=True)
        self.log("val_lpips", lp.mean(), on_epoch=True, logger=True, sync_dist=True)
        self.log("val_psnr", psnr.mean(), on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_kl", kl.mean(), on_epoch=True, logger=True, sync_dist=True)
        # Plain reconstruction error (no learned scale): use this to pick checkpoints
        self.log("val_rec", rec.mean(), on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return val_loss

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer):
        nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        self.log("nll_grad", torch.norm(nll_grads).detach(), on_step=True, on_epoch=False, logger=True)
        self.log("g_grad", torch.norm(g_grads).detach(), on_step=True, on_epoch=False, logger=True)
        d_weight = torch.clamp(d_weight, 0.0, self.d_weight_max).detach()
        return d_weight * self.disc_weight

    # ---- inference API (shared with VQVAE) --------------------------------
    @torch.no_grad()
    def encode_latents(self, x, sample: bool = False):
        """Images -> latents. ``sample=False`` returns the posterior mean."""
        return self.encode(x, sample=sample)[0]

    @torch.no_grad()
    def decode_latents(self, z):
        """Latents -> images."""
        return self.decode(z)

    def configure_optimizers(self):
        """Build both optimizers (and schedules) from their configs."""
        if self.discriminator is None or self.perceptual_loss_fn is None or not self.optimizer_config \
                or not self.disc_optimizer_config:
            raise RuntimeError("this VAE was built without its discriminator, perceptual loss or optimizers "
                               "(an inference-only slim checkpoint): train or resume from the full checkpoint")
        g_params = (
            list(self.encoder.parameters())
            + list(self.kl.parameters())
            + list(self.post_quant.parameters())
            + list(self.decoder.parameters())
            + [self.logvar]  # learnable log-variance for uncertainty weighting
        )
        g_optimizer = instantiate_from_config(self.optimizer_config, params=g_params)
        d_optimizer = instantiate_from_config(
            self.disc_optimizer_config, params=self.discriminator.parameters()
        )
        if self.scheduler_config is None:
            return [g_optimizer, d_optimizer]

        total = self._total_generator_steps()
        g_sched = call_with_supported_kwargs(self.scheduler_config, optimizer=g_optimizer, total_steps=total)
        # The discriminator only steps after disc_start
        d_sched = call_with_supported_kwargs(
            self.disc_scheduler_config, optimizer=d_optimizer, total_steps=max(total - self.disc_start, 1)
        )
        return (
            [g_optimizer, d_optimizer],
            [
                {"scheduler": g_sched, "interval": "step"},
                {"scheduler": d_sched, "interval": "step"},
            ],
        )
