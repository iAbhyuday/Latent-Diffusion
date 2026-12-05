import torch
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

    Args:
        encoder, decoder: configs for the encoder/decoder modules. The model
            reads ``encoder.out_channels`` and ``decoder.in_channels`` from the
            built modules to size the 1x1 convs around the bottleneck.
        discriminator: config for the patch discriminator.
        perceptual_loss: config for a frozen perceptual metric called as
            ``fn(input, reconstruction)`` returning per-sample values
            (e.g. ``lpips.LPIPS``).
        bottleneck_channels: channels entering the KL bottleneck (the
            pre-bottleneck conv outputs twice this).
        embed_dim: latent channels.
        optimizer, disc_optimizer: optimizer configs for the autoencoder and
            discriminator; the model passes the parameters.
        scheduler: optional LR schedule config applied to both optimizers
            (``disc_scheduler`` overrides it for the discriminator). Receives
            ``optimizer`` and, if it accepts it, ``total_steps``.
        kl_weight: weight of the KL term.
        perceptual_weight: weight of the perceptual term.
        disc_start: generator steps before the adversarial loss is enabled.
        disc_weight: scale on the adaptive adversarial weight.
        adversarial_weight: fixed adversarial weight when not adaptive.
        use_adaptive_weight: balance adversarial vs reconstruction gradients.
        d_weight_max: clamp for the adaptive weight.
        grad_acc_steps: micro-batches per optimizer step.
        gradient_clip_val: max gradient norm per optimizer (0 disables).
            The VAE uses manual optimization, so set clipping here, not on
            the Trainer.
        logvar_init: initial value of the learnable output log-variance.
    """
    def __init__(
        self,
        encoder: dict,
        decoder: dict,
        discriminator: dict,
        perceptual_loss: dict,
        bottleneck_channels: int,
        embed_dim: int,
        optimizer: dict,
        disc_optimizer: dict,
        scheduler: dict = None,
        disc_scheduler: dict = None,
        kl_weight: float = 1e-6,
        perceptual_weight: float = 1.0,
        disc_start: int = 10000,
        disc_weight: float = 0.5,
        adversarial_weight: float = 0.1,
        use_adaptive_weight: bool = False,
        d_weight_max: float = 50.0,
        grad_acc_steps: int = 1,
        gradient_clip_val: float = 1.0,
        logvar_init: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False

        self.optimizer_config = optimizer
        self.disc_optimizer_config = disc_optimizer
        self.scheduler_config = scheduler
        self.disc_scheduler_config = disc_scheduler or scheduler

        self.disc_start = disc_start
        self.grad_acc_steps = grad_acc_steps
        self.disc_weight = disc_weight
        self.adversarial_weight = adversarial_weight
        self.use_adaptive_weight = use_adaptive_weight
        self.gradient_clip_val = gradient_clip_val
        self.d_weight_max = d_weight_max
        self.beta = float(kl_weight)
        self.p_weight = float(perceptual_weight)

        self.encoder = instantiate_from_config(encoder)
        self.pre_quant = nn.Conv2d(self.encoder.out_channels, 2 * bottleneck_channels, kernel_size=1)
        self.kl = KLBottleNeck(2 * bottleneck_channels, out_channels=embed_dim)
        self.decoder = instantiate_from_config(decoder)
        self.post_quant = nn.Conv2d(embed_dim, self.decoder.in_channels, kernel_size=1)

        self.discriminator = instantiate_from_config(discriminator)

        # Learnable log-variance for uncertainty weighting
        self.logvar = nn.Parameter(torch.ones(size=()) * logvar_init)

        self.perceptual_loss_fn = instantiate_from_config(perceptual_loss)
        for param in self.perceptual_loss_fn.parameters():
            param.requires_grad = False  # Frozen metric

    def encode(self, x):
        z = self.encoder(x)
        z = self.pre_quant(z)
        z, kl, mu, sigma = self.kl(z)
        return z, kl, mu, sigma

    def decode(self, z):
        z = self.post_quant(z)
        x_ = self.decoder(z)
        return x_
    
    def forward(self, input_image):
        z, kl, mean, std = self.encode(input_image)
        x_ = self.decode(z)
        kl_loss = (torch.sum(kl) / kl.shape[0])
        return x_, z, kl_loss, mean, std

    def _generator_steps(self, batch_idx: int) -> int:
        """Generator optimizer steps taken so far (resume-safe).

        `trainer.global_step` is not used because in manual optimization it
        counts steps of *every* optimizer, so it speeds up once the
        discriminator starts stepping.
        """
        batches_seen = self.current_epoch * self.trainer.num_training_batches + batch_idx
        return batches_seen // self.grad_acc_steps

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

    def training_step(self, batch, batch_idx):
        input_image, _ = batch
        g_opt, d_opt = self.optimizers()
        g_sched, d_sched = self.lr_schedulers() or (None, None)
        use_disc = self._generator_steps(batch_idx) > self.disc_start

        # Generator update. Toggling freezes every parameter outside g_opt
        # (the discriminator), so the adversarial term does not leave
        # gradients on the discriminator that d_opt would later apply.
        self.toggle_optimizer(g_opt)
        x_, _, kl_loss, mean, std = self(input_image)
        recon_loss = torch.abs(input_image.contiguous() - x_.contiguous()).mean(dim=[1,2,3])
        ploss = self.p_weight * self.perceptual_loss_fn(input_image.contiguous(), x_.contiguous()).squeeze()
        nll_loss = recon_loss + ploss
        nll_loss = nll_loss / torch.exp(self.logvar) + self.logvar
        w_nll = nll_loss.mean()
        nll_loss = torch.sum(nll_loss) / nll_loss.shape[0]
        
        total_loss = w_nll + self.beta * kl_loss
        
        # Discriminator adversarial loss (only after warm-up)
        if use_disc:
            dis_fake = self.discriminator(x_.contiguous())
            g_loss = -torch.mean(dis_fake)
            
            # Use adaptive or fixed weighting for adversarial loss
            if self.use_adaptive_weight:
                d_weight = self.calculate_adaptive_weight(w_nll, g_loss, self.get_last_layer())
                self.log("d_weight", d_weight, on_step=True, on_epoch=False, logger=True)
            else:
                d_weight = self.adversarial_weight
            
            total_loss = total_loss + d_weight * g_loss
            self.log("g_loss", g_loss.detach(), on_step=True, on_epoch=True, prog_bar=True)     
        self.manual_backward(total_loss)
        if (batch_idx + 1) % self.grad_acc_steps == 0:
            # Gradient clipping happens in on_before_optimizer_step
            g_opt.step()
            if g_sched is not None:
                g_sched.step()  # manual optimization steps schedules itself
            g_opt.zero_grad()
        self.untoggle_optimizer(g_opt)

        # Discriminator Update
        if use_disc:
            dis_real = self.discriminator(input_image.contiguous().detach())
            dis_fake = self.discriminator(x_.contiguous().detach())
            d_loss = gan_loss_hinge_dis(dis_fake, dis_real)
            self.manual_backward(d_loss)
            if (batch_idx + 1) % self.grad_acc_steps == 0:
                d_opt.step()
                if d_sched is not None:
                    d_sched.step()
                d_opt.zero_grad()
                self.log("d_loss", d_loss.detach(), prog_bar=True, on_epoch=True, on_step=True)

        g_lr = g_opt.param_groups[0]["lr"]
        self.log("lr", g_lr, on_step=True, prog_bar=True, on_epoch=False)
        self.log("logvar", self.logvar.detach(), on_step=True, on_epoch=False, logger=True)
        self.log("mu", mean, on_step=True, prog_bar=True, on_epoch=False, logger=True)
        self.log("std", std, on_step=True, prog_bar=True, on_epoch=False, logger=True)
        self.log("kl_loss", self.beta * kl_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("recon_loss", w_nll.detach(), on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("loss", total_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        
        return total_loss

    def validation_step(self, batch, batch_idx):
        input_image, _ = batch
        x_, _, kl_loss, _, _= self(input_image)
        
        recon_loss = torch.abs(input_image.contiguous() - x_.contiguous()).mean(dim=[1,2,3])
        ploss = self.p_weight * self.perceptual_loss_fn(input_image.contiguous(), x_.contiguous()).squeeze()
        nll_loss = recon_loss + ploss
        nll_loss = nll_loss / torch.exp(self.logvar) + self.logvar
        nll_loss = torch.sum(nll_loss) / nll_loss.shape[0]
        total_loss = nll_loss + self.beta * kl_loss
        self.log("val_recon_loss", nll_loss, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return total_loss

    def get_last_layer(self):
        return self.decoder.conv_out.weight
    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        self.log("nll_grad", torch.norm(nll_grads).detach(), on_step=True, on_epoch=False, logger=True)
        self.log("g_grad", torch.norm(g_grads).detach(), on_step=True, on_epoch=False, logger=True)
        d_weight = torch.clamp(d_weight, 0.0, self.d_weight_max).detach()
        d_weight = d_weight * self.disc_weight
        return d_weight
    # ---- inference API (shared with VQVAE) --------------------------------
    @torch.no_grad()
    def encode_latents(self, x, sample: bool = False):
        """Images -> latents. ``sample=False`` returns the posterior mean."""
        mean, logvar = self.kl.moments(self.pre_quant(self.encoder(x)))
        if sample:
            return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return mean

    @torch.no_grad()
    def decode_latents(self, z):
        """Latents -> images."""
        return self.decode(z)

    def configure_optimizers(self):
        """Build both optimizers (and schedules) from their configs."""
        g_params = (
            list(self.encoder.parameters())
            + list(self.pre_quant.parameters())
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

        # Manual optimization: Lightning counts batches, the optimizers step
        # once every grad_acc_steps batches.
        total_steps = max(self.trainer.estimated_stepping_batches // self.grad_acc_steps, 1)
        g_sched = call_with_supported_kwargs(
            self.scheduler_config, optimizer=g_optimizer, total_steps=total_steps
        )
        d_sched = call_with_supported_kwargs(
            self.disc_scheduler_config, optimizer=d_optimizer, total_steps=total_steps
        )
        return (
            [g_optimizer, d_optimizer],
            [
                {"scheduler": g_sched, "interval": "step"},
                {"scheduler": d_sched, "interval": "step"},
            ],
        )
