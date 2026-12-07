import torch
from torch import nn
import pytorch_lightning as pl
from latent_diffusion.config import call_with_supported_kwargs, instantiate_from_config


class VQVAE(pl.LightningModule):
    """
    Vector Quantized Variational Autoencoder (VQ-VAE) implementation.

    This model encodes images to a discrete latent space using vector quantization,
    enabling high-quality image reconstruction and generation.

    Every component is given as a ``{target, params}`` config.

    Args:
        encoder, decoder: configs for the encoder/decoder modules. The model
            reads ``encoder.out_channels`` and ``decoder.in_channels`` from the
            built modules to size the 1x1 convs around the quantizer.
        quantizer: config for a quantizer exposing ``embed_dim`` and returning
            ``(code, commitment_loss, codebook_loss_or_None, perplexity)``.
        perceptual_loss: config for a perceptual loss called as
            ``fn(reconstruction, input)`` returning an already-weighted scalar
            (e.g. ``latent_diffusion.modules.PerceptualLoss``).
        optimizer: optimizer config; the model passes its trainable parameters.
        scheduler: optional LR schedule config. Receives ``optimizer`` and, if
            it accepts it, ``total_steps``. Stepped every optimizer step.

    Gradient clipping uses automatic optimization, so set
    ``trainer.gradient_clip_val`` in the config.
    """
    def __init__(
        self,
        encoder: dict,
        decoder: dict,
        quantizer: dict,
        perceptual_loss: dict = None,
        optimizer: dict = None,
        scheduler: dict = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.optimizer_config = optimizer
        self.scheduler_config = scheduler

        self.encoder = instantiate_from_config(encoder)
        self.vq = instantiate_from_config(quantizer)
        self.codebook_size = getattr(self.vq, "codebook_size", None)
        self.pre_quant = nn.Conv2d(self.encoder.out_channels, self.vq.embed_dim, kernel_size=1)
        self.decoder = instantiate_from_config(decoder)
        self.post_quant = nn.Conv2d(self.vq.embed_dim, self.decoder.in_channels, kernel_size=1)
        # Training-only: a slim checkpoint (scripts/slim_checkpoint.py) leaves it out
        self.perceptual_loss = instantiate_from_config(perceptual_loss) if perceptual_loss else None

    def forward(self, input_image):
        z = self.encoder(input_image)
        z = self.pre_quant(z)
        code, commitment_loss, codebook_loss, encoding = self.vq(z)
        code = self.post_quant(code)
        x_ = self.decoder(code)

        return x_, code, commitment_loss, codebook_loss, encoding

    # ---- inference API (shared with VAE) ----------------------------------
    @torch.no_grad()
    def encode_latents(self, x):
        """Images -> quantized latents (before post_quant)."""
        code, *_ = self.vq(self.pre_quant(self.encoder(x)))
        return code

    @torch.no_grad()
    def decode_latents(self, code):
        """Quantized latents -> images."""
        return self.decoder(self.post_quant(code))

    def _total_loss(self, recon_loss, ploss, commitment_loss, codebook_loss):
        total = recon_loss + ploss + commitment_loss
        if codebook_loss is not None:
            total = total + codebook_loss
        return total

    def training_step(self, batch, batch_idx):
        input_image, _ = batch
        x_, _, commitment_loss, codebook_loss, perplexity = self(input_image)
        recon_loss = torch.abs(input_image.contiguous() - x_.contiguous()).mean()
        ploss = self.perceptual_loss(x_, input_image)
        total_loss = self._total_loss(recon_loss, ploss, commitment_loss, codebook_loss)
        optimizer = self.optimizers()
        lr = optimizer.param_groups[0]["lr"]
        self.log("lr", lr, on_step=True, prog_bar=True, on_epoch=False)
        self.log("ploss", ploss, on_step=True, on_epoch=False, prog_bar=True, logger=True)
        self.log("commit_loss", commitment_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        if codebook_loss is not None:
            self.log("codebook_loss", codebook_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("ppl", perplexity, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("recloss", recon_loss, on_epoch=True, prog_bar=True, logger=True)
        self.log("train_loss", total_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        input_image, _ = batch
        x_, _, commitment_loss, codebook_loss, _ = self(input_image)
        recon_loss = torch.abs(input_image.contiguous() - x_.contiguous()).mean()
        ploss = self.perceptual_loss(x_, input_image)
        total_loss = self._total_loss(recon_loss, ploss, commitment_loss, codebook_loss)
        self.log("val_ploss", ploss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_commit_loss", commitment_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_recon_loss", recon_loss,  on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val_loss", total_loss,  on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return total_loss

    def configure_optimizers(self):
        if self.perceptual_loss is None or not self.optimizer_config:
            raise RuntimeError("this VQVAE was built without its perceptual loss or optimizer "
                               "(an inference-only slim checkpoint): train or resume from the full checkpoint")
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = instantiate_from_config(self.optimizer_config, params=params)
        if self.scheduler_config is None:
            return optimizer
        scheduler = call_with_supported_kwargs(
            self.scheduler_config,
            optimizer=optimizer,
            total_steps=self.trainer.estimated_stepping_batches,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }
