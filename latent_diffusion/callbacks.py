"""Lightning callbacks referenced from configs (``callbacks:`` section)."""
import os

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.utilities import rank_zero_only

from latent_diffusion.config import dump_config


class EMA(pl.Callback):
    """Exponential moving average of selected weights, swapped in for validation.

    The EMA weights are saved in every checkpoint under
    ``checkpoint["callbacks"]["EMA"]["ema_state"]`` (parameter name -> tensor)
    and restored on resume, so a preempted run keeps its average.

    Args:
        decay: EMA decay per update.
        update_every: update once every N optimizer steps.
        include: substrings; parameters whose name contains any of them are
            averaged.
    """

    def __init__(self, decay: float = 0.9999, update_every: int = 1,
                 include: tuple = ("encoder", "decoder")):
        super().__init__()
        self.decay = decay
        self.update_every = update_every
        self.include = tuple(include)
        self.ema_state = {}
        self.backup = {}

    def state_dict(self):
        return {
            "decay": self.decay,
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
        }

    def load_state_dict(self, state_dict):
        # Tensors are moved to the parameter's device on first use
        self.ema_state = dict(state_dict.get("ema_state", {}))

    def _tracked(self, pl_module):
        for name, param in pl_module.named_parameters():
            if param.requires_grad and any(s in name for s in self.include):
                yield name, param

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (trainer.global_step + 1) % self.update_every != 0:
            return
        for name, param in self._tracked(pl_module):
            ema = self.ema_state.get(name)
            if ema is None:
                self.ema_state[name] = param.detach().clone()
                continue
            if ema.device != param.device:
                ema = self.ema_state[name] = ema.to(param.device)
            ema.mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)

    def on_validation_start(self, trainer, pl_module):
        self.backup = {}
        for name, param in pl_module.named_parameters():
            if name in self.ema_state:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.ema_state[name])

    def on_validation_end(self, trainer, pl_module):
        for name, param in pl_module.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


class ImageReconstruction(pl.Callback):
    """Log input|reconstruction pairs from the first validation batch.

    Works with the W&B and TensorBoard loggers; does nothing for others.

    Args:
        num_images: how many pairs to log.
        value_range: the range the model's images live in, e.g. [-1, 1] or
            [0, 1]; used to map them to [0, 1] for display.
    """

    def __init__(self, num_images: int = 8, value_range: tuple = (-1.0, 1.0)):
        super().__init__()
        self.num_images = num_images
        self.low, self.high = map(float, value_range)

    def _to_unit(self, x):
        return ((x - self.low) / (self.high - self.low)).clamp(0, 1)

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                                dataloader_idx=0):
        if batch_idx != 0 or trainer.sanity_checking:
            return
        images = batch[0][: self.num_images].to(pl_module.device)
        recon = pl_module(images)
        recon = recon[0] if isinstance(recon, tuple) else recon
        images = self._to_unit(images.float().cpu())
        recon = self._to_unit(recon.float().cpu())

        logger = trainer.logger
        if isinstance(logger, WandbLogger):
            import wandb
            pairs = [wandb.Image(torch.cat([o, r], dim=2)) for o, r in zip(images, recon)]
            logger.experiment.log({"reconstructions": pairs, "trainer/global_step": trainer.global_step})
        elif isinstance(logger, TensorBoardLogger):
            logger.experiment.add_images(
                "Validation/Reconstruction", torch.cat([images, recon], dim=0), trainer.global_step
            )


class SaveConfig(pl.Callback):
    """Store the resolved run config in checkpoints and as ``config.yaml``.

    ``main.py`` attaches this automatically, so a checkpoint alone is enough to
    rebuild its model and preprocessing for inference.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["config"] = self.config

    @rank_zero_only
    def on_fit_start(self, trainer, pl_module):
        out_dir = trainer.log_dir or trainer.default_root_dir
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
            f.write(dump_config(self.config))
