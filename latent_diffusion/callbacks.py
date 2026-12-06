"""Lightning callbacks referenced from configs (``callbacks:`` section)."""
import fnmatch
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.utilities import rank_zero_info, rank_zero_only, rank_zero_warn

from latent_diffusion.config import dump_config


class EMA(pl.Callback):
    """Exponential moving average of selected weights, swapped in for validation.

    The EMA weights are saved in every checkpoint under
    ``checkpoint["callbacks"]["EMA"]["ema_state"]`` (parameter name -> tensor)
    and restored on resume, so a preempted run keeps its average. Inference
    uses them by default (``inference.use_ema``), and validation (hence
    "best" checkpoint selection) runs on them, so both see the same model.

    The average is updated once per optimizer step, not per batch: with
    gradient accumulation (or a skipped non-finite step) the weights do not
    change between batches, and averaging the same weights twice would make
    the effective decay depend on ``grad_acc_steps``.

    Args:
        decay: EMA decay per update.
        update_every: update once every N optimizer steps.
        warmup: ramp the decay up as ``min(decay, (1 + n) / (10 + n))`` after
            n updates, so the average does not stay anchored to the initial
            weights in short runs (with 0.9999 and no warmup, ~73% of the
            average is still the initial weights after 3k updates).
        include: substrings; if given, only parameters whose name contains one
            of them are averaged. Default: every trainable parameter.
        exclude: substrings of parameter names never averaged (the
            discriminator is not part of the autoencoder).
    """

    def __init__(self, decay: float = 0.9999, update_every: int = 1,
                 include: tuple = None, exclude: tuple = ("discriminator",), warmup: bool = True):
        super().__init__()
        self.decay = decay
        self.update_every = max(int(update_every), 1)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self._steps_seen = 0
        self._last_global_step = None
        self.include = tuple(include) if include else None
        self.exclude = tuple(exclude or ())
        self.ema_state = {}
        self.backup = {}

    def state_dict(self):
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
        }

    def load_state_dict(self, state_dict):
        # Tensors are moved to the parameter's device on first use
        self.ema_state = dict(state_dict.get("ema_state", {}))
        # Checkpoints from before num_updates was saved: treat as warmed up,
        # so resuming does not reset the average towards the raw weights
        self.num_updates = int(state_dict.get("num_updates", 10**9 if self.ema_state else 0))

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        n = self.num_updates
        return min(self.decay, (1 + n) / (10 + n))

    def on_train_start(self, trainer, pl_module):
        self._last_global_step = trainer.global_step

    def _tracked(self, pl_module):
        for name, param in pl_module.named_parameters():
            if not param.requires_grad or any(s in name for s in self.exclude):
                continue
            if self.include is None or any(s in name for s in self.include):
                yield name, param

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # trainer.global_step counts optimizer steps: unchanged means this
        # batch only accumulated gradients (or its step was skipped)
        if trainer.global_step == self._last_global_step:
            return
        self._last_global_step = trainer.global_step
        self._steps_seen += 1
        if self._steps_seen % self.update_every != 0:
            return
        decay = self.current_decay()
        self.num_updates += 1
        for name, param in self._tracked(pl_module):
            ema = self.ema_state.get(name)
            if ema is None:
                self.ema_state[name] = param.detach().clone()
                continue
            if ema.device != param.device:
                ema = self.ema_state[name] = ema.to(param.device)
            ema.mul_(decay).add_(param.detach(), alpha=1 - decay)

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
            # Same step axis as the scalar metrics ("trainer/global_step")
            logger.log_image(
                key="val/reconstructions",
                images=[torch.cat([o, r], dim=2) for o, r in zip(images, recon)],
                step=trainer.global_step,
                caption=["input | reconstruction"] * len(images),
            )
        elif isinstance(logger, TensorBoardLogger):
            logger.experiment.add_images(
                "Validation/Reconstruction", torch.cat([images, recon], dim=0), trainer.global_step
            )


class SampleImages(pl.Callback):
    """Log images sampled by a diffusion model (e.g. ``LatentDiffusion``).

    Runs at the end of validation, so samples come from the EMA weights when
    the EMA callback is active. Uses a fixed seed, so the same noise is
    denoised every time and the grid shows training progress, not luck.
    Needs the model's ``first_stage`` to decode; does nothing without it.

    Args:
        num_images: images per grid (ignored when ``prompts`` is given).
        every_n_epochs: sample every N validation epochs.
        seed: noise seed.
        steps: sampling steps (default: the model's ``num_inference_steps``).
        prompts: fixed prompts for a text-conditioned model, one image each,
            so every grid compares the same prompts.
        guidance_scale: classifier-free guidance scale (default: the model's).
    """

    def __init__(self, num_images: int = 16, every_n_epochs: int = 1, seed: int = 0, steps: int = None,
                 prompts: list = None, guidance_scale: float = None):
        super().__init__()
        self.num_images = num_images
        self.every_n_epochs = max(int(every_n_epochs), 1)
        self.seed = seed
        self.steps = steps
        self.prompts = list(prompts) if prompts else None
        self.guidance_scale = guidance_scale

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.current_epoch % self.every_n_epochs != 0:
            return
        if not trainer.is_global_zero or getattr(pl_module, "first_stage", None) is None:
            return
        gen = torch.Generator().manual_seed(self.seed)
        kwargs = {}
        if self.prompts and getattr(pl_module, "conditional", False):
            kwargs = {"prompts": self.prompts, "guidance_scale": self.guidance_scale}
        num = len(self.prompts) if kwargs else self.num_images
        latents = pl_module.sample(num, generator=gen, steps=self.steps, **kwargs)
        images = pl_module.to_unit(pl_module.decode(latents)).cpu()

        logger = trainer.logger
        if isinstance(logger, WandbLogger):
            logger.log_image(key="val/samples", images=list(images), step=trainer.global_step,
                             **({"caption": self.prompts} if kwargs else {}))
        elif isinstance(logger, TensorBoardLogger):
            logger.experiment.add_images("Validation/Samples", images, trainer.global_step)


class SaveConfig(pl.Callback):
    """Store the resolved run config in checkpoints and as ``config.yaml``.

    ``main.py`` attaches this automatically, so a checkpoint alone is enough to
    rebuild its model and preprocessing for inference. It also:

    * logs the full config as the logger's hyperparameters (the W&B run config),
    * stores the logger's run id (``checkpoint["logger_version"]``) so
      ``main.py fit --resume`` continues the same W&B / TensorBoard run.

    Resolved values (including ``${env:...}``) end up in checkpoints and on the
    Hub if you push there, so never put secrets in configs.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["config"] = self.config
        if trainer.logger is not None:
            try:
                checkpoint["logger_version"] = trainer.logger.version
            except Exception:  # logger without a meaningful version
                pass

    def on_fit_start(self, trainer, pl_module):
        # trainer.log_dir broadcasts across processes, so every rank must read
        # it: reading it on rank 0 only deadlocks multi-GPU runs (rank 0 waits
        # in the broadcast, the others in their first gradient all-reduce).
        out_dir = trainer.log_dir or trainer.default_root_dir
        if not trainer.is_global_zero:
            return
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
            f.write(dump_config(self.config))
        if trainer.logger is not None:
            try:
                trainer.logger.log_hyperparams(self.config)
            except Exception as err:
                rank_zero_warn(f"could not log the run config to {type(trainer.logger).__name__}: {err}")


class WandbWatch(pl.Callback):
    """Log gradient (and optionally parameter) histograms to W&B.

    No-op unless the logger is a ``WandbLogger``.

    Args:
        log: "gradients", "parameters", "all" or None.
        log_freq: log every N optimizer steps.
        log_graph: also log the model graph.
    """

    def __init__(self, log: str = "gradients", log_freq: int = 1000, log_graph: bool = False):
        super().__init__()
        self.log_mode, self.log_freq, self.log_graph = log, log_freq, log_graph

    def on_fit_start(self, trainer, pl_module):
        if not isinstance(trainer.logger, WandbLogger):
            return
        try:
            trainer.logger.watch(pl_module, log=self.log_mode, log_freq=self.log_freq,
                                 log_graph=self.log_graph)
        except (ValueError, TypeError) as err:
            # Histograms are optional: never let a wandb API change stop training
            # (seen on Kaggle with wandb 0.28: ValueError for log="gradients").
            rank_zero_warn(f"W&B gradient histograms disabled: {err}")


class HubCheckpointUpload(pl.Callback):
    """Mirror checkpoint files to a Hugging Face Hub model repo while training.

    At the start of every ``every_n_epochs``-th epoch (and at the end of
    training), files in ``dirpath`` matching ``patterns`` that changed since
    the last upload are copied to a staging folder and uploaded in a
    background thread, so training does not wait on the network. The repo
    mirrors the local files: a checkpoint deleted locally (e.g. an older
    ``best-*``) is deleted from the repo in the same commit.

    Copying happens at points where no checkpoint is being written, so an
    upload never sees a half-written file. It needs free disk space for one
    extra copy of the uploaded checkpoints.

    Authentication: ``HF_TOKEN`` env var or ``huggingface-cli login``. There
    is deliberately no ``token`` param: configs are stored in checkpoints and
    uploaded.

    Args:
        repo_id: ``"owner/name"``. ``None`` disables the callback, so configs
            can carry it switched off (e.g. ``${env:HF_REPO_ID,null}``).
        dirpath: local checkpoint folder (same as the ModelCheckpoint dirpath).
        patterns: filename globs to upload.
        path_in_repo: folder in the repo to upload into.
        every_n_epochs: upload at most once per this many epochs.
        check_every_n_train_steps: also check for changed files every N steps
            (pair with ModelCheckpoint ``every_n_train_steps``).
        private: create the repo as private if it does not exist.
        revision: branch to push to (default: main).
        model_card: upload a README.md (with how to load/resume and the W&B
            run link) and config.yaml at the start of training.
        squash_history: after each upload, squash the repo history to a single
            commit so old checkpoint versions stop counting against storage.
    """

    def __init__(
        self,
        repo_id: str = None,
        dirpath: str = None,
        patterns: tuple = ("last.ckpt", "best-*.ckpt"),
        path_in_repo: str = "checkpoints",
        every_n_epochs: int = 1,
        check_every_n_train_steps: int = None,
        private: bool = True,
        revision: str = None,
        model_card: bool = True,
        squash_history: bool = False,
    ):
        super().__init__()
        self.repo_id = repo_id
        self.dirpath = dirpath
        self.patterns = list(patterns)
        self.path_in_repo = path_in_repo
        self.every_n_epochs = max(int(every_n_epochs), 1)
        self.check_every_n_train_steps = check_every_n_train_steps
        self.private = private
        self.revision = revision
        self.model_card = model_card
        self.squash_history = squash_history
        self.repo_url = None
        self._api = None
        self._executor = None
        self._future = None
        self._uploaded = {}

    # ---- helpers -----------------------------------------------------------
    def _active(self, trainer) -> bool:
        return bool(self.repo_id) and trainer.is_global_zero and self._api is not None

    @property
    def _staging(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(self.dirpath)), ".hub_upload_staging")

    def _snapshot(self) -> dict:
        if not os.path.isdir(self.dirpath):
            return {}
        snap = {}
        for name in sorted(os.listdir(self.dirpath)):
            path = os.path.join(self.dirpath, name)
            if os.path.isfile(path) and any(fnmatch.fnmatch(name, p) for p in self.patterns):
                st = os.stat(path)
                snap[name] = (st.st_mtime_ns, st.st_size)
        return snap

    def _collect(self):
        """Wait for the in-flight upload and record what it uploaded."""
        if self._future is None:
            return
        try:
            self._uploaded = self._future.result()
        except Exception as err:  # never crash training over an upload
            rank_zero_warn(f"Hugging Face upload to {self.repo_id} failed: {err}")
        self._future = None

    def _upload_job(self, staging: str, message: str, snap: dict) -> dict:
        self._api.upload_folder(
            repo_id=self.repo_id,
            folder_path=staging,
            path_in_repo=self.path_in_repo,
            commit_message=message,
            revision=self.revision,
            delete_patterns=self.patterns,
        )
        if self.squash_history:
            self._api.super_squash_history(repo_id=self.repo_id, branch=self.revision,
                                           commit_message=f"squash: {message}")
        return snap

    def _maybe_upload(self, message: str, wait: bool = False):
        if self._future is not None:
            if not self._future.done() and not wait:
                rank_zero_info("Hugging Face upload still running; skipping this one")
                return
            self._collect()
        snap = self._snapshot()
        if snap and snap != self._uploaded:
            shutil.rmtree(self._staging, ignore_errors=True)
            os.makedirs(self._staging)
            for name in snap:
                shutil.copy2(os.path.join(self.dirpath, name), os.path.join(self._staging, name))
            self._future = self._executor.submit(self._upload_job, self._staging, message, snap)
        if wait:
            self._collect()

    def _model_card(self, trainer, config: dict) -> str:
        name = config.get("name", self.repo_id) if config else self.repo_id
        target = (config or {}).get("model", {}).get("target", "?")
        ckpt = f"hf://{self.repo_id}/{self.path_in_repo}/last.ckpt"
        lines = [
            "---", "tags: [latent-diffusion, autoencoder, pytorch-lightning]", "---", "",
            f"# {name}", "",
            f"Checkpoints of `{target}` written by `main.py fit` and mirrored here while training.",
            f"`config.yaml` is the resolved training config; every checkpoint also embeds it.", "",
        ]
        if isinstance(trainer.logger, WandbLogger):
            try:
                lines += [f"Training curves: {trainer.logger.experiment.url}", ""]
            except Exception:
                pass
        lines += [
            "```bash",
            "# reconstruct images / encode latents with this model",
            f"python main.py infer -c configs/inference/reconstruct.yaml --set inference.checkpoint={ckpt}",
            "# resume training",
            f"python main.py fit -c config.yaml --resume {ckpt}",
            "```", "",
        ]
        return "\n".join(lines)

    # ---- hooks -------------------------------------------------------------
    def setup(self, trainer, pl_module, stage):
        if stage != "fit" or not self.repo_id or not trainer.is_global_zero:
            return
        if not self.dirpath:
            raise ValueError("HubCheckpointUpload needs `dirpath` (the ModelCheckpoint folder)")
        from huggingface_hub import HfApi

        self._api = HfApi()
        # Fail fast on auth / permission problems instead of after hours of training
        self.repo_url = str(self._api.create_repo(self.repo_id, private=self.private, exist_ok=True))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-upload")
        rank_zero_info(f"Checkpoints in {self.dirpath} will be uploaded to {self.repo_url}")

    def on_fit_start(self, trainer, pl_module):
        if not self._active(trainer):
            return
        if isinstance(trainer.logger, WandbLogger):
            try:
                trainer.logger.experiment.config.update({"hf_repo": self.repo_url}, allow_val_change=True)
            except Exception as err:
                rank_zero_warn(f"could not add the Hub link to the W&B run: {err}")
        if self.model_card:
            from huggingface_hub import CommitOperationAdd

            config = next((cb.config for cb in trainer.callbacks if isinstance(cb, SaveConfig)), None)
            ops = [CommitOperationAdd("README.md", self._model_card(trainer, config).encode())]
            if config is not None:
                ops.append(CommitOperationAdd("config.yaml", dump_config(config).encode()))
            self._future = self._executor.submit(
                lambda: (self._api.create_commit(repo_id=self.repo_id, operations=ops,
                                                 commit_message="model card and config",
                                                 revision=self.revision), self._uploaded)[1]
            )

    def on_train_epoch_start(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if self._active(trainer) and epoch > 0 and epoch % self.every_n_epochs == 0:
            self._maybe_upload(f"checkpoints after epoch {epoch - 1}")

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        n = self.check_every_n_train_steps
        if self._active(trainer) and n and batch_idx > 0 and trainer.global_step % n == 0:
            self._maybe_upload(f"checkpoints at step {trainer.global_step}")

    def on_fit_end(self, trainer, pl_module):
        if self._active(trainer):
            self._maybe_upload(f"final checkpoints (epoch {trainer.current_epoch})", wait=True)

    def on_exception(self, trainer, pl_module, exception):
        if self._active(trainer):
            rank_zero_info("training stopped by an exception; uploading the latest checkpoints")
            self._maybe_upload("checkpoints at interruption", wait=True)

    def teardown(self, trainer, pl_module, stage):
        if self._executor is not None:
            self._collect()
            self._executor.shutdown(wait=True)
            self._executor = None
            shutil.rmtree(self._staging, ignore_errors=True)
