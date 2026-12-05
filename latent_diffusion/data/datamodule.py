"""Generic, config-driven LightningDataModule."""
from typing import Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

from latent_diffusion.config import instantiate_from_config

_TRANSFORM_KEYS = ("transform", "target_transform")


def build_transform(spec):
    """Build a transform from config.

    ``spec`` is ``None``, a single ``{target, params}`` mapping, or a list of
    them (composed in order).
    """
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        return Compose([build_transform(s) for s in spec])
    return instantiate_from_config(spec)


def build_dataset(config: dict, **overrides):
    """Instantiate a dataset config, building any ``transform`` specs first."""
    params = dict(config.get("params") or {})
    params.update(overrides)
    for key in _TRANSFORM_KEYS:
        if key in params:
            params[key] = build_transform(params[key])
    return instantiate_from_config({"target": config["target"], "params": params})


class DataModule(pl.LightningDataModule):
    """Builds train/validation/test datasets from configs.

    Args:
        train, validation, test: dataset configs (``{target, params}``).
            ``params.transform`` may be a list of transform configs.
        batch_size: training batch size.
        val_batch_size: validation/test batch size (defaults to batch_size).
        num_workers, pin_memory, persistent_workers, prefetch_factor:
            passed to every DataLoader.
        drop_last: drop the last incomplete training batch.
    """

    def __init__(
        self,
        train: Optional[dict] = None,
        validation: Optional[dict] = None,
        test: Optional[dict] = None,
        batch_size: int = 32,
        val_batch_size: Optional[int] = None,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        prefetch_factor: Optional[int] = 2,
        drop_last: bool = True,
    ):
        super().__init__()
        self.configs = {"train": train, "validation": validation, "test": test}
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size or batch_size
        self.loader_kwargs = {"num_workers": num_workers, "pin_memory": pin_memory}
        if num_workers > 0:
            self.loader_kwargs["persistent_workers"] = persistent_workers
            self.loader_kwargs["prefetch_factor"] = prefetch_factor
        self.drop_last = drop_last
        self.datasets = {}

    def setup(self, stage=None):
        for split, cfg in self.configs.items():
            if cfg is not None and split not in self.datasets:
                self.datasets[split] = build_dataset(cfg)

    def _loader(self, split, batch_size, shuffle, drop_last):
        if split not in self.datasets:
            return None
        return DataLoader(self.datasets[split], batch_size=batch_size, shuffle=shuffle,
                          drop_last=drop_last, **self.loader_kwargs)

    def train_dataloader(self):
        return self._loader("train", self.batch_size, True, self.drop_last)

    def val_dataloader(self):
        return self._loader("validation", self.val_batch_size, False, False)

    def test_dataloader(self):
        return self._loader("test", self.val_batch_size, False, False)
