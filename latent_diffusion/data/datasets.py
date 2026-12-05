"""Datasets referenced from configs.

Every dataset returns ``(sample, index)`` pairs. Training ignores the second
item; inference uses ``dataset.names[index]`` to name its outputs.
torchvision datasets (e.g. ``torchvision.datasets.CIFAR10``) can be used
directly as well.
"""
import glob
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
# Name suffix the encode task gives latents of horizontally flipped images
FLIP_SUFFIX = "__flip"


class ImageFolder(Dataset):
    """All images in a folder (no class subfolders needed), sorted by path.

    Args:
        root: folder to read.
        transform: callable applied to each PIL image.
        recursive: also read images in subfolders.
        max_images: keep only the first N images (handy for quick runs).
    """

    def __init__(self, root: str, transform=None, recursive: bool = False,
                 max_images: int = None):
        pattern = os.path.join(root, "**", "*") if recursive else os.path.join(root, "*")
        self.files = sorted(
            f for f in glob.glob(pattern, recursive=recursive)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )
        if max_images is not None:
            self.files = self.files[:max_images]
        if not self.files:
            raise FileNotFoundError(f"no images found in {root!r}")
        self.root = root
        self.transform = transform
        self.names = [os.path.splitext(os.path.relpath(f, root))[0] for f in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, index


class LatentShards(Dataset):
    """Latents written by the ``encode`` inference task.

    Reads every ``*.pt`` shard in ``root``; each holds
    ``{"latents": Tensor[N, C, h, w], "names": [str] * N}``.
    """

    def __init__(self, root: str):
        shards = sorted(glob.glob(os.path.join(root, "*.pt")))
        if not shards:
            raise FileNotFoundError(f"no latent shards (*.pt) found in {root!r}")
        latents, self.names = [], []
        for path in shards:
            shard = torch.load(path, map_location="cpu")
            latents.append(shard["latents"])
            self.names.extend(shard["names"])
        self.latents = torch.cat(latents)

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, index):
        return self.latents[index].float(), index


class RandomImages(Dataset):
    """Random images, for smoke tests that should not download anything."""

    def __init__(self, num_images: int = 32, resolution: int = 32, channels: int = 3,
                 value_range: tuple = (-1.0, 1.0), seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        low, high = value_range
        self.images = torch.rand(num_images, channels, resolution, resolution, generator=gen)
        self.images = self.images * (high - low) + low
        self.names = [f"random_{i:05d}" for i in range(num_images)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], index
