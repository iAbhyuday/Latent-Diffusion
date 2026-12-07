"""Datasets referenced from configs.

Every dataset returns ``(sample, index)`` pairs. Training ignores the second
item; inference uses ``dataset.names[index]`` to name its outputs.
torchvision datasets (e.g. ``torchvision.datasets.CIFAR10``) can be used
directly as well.
"""
import glob
import json
import os
import random
from collections import defaultdict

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
        names_file: text file with one image name per line (the file path
            relative to ``root``, without extension, e.g. ``123``); only those
            images are kept. Splits one folder into train/val.
        draft_size: decode JPEGs at reduced size when they are at least this
            large (PIL draft mode: 2x/4x/8x downscaling inside the decoder).
            Much faster for large photos that are resized down anyway; set it
            to the training resolution or a bit above.
    """

    def __init__(self, root: str, transform=None, recursive: bool = False,
                 max_images: int = None, names_file: str = None, draft_size: int = None):
        pattern = os.path.join(root, "**", "*") if recursive else os.path.join(root, "*")
        self.files = sorted(
            f for f in glob.glob(pattern, recursive=recursive)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )
        if names_file is not None:
            with open(names_file, encoding="utf-8") as f:
                wanted = {line.strip() for line in f if line.strip()}
            self.files = [f for f in self.files if os.path.splitext(os.path.relpath(f, root))[0] in wanted]
            missing = len(wanted) - len(self.files)
            if missing > 0:
                print(f"ImageFolder: {missing} names in {names_file!r} have no image in {root!r}")
        if max_images is not None:
            self.files = self.files[:max_images]
        if not self.files:
            raise FileNotFoundError(f"no images found in {root!r}")
        self.root = root
        self.transform = transform
        self.draft_size = draft_size
        self.names = [os.path.splitext(os.path.relpath(f, root))[0] for f in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as img:
            if self.draft_size:
                img.draft("RGB", (self.draft_size, self.draft_size))   # no-op for non-JPEGs
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, index


def caption_lookup(captions_file: str):
    """Read a caption file; returns ``lookup(image_stem) -> [captions] or None``.

    Formats: COCO captions JSON (``captions_train2017.json``, stems are image
    ids) or a plain mapping ``{"<image name>": ["caption", ...]}`` (e.g.
    written by ``scripts/prepare_faces_captions.py``), matched as a string.
    """
    with open(captions_file, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "annotations" in data:      # COCO
        by_id = defaultdict(list)
        for ann in sorted(data["annotations"], key=lambda a: a["id"]):
            by_id[ann["image_id"]].append(ann["caption"].strip())

        def lookup(stem):
            return by_id.get(int(stem)) if stem.isdigit() else None
    elif isinstance(data, dict):                                # {name: [captions]}
        by_name = {str(k): [c] if isinstance(c, str) else list(c) for k, c in data.items()}

        def lookup(stem):
            return by_name.get(stem)
    else:
        raise ValueError(f"{captions_file!r}: expected COCO captions JSON or a {{name: [captions]}} mapping")
    return lookup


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


class CaptionedLatents(LatentShards):
    """Latent shards paired with captions, for text-conditioned diffusion.

    Shard names are the image file stems the ``encode`` task saw
    (``000000391895``, or ``000000391895__flip`` for mirrored copies; flipped
    copies get the original's captions).

    Two caption file formats:
    - COCO captions JSON (``captions_train2017.json``): names are COCO image
      ids, each with about 5 captions.
    - A plain mapping ``{"<image name>": ["caption", ...]}``, matched by name
      as a string (e.g. written by ``scripts/prepare_faces_captions.py``).

    Args:
        root: folder of latent shards.
        captions_file: caption file in one of the formats above.
        random_caption: pick a random caption per access (training);
            False always returns the first one (deterministic validation).
    """

    def __init__(self, root: str, captions_file: str, random_caption: bool = True):
        super().__init__(root)
        lookup = caption_lookup(captions_file)
        keep, self.captions = [], []
        for i, name in enumerate(self.names):
            stem = os.path.basename(name).removesuffix(FLIP_SUFFIX)
            caps = lookup(stem)
            if caps:
                keep.append(i)
                self.captions.append(caps)
        if not keep:
            raise ValueError(f"no latents in {root!r} match an image id in {captions_file!r}")
        if len(keep) < len(self.names):
            print(f"CaptionedLatents: {len(self.names) - len(keep)} latents without captions skipped")
        self.latents = self.latents[keep]
        self.names = [self.names[i] for i in keep]
        self.random_caption = random_caption

    def __getitem__(self, index):
        caps = self.captions[index]
        caption = random.choice(caps) if self.random_caption else caps[0]
        return self.latents[index].float(), caption


class RandomImages(Dataset):
    """Random images (or latents), for smoke tests that should not download anything.

    Args:
        captions: optional strings; when given, items are ``(image, caption)``
            with captions assigned in turn (for text-conditioning smoke tests).
    """

    def __init__(self, num_images: int = 32, resolution: int = 32, channels: int = 3,
                 value_range: tuple = (-1.0, 1.0), seed: int = 0, captions: list = None):
        gen = torch.Generator().manual_seed(seed)
        low, high = value_range
        self.images = torch.rand(num_images, channels, resolution, resolution, generator=gen)
        self.images = self.images * (high - low) + low
        self.names = [f"random_{i:05d}" for i in range(num_images)]
        self.captions = list(captions) if captions else None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.captions:
            return self.images[index], self.captions[index % len(self.captions)]
        return self.images[index], index
