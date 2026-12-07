"""Sample-quality metrics for the ``evaluate`` inference task.

* FID (Fréchet Inception Distance): realism, generated vs real images.
  torchmetrics' implementation (Inception weights via torch-fidelity,
  downloaded on first use). Lower is better. It depends on the number of
  images and the reference set, so only compare FIDs computed with the same
  ``num_images`` and the same real images.
* `TextImageScore`: prompt match, the cosine similarity between a
  SigLIP / CLIP image embedding and the prompt's text embedding. Higher is
  better; the score of the real images with their own captions is the
  reference to compare against.
"""
import torch
import torch.nn.functional as F
from torch import nn


def build_fid(feature: int = 2048, device="cpu"):
    """torchmetrics FID that takes float images in [0, 1].

    Kept on the CPU on Apple MPS, which has no float64 (FID accumulates its
    statistics in float64).
    """
    from torchmetrics.image.fid import FrechetInceptionDistance

    device = torch.device(device)
    if device.type == "mps":
        device = torch.device("cpu")
    return FrechetInceptionDistance(feature=feature, normalize=True).to(device)


def _features(out):
    """``get_*_features`` return a tensor (transformers 4) or a model output
    whose ``pooler_output`` holds the projected embedding (transformers 5)."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class TextImageScore(nn.Module):
    """Cosine similarity of image and text embeddings from a SigLIP or CLIP model.

    Args:
        version: Hugging Face model id or local path (downloaded on first use).
            The default is the SigLIP the faces LDM is conditioned on: a
            model scored with its own text encoder can match it better than
            the image warrants, so for a stricter check use a different one
            (e.g. ``openai/clip-vit-base-patch32``).
    """

    def __init__(self, version: str = "google/siglip-base-patch16-224"):
        super().__init__()
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(version).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        processor = AutoProcessor.from_pretrained(version)
        self.tokenizer = processor.tokenizer
        image_processor = processor.image_processor
        size = image_processor.size
        self.image_size = int(size.get("height") or size.get("shortest_edge"))
        self.register_buffer("mean", torch.tensor(image_processor.image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(image_processor.image_std).view(1, 3, 1, 1), persistent=False)
        # SigLIP is trained with every prompt padded to 64 tokens and no attention mask
        self.siglip = self.model.config.model_type == "siglip"
        text_cfg = self.model.config.text_config
        self.max_length = min(int(text_cfg.max_position_embeddings), 77)

    @torch.no_grad()
    def forward(self, images, texts):
        """``images``: float [B, 3, H, W] in [0, 1]; ``texts``: B strings -> [B] scores."""
        device = self.mean.device
        pixels = F.interpolate(images.float().to(device), size=(self.image_size, self.image_size),
                               mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        pixels = (pixels - self.mean) / self.std
        tokens = self.tokenizer(list(texts), padding="max_length" if self.siglip else True,
                                max_length=self.max_length, truncation=True, return_tensors="pt")
        text_kwargs = {"input_ids": tokens.input_ids.to(device)}
        if not self.siglip and "attention_mask" in tokens:
            text_kwargs["attention_mask"] = tokens.attention_mask.to(device)
        image_emb = _features(self.model.get_image_features(pixel_values=pixels))
        text_emb = _features(self.model.get_text_features(**text_kwargs))
        return F.cosine_similarity(image_emb.float(), text_emb.float(), dim=-1)
