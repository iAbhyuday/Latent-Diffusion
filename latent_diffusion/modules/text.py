"""Frozen text encoders for caption-conditioned latent diffusion.

Interface: ``encoder(list_of_strings) -> Tensor[B, max_length, embed_dim]``,
plus ``embed_dim`` and ``max_length`` attributes. The empty string ``""`` is
the null prompt used for classifier-free guidance.
"""
import hashlib

import torch
from torch import nn


class FrozenCLIPTextEncoder(nn.Module):
    """CLIP text transformer (Hugging Face ``transformers``), frozen.

    Returns the last hidden state for every token position, as in Latent /
    Stable Diffusion: a U-Net cross-attends to all 77 token embeddings.

    Args:
        version: Hugging Face model id or local path. The default (ViT-L/14,
            768-dim) is what Stable Diffusion 1.x uses; the first use
            downloads it (~1.7 GB, cached).
        max_length: tokens per prompt (CLIP's context length is 77).
    """

    def __init__(self, version: str = "openai/clip-vit-large-patch14", max_length: int = 77):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer

        self.tokenizer = CLIPTokenizer.from_pretrained(version)
        self.transformer = CLIPTextModel.from_pretrained(version).eval()
        for p in self.transformer.parameters():
            p.requires_grad = False
        self.max_length = max_length
        self.embed_dim = self.transformer.config.hidden_size

    @torch.no_grad()
    def forward(self, prompts):
        tokens = self.tokenizer(list(prompts), padding="max_length", max_length=self.max_length,
                                truncation=True, return_tensors="pt")
        device = next(self.transformer.parameters()).device
        return self.transformer(input_ids=tokens.input_ids.to(device)).last_hidden_state


class FrozenSiglipTextEncoder(nn.Module):
    """SigLIP text transformer (Hugging Face ``transformers``), frozen.

    Same interface as `FrozenCLIPTextEncoder`: the U-Net cross-attends to the
    last hidden state of every token position. SigLIP is trained with every
    prompt padded to its full 64 tokens, so prompts are always padded to
    ``max_length`` (shorter padding gives off-distribution embeddings).

    Args:
        version: Hugging Face model id or local path; base (768-dim) by
            default. Downloaded on first use and cached.
        max_length: tokens per prompt; keep SigLIP's 64.
    """

    def __init__(self, version: str = "google/siglip-base-patch16-224", max_length: int = 64):
        super().__init__()
        from transformers import AutoTokenizer, SiglipTextModel

        self.tokenizer = AutoTokenizer.from_pretrained(version)
        self.transformer = SiglipTextModel.from_pretrained(version).eval()
        for p in self.transformer.parameters():
            p.requires_grad = False
        self.max_length = max_length
        self.embed_dim = self.transformer.config.hidden_size

    @torch.no_grad()
    def forward(self, prompts):
        tokens = self.tokenizer(list(prompts), padding="max_length", max_length=self.max_length,
                                truncation=True, return_tensors="pt")
        device = next(self.transformer.parameters()).device
        return self.transformer(input_ids=tokens.input_ids.to(device)).last_hidden_state


class ToyTextEncoder(nn.Module):
    """Deterministic stand-in for CLIP: no download, for debug runs and tests.

    Each word maps to a fixed pseudo-random vector derived from its hash, so
    equal prompts give equal embeddings and different prompts differ. It
    carries no meaning; use it only to exercise the conditioning code path.
    """

    def __init__(self, embed_dim: int = 32, max_length: int = 8):
        super().__init__()
        self.embed_dim, self.max_length = embed_dim, max_length
        self.register_buffer("_device_anchor", torch.zeros(()), persistent=False)

    def _word_vector(self, word: str) -> torch.Tensor:
        seed = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
        return torch.randn(self.embed_dim, generator=torch.Generator().manual_seed(seed))

    @torch.no_grad()
    def forward(self, prompts):
        out = torch.zeros(len(prompts), self.max_length, self.embed_dim)
        for i, prompt in enumerate(prompts):
            for j, word in enumerate(prompt.lower().split()[: self.max_length]):
                out[i, j] = self._word_vector(word)
        return out.to(self._device_anchor.device)
