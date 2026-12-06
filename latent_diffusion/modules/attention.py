import torch
from torch import nn
from torch.nn.functional import softmax
from einops import rearrange

class AttnBlock(nn.Module):
    """
    Attention Block

    Parameters:
        in_channels (`int`):Number fo input channels
    """
    def __init__(self, in_channels):
        super(AttnBlock, self).__init__()
        self.in_channels = in_channels
        self.qkv = nn.Conv2d(in_channels, 3*in_channels, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=32,
                                 num_channels=in_channels,
                                 eps=1e-6,
                                 affine=True)
        self.proj_out = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=1
        )

    def forward(self, x: torch.Tensor):
        """
        The [`AttnBlock`] forward method.
        """
        b, c, h, w = x.shape
        # pre-norm
        h_ = self.norm(x)
        # (b, 3c, h, w) -> (b, h*w, 3c): one token per pixel
        qkv = rearrange(self.qkv(h_), "b c h w -> b (h w) c")
        q, k, v = qkv.chunk(3, -1)
        scale = c**-0.5
        attn_score = softmax((q@k.permute((0, 2, 1)))*scale, dim=-1)
        # (b, h*w, c) -> (b, c, h, w). rearrange returns a channels-last *view*;
        # make it contiguous so proj_out's weight gradient has the standard
        # layout DDP's gradient buckets expect (otherwise DDP re-lays it out
        # every step: "Grad strides do not match bucket view strides").
        attn = rearrange(attn_score@v, "b (h w) c -> b c h w", h=h, w=w).contiguous()
        attn = self.proj_out(attn)
        return attn_score, x + attn
