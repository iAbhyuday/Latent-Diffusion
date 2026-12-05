import torch
from torch import nn
from .resblock import ResBlock
from .attention import AttnBlock
# from .attention import LinearAttention as AttnBlock

class Encoder(nn.Module):
    """
    Encoder Module
    Parameters:
        resolution (`int`): Input resolution. Default is 224
        in_channels (`int`): Number of input channels
        out_channels (`int`): Number of output channels
        num_resblocks (`int`): Number of ResNet Blocks
        ch_factor (`int`): initial channnel factor. Default is 64
        ch_mult (`List[int]`): List of channel multipliers
        attn_resolution `List[int]`:
            list of resolutions from which to start applying attention
    """
    def __init__(
            self,
            resolution=224,
            in_channels=3,
            out_channels=256,
            num_resblocks=3,
            attn_resolutions=[28, 56, 112],
            ch_factor=64,
            ch_mult=[1, 2, 4, 8]
    ):
        super(Encoder, self).__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_resblock = num_resblocks
        self.ch_factor = ch_factor
        self.ch_mult = ch_mult
        self.attn_resolution = attn_resolutions
        current_resolution = self.resolution
        self.in_conv = nn.Conv2d(
            in_channels, self.ch_factor, kernel_size=3, padding=1)
        in_ch_mult = (1,) + tuple(ch_mult)
        self.layers = nn.ModuleDict()
        for i, _ in enumerate(self.ch_mult):
            down_block = nn.ModuleDict()
            block = nn.ModuleDict()
            block_in = ch_factor*in_ch_mult[i]
            block_out = ch_factor*self.ch_mult[i]
            for j in range(self.num_resblock):
                block.add_module(
                    f"resblock_{i}_{j}", ResBlock(block_in, block_out))
                block_in = block_out
            down_block.add_module(f"resblock_{i}", block)
            if current_resolution in self.attn_resolution:
                # One attention block per ResBlock (as in the decoder)
                down_block.add_module(f"attnblock_{i}", nn.ModuleList(
                    AttnBlock(block_out) for _ in range(self.num_resblock)))

            if i != len(self.ch_mult)-1:
                down_block.add_module(
                    "downblock", ResBlock(block_out, mode="Down"))
                current_resolution = current_resolution//2
            self.layers.add_module(f"DownBlock_{i}", down_block)

        mid = nn.ModuleDict()
        mid.add_module("mid_resblock1", ResBlock(block_in))
        mid.add_module("mid_attn", AttnBlock(block_in))
        mid.add_module("mid_resblock2", ResBlock(block_in))
        self.layers.add_module("MidBlock", mid)
        self.layers.add_module("OutNorm",
                               nn.GroupNorm(num_channels=block_out,
                                            num_groups=block_out//32))
        self.layers.add_module(
                "OutConv",
                nn.Conv2d(block_out, out_channels, kernel_size=3, padding=1))

    def forward(self, x: torch.Tensor):
        """
        The [`Encoder`] forward method
        Args:
            x (`Tensor`): Input Tesnsor of shape [B, C, H, W]
        Returns:
            [`Tensor`]:
                Encoder output
        """
        try:
            assert self.resolution == x.shape[-1]
        except AssertionError:
            print(
                f"""
                Expected resolution : {self.resolution}, got {x.shape[-1]}.
                Check module resolution.""")

        h = self.in_conv(x)
        for i, _ in enumerate(self.ch_mult):
            for j in range(self.num_resblock):
                h = self.layers[f"DownBlock_{i}"][f"resblock_{i}"][f"resblock_{i}_{j}"](h)

                if f"attnblock_{i}" in self.layers[f"DownBlock_{i}"].keys():
                    _, h = self.layers[f"DownBlock_{i}"][f"attnblock_{i}"][j](h)

            if "downblock" in self.layers[f"DownBlock_{i}"].keys():
                h = self.layers[f"DownBlock_{i}"]["downblock"](h)

        h = self.layers["MidBlock"]["mid_resblock1"](h)
        _, h = self.layers["MidBlock"]["mid_attn"](h)
        h = self.layers["MidBlock"]["mid_resblock2"](h)
        h = self.layers["OutNorm"](h)
        h = nn.functional.silu(h)
        h = self.layers["OutConv"](h)
        return h
