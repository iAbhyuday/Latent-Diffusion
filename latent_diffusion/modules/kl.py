import torch
from torch import nn


def clamp_keep_grad(x, min_value: float, max_value: float):
    """Clamp in the forward pass, but pass the gradient straight through.

    A plain `torch.clamp` has zero gradient outside its range: once a value
    crosses the bound, no loss can pull it back, and the unconstrained raw
    value can drift arbitrarily far (a KL-VAE run on Kaggle ended with raw
    log-variances of 160). With the gradient passed through, the KL term's
    push towards the prior keeps acting on out-of-range values and brings
    them back.
    """
    return x + (x.clamp(min_value, max_value) - x).detach()


class KLBottleNeck(nn.Module):
    """
    KL Divergence Bottleneck for Variational Autoencoders.

    Projects input to mean and log-variance, then samples using the
    reparameterization trick. Returns the sampled latent, KL divergence,
    and summary statistics.

    The posterior statistics (sampling, KL) are computed in fp32: under fp16
    autocast, `mean + std * noise` and `exp(logvar)` overflow (> 65504) long
    before the values are meaningless.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels (latent dimension).
        logvar_min, logvar_max: range of the posterior log-variance. The
            default upper bound (std <= e^2 ~ 7.4) is far above anything a
            useful posterior needs (the prior has std 1), so it only guards
            against runaway values; see `clamp_keep_grad`.
    """
    def __init__(self, in_channels: int, out_channels: int,
                 logvar_min: float = -30.0, logvar_max: float = 4.0):
        super(KLBottleNeck, self).__init__()
        self.conv = nn.Conv2d(in_channels, 2 * out_channels, kernel_size=1)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)

    def moments(self, x):
        """Posterior mean and (bounded) log-variance, in fp32."""
        mean, logvar = self.conv(x).float().chunk(2, 1)
        return mean, clamp_keep_grad(logvar, self.logvar_min, self.logvar_max)

    @staticmethod
    def kl_divergence(mean, logvar):
        """KL(N(mean, exp(logvar)) || N(0, 1)), summed per sample."""
        return 0.5 * torch.sum(mean.pow(2) + logvar.exp() - 1.0 - logvar, dim=[1, 2, 3])

    def forward(self, x):
        mean, logvar = self.moments(x)
        std = torch.exp(0.5 * logvar)
        z = self.sample(mean, std)
        return z, self.kl_divergence(mean, logvar), mean.mean(), std.mean()

    def sample(self, mean, std):
        return mean + std * torch.randn_like(mean)
