import torch
from torch import nn, einsum
from torch.nn.functional import one_hot
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Vector quantizer module.
    Parameters:
        codebook_size (int): number of codebook vectors
        embed_dim (int): dimensions codebook vectors
        commit_cost (float): commit cost (beta) for commitment loss term.
    """

    def __init__(
        self,
        codebook_size: int = 512,
        embed_dim: int = 256,
        commit_cost: float = 0.25,
    ):
        super(VectorQuantizer, self).__init__()
        self.embed_dim = embed_dim
        self.codebook_size = codebook_size
        self.codebook = nn.Embedding(codebook_size, embed_dim)
        self.codebook.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)
        self.commit_cost = commit_cost

    def forward(self, z: torch.Tensor):
        """
        The [`Quantizer`] forward method.

        Args:
            z (`torch.Tensor`):
                Latent embedding from encoder of shape [N, C, H, W]
        Returns:
            `tuple`:
                quantized_code, commitment_loss, codebook_loss,
                codebook_indices
        """
        b, c, h, w = z.shape
        z = z.permute(0, 2, 3, 1).contiguous()
        # (N, d)
        flat_z = z.view(-1, self.embed_dim)
        # (N, n)
        dist = (
            (flat_z**2).sum(1, keepdim=True)          # (N, 1)
            + (self.codebook.weight**2).sum(1)        # (n,)
            - 2 * (flat_z @ self.codebook.weight.T)   # (N, n)
        )
        # (N, )
        encoding = torch.argmin(dist, dim=1).unsqueeze(1)
        # (N, n)
        idx = torch.zeros(encoding.shape[0], self.codebook_size, device=z.device)
        idx.scatter_(1, encoding, 1)
        #  (N, n) * (n, d) -> (N, d)
        code = idx @ self.codebook.weight
        # (b, c, h, w)
        code = code.view(z.shape)
        codebook_loss = nn.MSELoss()(code, z.detach())
        commitment_loss = self.commit_cost * nn.MSELoss()(z, code.detach())
        # straight-through estimator (dc/dz)
        code = z + (code - z).detach()

        e_mean = torch.mean(idx, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))
        code = code.permute(0, 3, 1, 2).contiguous()
        return code, commitment_loss, codebook_loss,  perplexity


class EMAQuantizer(nn.Module):
    """
    Exponential Moving Average Vector Quantizer.
    
    Uses EMA to update codebook embeddings instead of gradient descent,
    which often leads to better codebook utilization.
    
    Parameters:
        codebook_size (int): Number of codebook vectors.
        embed_dim (int): Dimension of codebook vectors.
        commit_cost (float): Commitment loss weight (beta).
        decay (float): EMA decay rate for codebook updates.
        eps (float): Small constant for numerical stability.
        dead_code_threshold (float): a code whose EMA usage count falls below
            this is re-seeded from a random encoder output of the current
            batch (0 disables). Usage counts start at 1 and decay by
            ``decay`` per step while unused, so 1e-3 restarts a code after
            ~700 unused steps at decay 0.99.
    """
    def __init__(
        self,
        codebook_size: int = 512,
        embed_dim: int = 256,
        commit_cost: float = 0.25,
        decay: float = 0.99,
        eps: float = 1e-5,
        dead_code_threshold: float = 1e-3,
    ):
        super(EMAQuantizer, self).__init__()
        self.embed_dim = embed_dim
        self.codebook_size = codebook_size
        self.commit_cost = commit_cost
        self.decay = decay
        self.eps = eps
        self.dead_code_threshold = dead_code_threshold

        codebook = torch.empty(codebook_size, embed_dim).uniform_(
            -1.0 / codebook_size, 1.0 / codebook_size
        )
        self.register_buffer("codebook", codebook)
        # EMA statistics start consistent with the codebook (codebook == e_i / n_i):
        # with n_i = 0, the first update divided unused codes by ~eps and they exploded.
        self.register_buffer("n_i", torch.ones(codebook_size))
        self.register_buffer("e_i", codebook.clone())

    def forward(self, z):
        # (B, C, H, W) -> (B*H*W, C): one vector per spatial position
        z_last = z.permute(0, 2, 3, 1).contiguous()
        shape = z_last.shape

        # Distances, assignments and EMA statistics in fp32, even under autocast
        with torch.autocast(device_type=z.device.type, enabled=False):
            flat_z = z_last.view(-1, self.embed_dim).float()   # (N, d)
            dist = (
                flat_z.pow(2).sum(1, keepdim=True)
                + self.codebook.pow(2).sum(1)
                - 2 * flat_z @ self.codebook.T
            )
            encoding = torch.argmin(dist, dim=1)
            idx = F.one_hot(encoding, num_classes=self.codebook_size).float()
            code = (idx @ self.codebook).view(shape)

            if self.training:
                with torch.no_grad():
                    self.n_i.mul_(self.decay).add_(idx.sum(0), alpha=1 - self.decay)
                    self.e_i.mul_(self.decay).add_(idx.T @ flat_z, alpha=1 - self.decay)
                    # Laplace smoothing keeps every count > 0
                    n = self.n_i.sum()
                    smoothed = (self.n_i + self.eps) / (n + self.codebook_size * self.eps) * n
                    self.codebook.copy_(self.e_i / smoothed.unsqueeze(1))
                    self._restart_dead_codes(flat_z)

            avg_probs = idx.mean(0)
            perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        code = code.to(z_last.dtype)
        commitment_loss = self.commit_cost * F.mse_loss(z_last, code.detach())
        # straight-through estimator
        code = z_last + (code - z_last).detach()
        return code.permute(0, 3, 1, 2).contiguous(), commitment_loss, None, perplexity

    @torch.no_grad()
    def _restart_dead_codes(self, flat_z):
        if not self.dead_code_threshold:
            return
        dead = self.n_i < self.dead_code_threshold
        num_dead = int(dead.sum())
        if num_dead == 0:
            return
        picks = torch.randint(0, flat_z.shape[0], (num_dead,), device=flat_z.device)
        self.codebook[dead] = flat_z[picks]
        self.e_i[dead] = flat_z[picks]
        self.n_i[dead] = 1.0


class GumbelQuantizer(nn.Module):
    """
    Gumbel-Softmax Vector Quantizer.
    
    Uses the Gumbel-Softmax trick for differentiable discrete sampling,
    allowing end-to-end training without straight-through estimator.
    
    Parameters:
        codebook_size (int): Number of codebook vectors.
        embed_dim (int): Dimension of codebook vectors.
        tau (float): Temperature for Gumbel-Softmax (lower = harder).
        kld_scale (float): Scale factor for KL divergence regularization.
    """

    def __init__(
        self,
        codebook_size: int = 512,
        embed_dim: int = 32,
        tau: float = 1.0,
        kld_scale: float = 5e-4,
    ):
        super(GumbelQuantizer, self).__init__()
        self.codebook_size = codebook_size
        self.embed_dim = embed_dim
        self.tau = tau
        self.kld_scale = kld_scale
        self.proj = nn.Conv2d(embed_dim, codebook_size, 1)
        self.codebook = nn.Embedding(codebook_size, embed_dim)

    def forward(self, z):
        logits = self.proj(z)
        hard = False if self.training else True
        soft_logits = F.gumbel_softmax(logits, tau=self.tau, hard=hard, dim=1)
        code = einsum("b n h w, n d -> b d h w", soft_logits, self.codebook.weight)
        qy = nn.functional.softmax(logits, dim=1)
        loss = self.kld_scale * torch.sum(qy * torch.log(qy * self.codebook_size + 1e-10), dim=1).mean()

        # Codebook usage perplexity (a scalar, like the other quantizers return)
        assignments = F.one_hot(logits.argmax(1), self.codebook_size).float()
        avg_probs = assignments.flatten(0, 2).mean(0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        return code, loss, None, perplexity



def build_quantizer(config: dict) -> nn.Module:
    """
    Factory function to build a quantizer from config.
    
    Args:
        config: Dictionary with 'type' and 'params' keys.
                'type' can be 'ema', 'gumbel', or 'vanilla'.
    
    Returns:
        A quantizer module instance.
    """
    if config["type"] == "ema":
        return EMAQuantizer(**config["params"])
    elif config["type"] == "gumbel":
        return GumbelQuantizer(**config["params"])
    else:
        return VectorQuantizer(**config["params"])
