"""LR schedule factories usable from configs.

Models build schedulers through ``call_with_supported_kwargs``, which passes
``optimizer`` and, when the target accepts it, ``total_steps`` (the number of
optimizer steps in the run). So a config can name either a torch scheduler
with fixed params or one of these factories::

    scheduler:
      target: latent_diffusion.lr_schedulers.warmup_cosine
      params: {warmup: 0.1, min_lr: 1e-7}
"""
import math

from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine(optimizer, total_steps: int, warmup: float = 0.0, min_lr: float = 0.0):
    """Linear warmup, then cosine decay from each group's lr to ``min_lr``.

    Args:
        total_steps: optimizer steps in the whole run (filled in by the model).
        warmup: warmup length, as a fraction of ``total_steps`` if < 1,
            otherwise as a number of steps.
        min_lr: final learning rate.
    """
    total_steps = max(int(total_steps), 1)
    warmup_steps = int(warmup * total_steps) if warmup < 1 else int(warmup)
    warmup_steps = min(warmup_steps, total_steps - 1)

    def make_lambda(base_lr: float):
        floor = min_lr / base_lr if base_lr > 0 else 0.0

        def fn(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        return fn

    return LambdaLR(optimizer, [make_lambda(g["lr"]) for g in optimizer.param_groups])
