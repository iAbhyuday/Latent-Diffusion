"""Model, loss and training-loop correctness (CPU, tiny models)."""
import copy
import os

import pytest
import pytorch_lightning as pl
import torch

from latent_diffusion.config import load_config, instantiate_from_config
from latent_diffusion.modules import Encoder, NLayerDiscriminator
from latent_diffusion.modules.quantizer import EMAQuantizer, GumbelQuantizer, VectorQuantizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- quantizers -------------------------------------------------------------
def _codebook_inputs(q):
    idx = torch.randint(0, q.codebook_size, (2, 5, 5))
    book = q.codebook if isinstance(q.codebook, torch.Tensor) else q.codebook.weight
    return book[idx].permute(0, 3, 1, 2).contiguous().detach()


@pytest.mark.parametrize("cls", [EMAQuantizer, VectorQuantizer])
def test_quantizer_maps_each_position_to_its_code(cls):
    torch.manual_seed(0)
    q = cls(codebook_size=4, embed_dim=3).eval()
    book = torch.tensor([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [1., 1, 1]])
    if cls is EMAQuantizer:
        q.codebook.copy_(book)
    else:
        q.codebook.weight.data.copy_(book)
    z = _codebook_inputs(q)          # every position's channel vector IS a code
    code = q(z)[0]
    assert code.shape == z.shape
    assert torch.allclose(code, z)


def test_ema_codebook_stays_bounded_and_restarts_dead_codes():
    torch.manual_seed(0)
    q = EMAQuantizer(codebook_size=512, embed_dim=8).train()
    for _ in range(50):
        q(torch.randn(16, 8, 8, 8))
    assert q.codebook.norm(dim=1).max() < 10          # was ~1e5 after one update
    for _ in range(800):                              # unused codes cross the threshold
        q(torch.randn(16, 8, 8, 8))
    perplexity = q.eval()(torch.randn(64, 8, 8, 8))[3]
    assert perplexity > 200                           # was 1.0 (single code)


def test_ema_quantizer_under_autocast_and_gradients():
    q = EMAQuantizer(codebook_size=64, embed_dim=4).train()
    z = torch.randn(2, 4, 4, 4, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        code, commit, codebook_loss, ppl = q(z.bfloat16())
    assert codebook_loss is None and ppl.dim() == 0
    (code.float().sum() + commit.float()).backward()   # straight-through reaches z
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_gumbel_returns_scalar_perplexity():
    out = GumbelQuantizer(codebook_size=16, embed_dim=4)(torch.randn(2, 4, 3, 3))
    assert out[0].shape == (2, 4, 3, 3) and out[3].dim() == 0


# ---- modules ----------------------------------------------------------------
def test_encoder_has_one_attention_block_per_resblock():
    enc = Encoder(resolution=32, in_channels=3, out_channels=8, num_resblocks=3,
                  ch_factor=32, ch_mult=[1, 2], attn_resolutions=[16])
    attn = enc.layers["DownBlock_1"]["attnblock_1"]
    assert len(attn) == 3 and len({id(a) for a in attn}) == 3
    assert enc(torch.randn(1, 3, 32, 32)).shape == (1, 8, 16, 16)


@pytest.mark.parametrize("norm", ["batch", "instance", "group", "none"])
def test_discriminator_norms(norm):
    d = NLayerDiscriminator(input_nc=3, ndf=16, n_layers=2, norm=norm)
    assert d(torch.randn(2, 3, 32, 32)).shape[1] == 1


# ---- VAE --------------------------------------------------------------------
def tiny_vae_cfg(**model_overrides):
    cfg = load_config(os.path.join(REPO, "configs", "debug", "tiny-vae.yaml"))
    cfg["model"]["params"].update(model_overrides)
    return cfg


def test_vae_validation_path_is_deterministic():
    pytest.importorskip("lpips")
    model = instantiate_from_config(tiny_vae_cfg()["model"])
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    model.eval()
    assert torch.equal(model(x)[0], model(x)[0])                     # eval: posterior mean
    assert torch.equal(model.encode_latents(x), model.encode_latents(x))
    model.train()
    assert not torch.equal(model(x)[1], model(x)[1])                 # train: sampled


class _CountSteps(pl.Callback):
    def __init__(self):
        self.steps = {0: 0, 1: 0}

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        g_opt, d_opt = [o.optimizer for o in trainer.optimizers] if hasattr(trainer.optimizers[0], "optimizer") \
            else trainer.optimizers
        self.steps[0 if optimizer is g_opt else 1] += 1


def _fit(cfg, callbacks=(), epochs=2, batches=4):
    model = instantiate_from_config(cfg["model"])
    data = instantiate_from_config(cfg["data"])
    trainer = pl.Trainer(accelerator="cpu", max_epochs=epochs, limit_train_batches=batches,
                         limit_val_batches=1, logger=False, enable_progress_bar=False,
                         enable_checkpointing=False, enable_model_summary=False,
                         num_sanity_val_steps=0, callbacks=list(callbacks))
    trainer.fit(model, datamodule=data)
    return model, trainer


def test_gradient_accumulation_steps_on_last_partial_group():
    pytest.importorskip("lpips")
    counter = _CountSteps()
    # 4 batches/epoch with 3 per step -> steps after batch 3 and batch 4 (partial): 2 per epoch
    model, trainer = _fit(tiny_vae_cfg(grad_acc_steps=3, disc_start=0), [counter])
    assert counter.steps[0] == 4
    # The GAN switches on once more than disc_start generator steps were taken, and
    # stays on or off for a whole accumulation group: the first group (step 0) runs
    # without it, so the discriminator steps 1 + 2 times.
    assert counter.steps[1] == 3
    assert model._total_generator_steps() == 4


def test_validation_logs_plain_metrics():
    pytest.importorskip("lpips")
    _, trainer = _fit(tiny_vae_cfg(), epochs=1)
    for key in ("val_rec", "val_psnr", "val_l1", "val_lpips", "val_kl", "val_loss"):
        assert key in trainer.callback_metrics, key


def test_ema_covers_generator_and_inference_uses_it(tmp_path):
    pytest.importorskip("lpips")
    from latent_diffusion.callbacks import EMA
    from latent_diffusion.inference import load_model

    cfg = tiny_vae_cfg()
    ema = EMA(decay=0.5)
    model, trainer = _fit(cfg, [ema], epochs=1)
    modules = {name.split(".")[0] for name in ema.ema_state}
    assert {"encoder", "kl", "post_quant", "decoder", "logvar"} <= modules
    assert "discriminator" not in modules

    ckpt = str(tmp_path / "m.ckpt")
    trainer.save_checkpoint(ckpt)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state["config"] = cfg
    torch.save(state, ckpt)

    ema_model, _, weights = load_model(ckpt, use_ema=True)
    raw_model, _, raw_weights = load_model(ckpt, use_ema=False)
    assert (weights, raw_weights) == ("ema", "raw")
    name = "decoder.conv_out.weight"
    assert torch.equal(dict(ema_model.named_parameters())[name], ema.ema_state[name].cpu())
    assert torch.equal(dict(raw_model.named_parameters())[name], dict(model.named_parameters())[name].cpu())
    assert not torch.equal(ema.ema_state[name].cpu(), dict(model.named_parameters())[name].cpu())


def test_kl_weight_uses_pixel_normalized_convention():
    pytest.importorskip("lpips")
    model = instantiate_from_config(tiny_vae_cfg(kl_weight=1.0)["model"]).eval()
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    z, kl, _, _ = model.encode(x, sample=False)
    val = model.validation_step((x, None), 0)
    l1, lp = model._reconstruction_terms(x, model.decode(z))
    expected = model._nll(l1 + model.p_weight * lp).mean() + kl.mean() / x[0].numel()
    assert torch.allclose(val, expected, atol=1e-6)


def test_ddp_manages_autoencoder_but_not_discriminator(tmp_path):
    """The VAE keeps its discriminator out of DDP (synced by hand instead), so
    plain `ddp` works without find_unused_parameters. Single process: checks the
    wiring, not multi-GPU behaviour."""
    pytest.importorskip("lpips")
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    model = instantiate_from_config(tiny_vae_cfg()["model"])
    disc = {f"discriminator.{n}" for n, _ in model.discriminator.named_parameters()}
    disc |= {f"discriminator.{n}" for n, _ in model.discriminator.named_buffers()}
    assert set(model._ddp_params_and_buffers_to_ignore) == disc

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        ddp = DistributedDataParallel(model)
        managed = {n for n, p in model.named_parameters()
                   if p.requires_grad and n not in ddp.parameters_to_ignore}
        assert not any(n.startswith("discriminator.") for n in managed)
        assert {n.split(".")[0] for n in managed} == {"encoder", "kl", "decoder", "post_quant", "logvar"}
        model._sync_discriminator_grads()          # world size 1: no-op, must not fail
    finally:
        dist.destroy_process_group()


def test_generator_and_discriminator_see_the_same_discriminator():
    """BatchNorm scores a sample relative to its batch, so the generator must be
    scored on the same real+fake batch layout the discriminator trains on."""
    pytest.importorskip("lpips")
    model = instantiate_from_config(tiny_vae_cfg()["model"])
    model.discriminator.train()
    real = torch.rand(4, 3, 32, 32) * 2 - 1
    fake = (torch.rand(4, 3, 32, 32) * 0.2).requires_grad_()      # clearly different statistics

    # Why it matters: the same fakes score differently alone vs batched with reals
    alone = model.discriminator(fake)
    _, joint = model.discriminate(real, fake)
    assert not torch.allclose(alone, joint, atol=1e-3)

    # Generator view (reals detached) == discriminator view (fakes detached)
    _, g_view = model.discriminate(real.detach(), fake)
    _, d_view = model.discriminate(real, fake.detach())
    assert torch.allclose(g_view, d_view)
    (-g_view.mean()).backward()                                    # adversarial gradient reaches the fakes
    assert fake.grad is not None and fake.grad.abs().sum() > 0


def test_logged_generator_loss_matches_discriminator_logits():
    """The symptom seen on Kaggle: g_loss = -mean(D(fake)) must equal
    -logits_fake within a step (the discriminator does not change between the
    two passes). Before the fix they had opposite signs."""
    pytest.importorskip("lpips")
    _, trainer = _fit(tiny_vae_cfg(disc_start=0), epochs=1)
    m = trainer.callback_metrics
    assert torch.allclose(m["g_loss_step"], -m["logits_fake"], atol=1e-5)


def test_attention_projection_gets_contiguous_input():
    """proj_out must see a standard (contiguous) tensor: a channels-last view
    makes its weight gradient channels-last on GPU, which DDP then re-lays out
    every step ("Grad strides do not match bucket view strides")."""
    from latent_diffusion.modules import AttnBlock

    blk = AttnBlock(64)
    seen = {}
    blk.proj_out.register_forward_pre_hook(lambda mod, args: seen.update(contiguous=args[0].is_contiguous()))
    blk(torch.randn(2, 64, 8, 8))
    assert seen["contiguous"] is True


def test_posterior_logvar_bound_keeps_gradient():
    """Out-of-range log-variances must still feel the KL term. A plain clamp has
    zero gradient there, so a runaway value could never come back (the Kaggle
    run diverged with raw log-variances of 160)."""
    from latent_diffusion.modules.kl import KLBottleNeck, clamp_keep_grad

    raw = torch.tensor([-50.0, 0.0, 160.0], requires_grad=True)
    out = clamp_keep_grad(raw, -30.0, 4.0)
    assert out.tolist() == [-30.0, 0.0, 4.0]
    kl = KLBottleNeck.kl_divergence(torch.zeros(1, 3, 1, 1), out.view(1, 3, 1, 1))
    kl.sum().backward()
    assert raw.grad[2] > 0          # gradient descent lowers the runaway value
    assert raw.grad[0] < 0          # ... and raises the collapsed one


def test_posterior_is_fp32_and_finite_at_the_bound_under_autocast():
    from latent_diffusion.modules.kl import KLBottleNeck

    kl = KLBottleNeck(4, 2)
    with torch.no_grad():
        kl.conv.weight.zero_()
        kl.conv.bias.copy_(torch.tensor([100.0, 100.0, 200.0, 200.0]))  # huge mean and logvar
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mean, logvar = kl.moments(torch.zeros(2, 4, 3, 3))
        z, divergence, _, _ = kl(torch.zeros(2, 4, 3, 3))
    assert mean.dtype == logvar.dtype == z.dtype == torch.float32
    assert logvar.max().item() == kl.logvar_max
    assert torch.isfinite(z).all() and torch.isfinite(divergence).all()


class _NaNLoss:
    """Makes the reconstruction loss NaN on chosen training calls."""
    def __init__(self, model, bad_calls):
        self.calls, self.bad = 0, set(bad_calls)
        self.orig = model._reconstruction_terms

    def __call__(self, x, x_):
        l1, lp = self.orig(x, x_)
        if torch.is_grad_enabled():
            self.calls += 1
            if self.calls in self.bad:
                l1 = l1 * float("nan")
        return l1, lp


def test_nonfinite_loss_skips_the_step_and_keeps_discriminator_clean():
    pytest.importorskip("lpips")
    cfg = tiny_vae_cfg(disc_start=0)
    model = instantiate_from_config(cfg["model"])
    model._reconstruction_terms = _NaNLoss(model, bad_calls={2})
    data = instantiate_from_config(cfg["data"])
    trainer = pl.Trainer(accelerator="cpu", max_epochs=1, limit_train_batches=4, limit_val_batches=0,
                         logger=False, enable_progress_bar=False, enable_checkpointing=False,
                         enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(model, datamodule=data)
    assert model._nonfinite_total == 1 and model._nonfinite_streak == 0
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(torch.isfinite(b).all() for b in model.discriminator.buffers())
    assert model._total_generator_steps() == 4 and trainer.global_step < 2 * 4  # one step skipped


def test_persistent_nonfinite_loss_stops_training():
    pytest.importorskip("lpips")
    cfg = tiny_vae_cfg(max_nonfinite_steps=3)
    model = instantiate_from_config(cfg["model"])
    model._reconstruction_terms = _NaNLoss(model, bad_calls=range(1, 100))
    data = instantiate_from_config(cfg["data"])
    trainer = pl.Trainer(accelerator="cpu", max_epochs=1, limit_train_batches=4, limit_val_batches=0,
                         logger=False, enable_progress_bar=False, enable_checkpointing=False,
                         enable_model_summary=False, num_sanity_val_steps=0)
    with pytest.raises(FloatingPointError, match="3 micro-batches in a row"):
        trainer.fit(model, datamodule=data)


def test_ema_updates_once_per_optimizer_step_with_warmup():
    from types import SimpleNamespace
    from latent_diffusion.callbacks import EMA

    module = torch.nn.Linear(1, 1, bias=False)
    trainer = SimpleNamespace(global_step=0)
    ema = EMA(decay=0.9)
    ema.on_train_start(trainer, module)
    for global_step in [1, 1, 2, 2, 2, 3]:      # batches; repeats = accumulation or skipped steps
        trainer.global_step = global_step
        with torch.no_grad():
            module.weight.add_(1.0)
        ema.on_train_batch_end(trainer, module, None, None, 0)
    assert ema.num_updates == 3
    assert [round(EMA(decay=0.9999).current_decay(), 4)] == [0.1]           # n = 0: (1+0)/(10+0)
    ema.num_updates = 10**6
    assert ema.current_decay() == 0.9                                       # capped at decay
    assert EMA(decay=0.9, warmup=False).current_decay() == 0.9

    # A checkpoint saved before num_updates existed resumes as warmed up
    old = EMA(decay=0.9999)
    old.load_state_dict({"decay": 0.9999, "ema_state": {"weight": torch.zeros(1, 1)}})
    assert old.current_decay() == 0.9999
    roundtrip = EMA()
    roundtrip.load_state_dict(ema.state_dict())
    assert roundtrip.num_updates == ema.num_updates


def test_vae_logs_generator_step_and_gan_phase():
    pytest.importorskip("lpips")
    # 4 batches/epoch, grad_acc 2 -> 2 generator steps per epoch; GAN once > 1 step was taken
    model, trainer = _fit(tiny_vae_cfg(grad_acc_steps=2, disc_start=1), epochs=2)
    assert trainer.callback_metrics["generator_step"].item() == 3          # epoch 1, batch 3: 2 + 3 // 2
    assert trainer.callback_metrics["gan_active"].item() == 1.0
