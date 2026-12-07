# Learnings

Findings from training runs: what went wrong or looked surprising, why, and
what to do about it. Newest first.

---

## 2026-12-07 · Faces: stage 1 (50 epochs) and the text LDM on Kaggle 2× T4

Run: `configs/kaggle/faces-kl.yaml` from scratch on MM-CelebA-HQ (29k train
faces), 30 epochs, resumed to 50; then encode (58k latents with flips) and
`configs/kaggle/ldm-faces-text.yaml`.

### 1. Text LDM hangs in the sanity check: forked DataLoader worker  ✅ fixed

**Symptom:** after the SigLIP load report and Lightning's `batch_size`
warning, no progress. GPU 0 at **0%**, GPU 1 at **100%**, ~1 GiB on each,
one CPU core busy, for minutes. Not the #13 pattern (both GPUs at 100%).

**Cause (most likely; not confirmed with a stack dump):** rank 0 starts
threads that rank 1 does not (W&B, and the Hub callback committing the model
card in a background thread at `on_fit_start`). DataLoader workers are made
with `fork`, which copies the process, including any lock another thread
holds at that instant, but not the thread that would release it. A worker
forked mid-upload inherits a held lock and freezes the first time it needs
it. With 2 workers taking turns, rank 0 got sanity batch 0 and then waited
forever for batch 1 (no GPU, no CPU), while rank 1 finished both batches and
spun in the end-of-validation `sync_dist` all-reduce. A race: stage 1 ran the
same callbacks without hanging, but its workers happened to start at a
different moment.

**Fix:** `num_workers: 0` in the latent-based LDM configs (`configs/ldm/*`
and the Kaggle overlays, which otherwise inherit `_t4x2.yaml`'s 2). Latents
are held in memory, so loading in the main process costs nothing: 3.96 it/s
on 2× T4 with it. Image datasets (stage 1, encode) still need workers to
decode JPEGs; if this ever hits them, use a `spawn`/`forkserver` worker
context instead.

**How to tell next time:** one GPU at 0% and the other at 100% means one rank
is blocked outside NCCL. `pip install py-spy` in the Kaggle console, then
`py-spy dump --pid <pid>` for each `main.py fit` process shows where.

### 2. Samples look broken while every loss is fine: the sampler clipped latents  ✅ fixed

**Symptom:** text-LDM samples were patchy collages of face parts, some
zoomed in or rotated sideways, while `val_loss` and all `val_loss_t*` bands
fell smoothly (0.14 → 0.04 by epoch 12). Aligned, upright CelebA-HQ faces
never look like that, so the model was not the problem.

**Cause:** the sampler is a `DDIMScheduler` built from the noise scheduler's
config, which did not set `clip_sample`, and diffusers defaults it to
`True` (range 1.0). Every sampling step clamped the predicted clean latent to
[-1, 1]. Scaled latents have std ~1 with tails to ~±7, so about a third of the
values were cut off at each of the 50 steps, and the result drifted off the
decoder's distribution. Validation never runs the sampler, so no loss curve
could show it. Stable Diffusion sets `clip_sample: False` for this reason.
Earlier COCO LDM samples had the same problem.

**Fix:** `LatentDiffusion.make_sampler` turns `clip_sample` off (unless a
`sampler` config sets it explicitly). In code, not configs, so existing
checkpoints, which embed the old config, sample correctly too. Training is
unaffected: it never used the sampler. A run's `val/samples` grids are only
correct once the run itself uses the new code.

**Lesson:** when samples look wrong but the losses look right, suspect the
sampling path (scheduler defaults, scaling, decode), not the model.

### 3. Stage 1 on faces tops out around 23 dB PSNR at f8

`val_psnr` 18.7 → 22.8 dB over 30 epochs, then only +0.3 dB for 20 more
(23.1 dB; 23.0 on 64 val faces with the EMA weights). With 16×16×8 latents for
128px faces, each latent position covers an 8×8 patch (about an eye), so fine
detail is lost and rare objects are dropped (headphones redrawn as hair).
Training longer barely helps; an f4 autoencoder (32×32×4) is the lever.

---

## 2026-12-06 · Stage 1 (KL-VAE) 30-epoch run on Kaggle 2× T4

Run: `configs/kaggle/coco17-kl.yaml` on both T4s (DDP, fp16), 20k COCO
images, 15 epochs, then resumed to 30. First run with the #16 log-variance
fix: no NaN, no skipped steps; `posterior_logvar_max` spiked to the cap
(4) now and then and came straight back down.

Observations:
- **GAN phase:** balanced. `logits_real` ≈ +0.5, `logits_fake` ≈ −0.5,
  `d_loss` 0.6–1.1, `d_weight` ≈ 0.05–0.15 (the adaptive weight keeps the
  adversarial term at ~5% of the generator loss). `g_loss` rising while
  `d_loss` falls is the discriminator catching up, not the generator getting
  worse: GAN losses are relative to a moving opponent.
- **Latents are off-centre and heavy-tailed:** batch mean `mu` ≈ −0.5,
  max |μ| 100–150, KL ≈ 100k nats and rising. Expected with
  `kl_weight: 1e-6` (the official LDM uses the same weight; it trains in
  fp32, so it never hit the fp16 overflow). Stage 2 now centres latents per
  channel (see 2026-12-05 §5).
- **GAN started at epoch 6.4, not ~3.2:** W&B's x-axis counts batches per GPU
  (see §7), and the start matched 2× the configured generator steps. The step
  counting in the code checks out, so the launch command most likely carried
  an old override (`grad_acc_steps=4` or `disc_start=2000`). The VAE now logs
  `generator_step` and `gan_active`, so this is visible directly.
- **Resuming with a larger `max_epochs` restarts the cosine schedule
  mid-curve:** the learning rate jumped from ≈0 to half the peak at the
  15 → 30 resume. It trained fine (a warm restart), but it is not a pure
  continuation.

---

## 2026-12-05 · Stage 1 (KL-VAE) test run on Kaggle

Run: `configs/kaggle/coco17-kl.yaml` — 128px, 20k COCO images, 5 epochs,
1× T4 (fp16), effective batch 64, GAN from optimizer step 1000.
W&B run `kaggle-coco17-kl` (project `latent-diffusion`), checkpoints on
`hf://abhyuday/kaggle-coco17-kl`.

### 1. BatchNorm in the discriminator breaks the GAN signal  ✅ fixed (#11)

**Symptom** (right after the GAN switched on, global step ≈ 4000):

| metric | value | expected |
|---|---|---|
| `logits_real` (D update) | 0 → ~5.5 | — |
| `logits_fake` (D update) | −1 → ~−2 | — |
| `g_loss = −mean D(fake)` (generator update) | +1 → ~−2, i.e. **D(fake) ≈ +2** | should equal −`logits_fake` ≈ +2, not −2 |
| `d_loss` (hinge) | 1.35 → ~0.15 and falling | hovering ~0.3–1 |
| `d_weight` | 4 → ~0.1 | settles, not collapsing |

The same fake images score **−2** in the discriminator update and **+2** in
the generator update of the same step.

**Cause:** `NLayerDiscriminator` defaults to `norm: "batch"`. BatchNorm
normalizes with the statistics of the batch it is given, and the two updates
feed it different batches:

- D update (`vae.py`, `torch.cat([real, fake])`): one **mixed** batch, so D
  learns to separate real from fake under shared statistics.
- G update (`self.discriminator(x_)`): a **fake-only** batch. BatchNorm
  re-centres it with its own statistics, removing the shift D learned, so
  fakes look real.

**Effect:** the generator gets a misleading "already looks real" gradient,
`d_weight` turns the adversarial term down, and D saturates (hinge margins
met → `d_loss` ≈ 0 → no gradient for D either). The GAN phase does little.
Taming Transformers / LDM also use BatchNorm but run real and fake in
separate passes in *both* updates, so their two phases at least see the same
kind of batch.

**Fix options:**
1. **GroupNorm discriminator** (config only, preferred):
   `model.params.discriminator.params.norm: group`. Per-sample normalization,
   so a score no longer depends on batch composition.
2. Feed `[real, fake]` in the generator update too and keep the fake half,
   so both updates use mixed-batch statistics.
3. `discriminator.eval()` during the generator update (use running stats).

Changing the norm changes the discriminator's state dict, so old checkpoints
won't resume with the new setting. Worth a unit test: a sample's
discriminator score must not change with what else is in the batch.

**Fix applied:** option 2. Both updates go through `VAE.discriminate()`, one
forward pass on `[real, fake]`, so the discriminator sees the same batch
layout in both. Verified in the 30-epoch run: `g_loss ≈ −logits_fake`.
BatchNorm is still the default; GroupNorm (option 1) would make scores fully
batch-independent but breaks resuming old checkpoints.

**How to spot it next time:** check `g_loss ≈ −logits_fake`. A sign flip or a
large gap between them means the two updates see different discriminators.

### 2. Kaggle: 2-GPU DDP hangs on the first collective  ✅ fixed (#13)

**Symptom:** both T4s at 100% utilization with < 1 GB memory, no progress.
Hangs on the very first NCCL operation — the tiny smoke test at its first
backward all-reduce, the KL-VAE at its discriminator broadcast in
`on_fit_start`. NCCL init completes (`Init COMPLETE`, `via SHM/direct`).

**Ruled out:** DataLoader fork (hangs with `num_workers: 0`), unused
parameters (hangs before any backward), uneven batches (first op), network
interface (init completes; intra-node uses SHM), device binding (`cudaDev 0/1`).
`NCCL_P2P_DISABLE=1` did not help.

**Real cause (found later):** not NCCL. `SaveConfig.on_fit_start` read
`trainer.log_dir` only on rank 0. That property is itself a collective (it
broadcasts the directory from rank 0), so rank 0 entered a broadcast that rank
1 never joined, and both GPUs spun at 100% forever. The NCCL diagnostic
(`scripts/nccl_check.py`) passed every setting, which is what ruled NCCL out.
Fix: read `trainer.log_dir` on every rank, then return early on the others.
Lesson: any Lightning property or call that may sync across processes
(`log_dir`, `strategy.broadcast`, `reduce_*`) must run on *all* ranks, never
inside `if trainer.is_global_zero`.

**Earlier lead (wrong):** Kaggle image has torch 2.11 + CUDA 13 + **NCCL 2.32**, with the
newer cuMem / symmetric-memory paths enabled (`cuMemEnable 1`,
`Symmetric VA size=16GB`). These are reported to hang on PCIe-only GPUs
without full P2P (T4) and in containers behind an IOMMU.

The one-GPU workaround was removed in #14; both T4s run with NCCL defaults.

### 3. Throughput is GPU-bound and much lower than estimated

1× T4, fp16, 128px, batch 16: **~1.31–1.38 it/s ≈ 21 img/s**, GPU at 93%,
CPU at 120% of 400% (data loading is not the bottleneck). About 15.5 min per
20k-image epoch.

Implications: a full stage 1 (118k images × 70 epochs at 128px) is ~100 h on
one T4 (~55 h on two). Earlier back-of-envelope estimates were ~5× too
optimistic. Measure throughput in the first minutes of a run before
planning long ones.

### 4. EMA decay must match run length

The EMA callback updates every batch. A 5-epoch test has ~3k–6k updates; with
`decay: 0.9999` about 73% of the averaged weights would still be the initial
ones, and validation, best-checkpoint selection and inference all use EMA
weights. Fixed with `decay: 0.999` in the Kaggle config. Rule of thumb: the
EMA window `1 / (1 − decay)` should be well under the number of updates.

Two code issues behind this, fixed later:
- The callback updated on **every batch**, not every optimizer step. With
  `grad_acc_steps: 2` the weights only change every second batch, so each
  set of weights was averaged in twice and the effective decay depended on
  `grad_acc_steps`. It now updates only when `trainer.global_step` advances
  (accumulation batches and skipped non-finite steps are ignored).
- **No warmup:** it now uses `decay_t = min(decay, (1 + n) / (10 + n))`
  after n updates (on by default, `warmup: false` to disable), so short runs
  are not anchored to the initial weights and the decay needs less tuning.

### 5. Validation after 3 epochs

`val_psnr` 15.0 → 16.9 → 17.8 dB, `val_lpips` 0.66 → 0.59 → 0.556,
`val_l1` 0.297 → 0.226 → 0.199. Steady but still blurry; ~18.5–19 dB expected
by the end of this short run. Well-trained f8 KL autoencoders reach
~24–27 dB, but only after many epochs on full data.

KL keeps rising (~12k nats per latent) while the posterior `std` falls
(0.95 → 0.45): expected with `kl_weight: 1e-6` — the encoder spends the
nearly-free KL budget on more precise latents. Stage 2 rescales via the
scale factor in `meta.json`.

The same weak KL leaves latents **off-centre** (per-channel means far from
0) and heavy-tailed. Diffusion assumes roughly zero-mean data, so scaling
alone leaves a bias the U-Net must learn (often a colour/brightness cast in
samples). `encode` now writes per-channel mean and std to `meta.json`, and
stage 2 trains on `(z − shift_factor) × scale_factor`, with the shift per
channel and the scale from the centred spread (as SD3 and Flux do).
`center_latents: false` restores the scale-only LDM convention. Latents
encoded before this change have no per-channel stats: re-encode to centre.

### 6. Posterior log-variance runs away → NaN, and training silently freezes  ✅ fixed (#16)

**Symptom.** In the 15-epoch run, at x ≈ 3.6k (epoch 5, before the GAN start):
`kl` jumped to 10¹⁰–5×10¹⁰, `l1`/`recon_loss` became NaN, the output
`logvar` stopped moving, and every later step was NaN. Validation still looked
fine, and `best-epoch=06.ckpt` was byte-for-byte the same as `last.ckpt`.

**Diagnosis.**
- KL = ½ Σ (μ² + e^logvar − 1 − logvar). With |μ| ≤ 83, μ² can add at most
  ~10⁷; 10¹⁰ must come from e^logvar, i.e. log-variances at the clamp (+20).
- Raw (unclamped) posterior log-variance on 64 val images: **max 161**, and
  **4.3% of values above 20** (std ≈ 22,000 at the clamp).
- Training *samples* z = μ + σ·ε → |z| ≈ 66,000, above fp16's max (65,504):
  inf, then NaN in the decoder. Validation uses μ only, so it stayed finite.

**Why it never recovered.** `torch.clamp(logvar, -30, 20)` has **zero
gradient outside its range**. Once a raw value crossed 20, the KL term could no
longer push it down, and nothing else constrained it either, so it drifted on
to 161. Every step was then NaN, the fp16 GradScaler skipped all of them, and
the weights froze. Validation runs on the EMA weights, which kept converging
onto the frozen raw weights, so `val_*` stayed plausible and "best" kept moving.
The original LDM code has the same clamp but trains in fp32, where σ = 22k
does not overflow.

**Fix.**
1. Bound with a *straight-through* clamp (`clamp_keep_grad`): clamped value
   forward, identity gradient backward, so the KL term always pulls runaway
   values back. Upper bound lowered to 4 (σ ≤ 7.4; the prior has σ = 1).
2. Posterior maths (sampling, KL) in fp32.
3. NaN guard: if the loss is non-finite on *any* GPU, all GPUs skip the step
   (one shared decision, so DDP can't deadlock). The check runs before the
   discriminator sees the fakes, since its BatchNorm would store NaN in its
   running stats. After 20 non-finite steps in a row, training stops with an
   error instead of freezing silently.
4. New step metrics: `posterior_logvar_max` and `posterior_mu_absmax`.
   Averages (`std`, `mu`) hide a few runaway latents.

**Lessons.**
- A hard clamp is a gradient dead zone; clamp in a way that keeps gradients
  if the value must be able to come back.
- Do sensitive maths (exp, sampling, sums of squares) in fp32 under fp16 AMP.
- A healthy-looking EMA validation score doesn't prove training is alive:
  watch training losses and the number of skipped steps.
- Log extremes (max), not just means.

### 7. Setup gotchas (all fixed)

| problem | cause | fix |
|---|---|---|
| COCO not found | Kaggle now mounts datasets at `/kaggle/input/datasets/<owner>/<slug>/` | notebook searches `/kaggle/input` for `train2017/` and sets `COCO_ROOT` |
| Secrets missing in CLI-pushed kernels | Kaggle doesn't attach secrets to `kaggle kernels push` notebooks | attach them once in the editor (Add-ons → Secrets) |
| Updated secret had no effect | the `!python` subprocess reads `os.environ`, set once at startup | re-read with `UserSecretsClient` or pass `--set callbacks.hub.params.repo_id=...` |
| HF 403 on `create_repo` | `HF_REPO_ID` used the Kaggle username (`iabhyuday`), not the HF one (`abhyuday`) | repo id must use the HF namespace; token must be **Write** |
| `ValueError: log must be one of 'gradients', ...` | W&B 0.28 rejects the watch call made through Lightning | `WandbWatch` now warns and continues |
| Progress bars print a new block per refresh | `!python` output is a pipe, not a TTY; Rich and HF upload bars use cursor-up codes | `TQDMProgressBar(refresh_rate=50)`, `COLUMNS=400`, `HF_HUB_DISABLE_PROGRESS_BARS=1` |
| `--set key={a: b, ...}` parse error | the shell split the value at spaces; IPython also expands `{...}` | put it in a Python variable and pass `"{VAR}"` |
| `lr_scheduler.step() before optimizer.step()` warning at GAN start | fp16 GradScaler skipped the discriminator's first (overflowing) step | harmless if it appears once |
| W&B x-axis ≠ optimizer steps | Lightning's W&B logger plots training batches per GPU (manual optimization) | GAN start at generator step N shows at x ≈ N × `grad_acc_steps`; read the `generator_step` metric instead |
