# Latent-Diffusion

Latent diffusion in two stages, trained with PyTorch Lightning:

1. **Autoencoder (stage 1):** a KL-VAE with a PatchGAN discriminator, or a
   VQ-VAE, that compresses images into small latents.
2. **Latent diffusion (stage 2):** a `diffusers` U-Net trained to generate
   those latents, unconditionally or from text prompts (frozen CLIP text
   encoder, classifier-free guidance), decoded back to images by the frozen
   autoencoder.

Training and inference are **driven entirely by YAML configs**. Code changes
are only needed to add a new kind of component (a new model, dataset, loss,
callback or inference task); everything else, including which classes are used,
is chosen in config.

## Setup

```bash
pip install -r requirements.txt
```

## Commands

There is one entrypoint, `main.py`:

```bash
# train
python main.py fit -c configs/coco17-kl.yaml

# override any value without editing files (values are parsed as YAML)
python main.py fit -c configs/coco17-kl.yaml --set trainer.precision=bf16-mixed data.params.batch_size=64

# resume a run (full trainer state: optimizer, schedule, EMA, epoch)
python main.py fit -c configs/coco17-kl.yaml --resume runs/Coco17-16x16x8-kl/checkpoints/last.ckpt

# validate a checkpoint
python main.py validate -c configs/coco17-kl.yaml --ckpt runs/Coco17-16x16x8-kl/checkpoints/last.ckpt

# inference: reconstruct / encode to latents / decode latents
python main.py infer -c configs/inference/reconstruct.yaml --set inference.checkpoint=runs/Coco17-16x16x8-kl/checkpoints/last.ckpt

# show the fully resolved config (after base files, --set and ${...})
python main.py print-config -c configs/cifar10-kl-6gb.yaml
```

Quick pipeline checks (CPU, seconds, random data, no dataset needed):

```bash
python main.py fit -c configs/debug/tiny-vq.yaml     # stage 1
python main.py fit -c configs/debug/tiny-ldm.yaml    # stage 2
python main.py fit -c configs/debug/tiny-ldm-text.yaml   # stage 2, text-conditioned (toy text encoder)
```

On a Mac, add `--set trainer.accelerator=mps` to train on the Apple GPU
(precision `32`, `16-mixed` and `bf16-mixed` all work there).

## Configs

| Config | Model | Data |
|---|---|---|
| `configs/coco17-kl.yaml` | KL-VAE + GAN, 128px → 16×16×8 | COCO-17 |
| `configs/cifar10-kl.yaml` | KL-VAE + GAN, 32px → 8×8×32 | CIFAR-10 |
| `configs/cifar10-kl-6gb.yaml` | `cifar10-kl` sized for a 6 GB GPU | CIFAR-10 |
| `configs/coco17-vq.yaml` | VQ-VAE (EMA codebook), 128px → 16×16×8 | COCO-17 |
| `configs/coco17-vq-8x8.yaml` | earlier VQ-VAE variant | COCO-17 |
| `configs/cifar10-vq.yaml` | VQ-VAE (EMA codebook), 32px | CIFAR-10 |
| `configs/ldm/coco17-kl-uncond.yaml` | stage 2: unconditional latent diffusion (64M U-Net) | COCO-17 latents of `coco17-kl` |
| `configs/ldm/coco17-kl-text.yaml` | stage 2: caption-conditioned (101M U-Net + frozen CLIP ViT-L/14) | COCO-17 latents + captions |
| `configs/debug/*.yaml` | tiny versions for smoke tests | random images / latents |
| `configs/inference/*.yaml` | reconstruct / encode / decode / sample / evaluate | image folder, latent shards or noise |

### Anatomy of a training config

Settings every run shares live in `configs/_base/runtime.yaml`:
- **Paths:** `data_root`, and `output_dir = runs/<name>`.
- **Trainer defaults:** accelerator, devices, logging interval.
- **Callbacks:** best and rolling-last checkpoints, LR monitor, gradient
  histograms, reconstruction images, Hub upload.
- **Logger:** the W&B setup.

An experiment config inherits it with `base:` and lists only what is its own:

```yaml
base: _base/runtime.yaml                    # shared runtime settings
name: Coco17-16x16x8-kl                     # run name: output dir, W&B run, checkpoints
resolution: 128                             # referenced below as ${resolution}
value_range: [-1.0, 1.0]                    # range images are normalized to

model:                                      # any LightningModule
  target: latent_diffusion.models.VAE
  params:
    encoder: {target: latent_diffusion.modules.Encoder, params: {...}}
    optimizer: {target: torch.optim.Adam, params: {lr: 2.9e-4, betas: [0.5, 0.9]}}
    scheduler: {target: latent_diffusion.lr_schedulers.warmup_cosine, params: {warmup: 0}}
    ...
data:                                       # any LightningDataModule
  target: latent_diffusion.data.DataModule
  params:
    batch_size: 32
    train:
      target: latent_diffusion.data.ImageFolder
      params:
        root: ${data_root}/coco17/train2017  # data_root comes from the base
        transform:                          # list of transforms, composed in order
          - {target: torchvision.transforms.Resize, params: {size: "${resolution}"}}
          - {target: torchvision.transforms.ToTensor}
trainer: {max_epochs: 70, precision: bf16-mixed}   # merged with the base's trainer defaults
callbacks:                                  # merged with the base's callbacks
  ema: {target: latent_diffusion.callbacks.EMA, params: {decay: 0.9999}}   # adds one
  checkpoint: {params: {monitor: val_rec}}  # changes one value of an inherited one
logger: {params: {tags: [coco17, kl-vae]}}  # the base's W&B logger, with this run's tags
```

To change something for every run (the W&B project, checkpoint or Hub
behaviour), edit the base file. To change it for one run, override it in that
config or with `--set`. `python main.py print-config -c <config>` shows the
fully merged result.

Other optional top-level keys: `seed`, `float32_matmul_precision`, `resume`
(same as `--resume`), `init_from` (load weights only and start a fresh run).

### Config rules

- **`target` / `params`**: `target` is the import path of any class or
  function, built as `target(**params)`. It can be in this repo, torch,
  torchvision or any installed package.
- **`base: other.yaml`**: inherit from another config (paths are relative to
  the file). Mappings merge key by key; lists and scalars are replaced. If a
  component's `target` changes, that component is replaced as a whole.
- **`--set a.b.c=value`**: override a value (`a.0.b` indexes lists, `null`
  removes a component).
- **`${a.b}`**: reference another value. If the whole string is the
  reference, the referenced type is kept.
- **`${env:NAME,default}`**: read an environment variable.
- **Floats**: `1e-4` is read as a float, not a string.

### Cloud GPUs (RunPod / Vast.ai)

Keep data and outputs on the persistent volume without editing configs:

```bash
export DATA_ROOT=/workspace/data OUTPUT_ROOT=/workspace/runs
python main.py fit -c configs/debug/tiny-vq.yaml          # 10-second sanity check
python main.py fit -c configs/coco17-kl.yaml --set trainer.precision=bf16-mixed
```

Every config writes a rolling `checkpoints/last.ckpt` each epoch. For
mid-epoch saves on preemptible instances, set
`callbacks.last_checkpoint.params.every_n_train_steps`. COCO is read straight
from the `train2017/` and `val2017/` image folders (annotations not needed).

## Monitoring with Weights & Biases

All training configs log to W&B, in one project for every run, so they can be
compared side by side.

```bash
export WANDB_API_KEY=...            # or: wandb login
export WANDB_PROJECT=latent-diffusion WANDB_ENTITY=<team-or-user>   # both optional
```

Each run logs:

- **Losses:** step and epoch losses (reconstruction, KL / commitment,
  perceptual, GAN, `val/*`).
- **Training state:** learning rates (`lr_monitor`), gradient histograms
  (`wandb_watch`, every 1000 steps) and GPU/system metrics.
- **Images:** input | reconstruction pairs from validation
  (`val/reconstructions`).
- **Config:** the full resolved config, as the run config, so runs can be
  filtered by any setting.
- **Hub link:** the Hugging Face repo URL (`hf_repo`) when the Hub upload is
  on.

`--resume` continues the **same W&B run**, using the run id stored in the
checkpoint, so curves stay unbroken across spot-instance restarts. On a
machine without internet, set `WANDB_MODE=offline` and run `wandb sync`
later. To use TensorBoard instead:
`--set 'logger={target: pytorch_lightning.loggers.TensorBoardLogger, params: {save_dir: runs}}'`.

## Checkpoints on the Hugging Face Hub

To mirror `last.ckpt` and `best-*.ckpt` to a Hub model repo while training,
give the repo and a write token:

```bash
export HF_TOKEN=hf_...                       # or: huggingface-cli login
export HF_REPO_ID=<user>/coco17-kl           # or: --set callbacks.hub.params.repo_id=<user>/coco17-kl
python main.py fit -c configs/coco17-kl.yaml
```

- **Repo:** created as private if it doesn't exist. Auth problems stop the run
  at startup, not hours later.
- **When it uploads:** at each epoch start, only if checkpoints changed, in a
  background thread, so training doesn't wait. It uploads again at the end and
  when training is interrupted.
- **What the repo holds:** it mirrors the local folder, so an old `best-*`
  replaced locally is removed from the repo too. It also gets a `README.md`
  (how to load and resume, plus the W&B link) and `config.yaml`.
- **Settings:**
  - `every_n_epochs`: upload less often.
  - `check_every_n_train_steps`: also upload mid-epoch.
  - `squash_history: true`: keep only the latest checkpoint versions, so old
    ones stop using storage.
- **Never put secrets in configs:** the resolved config, `${env:...}` values
  included, is stored in checkpoints and uploaded.

Anywhere a checkpoint is read, `hf://<user>/<repo>[@revision]/<path>` works.
That makes it possible to resume on a fresh instance straight from the Hub:

```bash
python main.py fit -c configs/coco17-kl.yaml --resume hf://<user>/coco17-kl/checkpoints/last.ckpt
python main.py infer -c configs/inference/reconstruct.yaml --set inference.checkpoint=hf://<user>/coco17-kl/checkpoints/last.ckpt
```

### Slim checkpoints for inference

A training checkpoint also stores the optimizer state and both the raw and EMA
weights. An autoencoder's checkpoint also holds the discriminator and the LPIPS
loss, which needs VGG weights to build. `scripts/slim_checkpoint.py` writes an
inference-only copy:
- it keeps the EMA weights and the config;
- it drops everything else, so loading builds no losses and needs no `lpips`;
- `--half` stores float16 weights.

The faces models shrink from 760 MB to 167 MB (autoencoder) and from 433 MB to
108 MB (LDM), with identical samples.

```bash
python scripts/slim_checkpoint.py hf://<user>/faces-kl@<rev>/checkpoints/last.ckpt slim/faces-kl.ckpt
python scripts/slim_checkpoint.py hf://<user>/ldm-faces-text@<rev>/checkpoints/last.ckpt slim/ldm-faces-text.ckpt \
    --first-stage hf://<user>/faces-kl@<rev>/slim/faces-kl.ckpt   # decode with the slim autoencoder
```

A slim checkpoint loads anywhere a full one does, but training can't resume
from it. Its file hash differs from the full checkpoint's. A diffusion model
*trained* on latents from the full autoencoder must therefore keep the full
one as `first_stage`: training checks the hash against `meta.json`.
Inference doesn't check it.

## Losses and checkpoints

KL-VAE, per image:
`rec = L1 + perceptual_weight · LPIPS` (means over pixels),
`loss = rec / exp(logvar) + logvar + kl_weight · KL / num_pixels + d_weight · GAN`.

- **`kl_weight`:** KL is summed over latent elements and divided by the number
  of image values. That makes `kl_weight` match the original Latent Diffusion
  convention, where `1e-6` is standard.
- **`d_weight`:** set adaptively (`use_adaptive_weight: true`) by balancing
  gradients at the decoder's last layer, so it doesn't depend on how the
  losses are scaled.
- **Gradient accumulation:** `grad_acc_steps` averages over the micro-batches
  of each step, and the last partial group of an epoch also steps.
- **Validation:** it decodes the posterior mean, so it's deterministic, and
  logs `val_rec` (plain L1 + LPIPS), `val_psnr`, `val_l1`, `val_lpips`,
  `val_kl` and `val_loss`. The KL configs choose "best" checkpoints by
  `val_rec`.
- **EMA:** it averages every autoencoder parameter (`callbacks.ema`), and
  validation runs on the averaged weights. They're saved in every checkpoint,
  and inference uses them unless `inference.use_ema: false`.

VQ-VAE: the EMA codebook quantizes one vector per spatial position. Codes
unused for about 700 steps are re-seeded from encoder outputs
(`dead_code_threshold`, 0 to disable). Watch `ppl` (codebook perplexity)
during training.

## Stage 2: latent diffusion

A `LatentDiffusion` model trains a `diffusers` U-Net on latents precomputed by
the `encode` task. The frozen autoencoder is only used to turn samples into
images.

```bash
export FIRST_STAGE_CKPT=runs/Coco17-16x16x8-kl/checkpoints/final.ckpt   # or hf://<user>/<repo>@<commit>/...
# 1. encode the training split (with flips) and the validation split
python main.py infer -c configs/inference/encode.yaml --set inference.checkpoint=$FIRST_STAGE_CKPT inference.flip=true
python main.py infer -c configs/inference/encode.yaml --set inference.checkpoint=$FIRST_STAGE_CKPT inference.output_dir=$DATA_ROOT/latents/coco17-kl/val input.params.root=$DATA_ROOT/coco17/val2017
# 2. train the diffusion model
python main.py fit -c configs/ldm/coco17-kl-uncond.yaml
# 3. generate images
python main.py infer -c configs/inference/sample.yaml --set inference.checkpoint=runs/ldm-coco17-kl-uncond/checkpoints/last.ckpt
```

- **Pin the autoencoder.** `last.ckpt` changes while stage 1 trains, and Hub
  uploads overwrite it. Use a fixed file or an `hf://...@<commit>` path for
  both encoding and `FIRST_STAGE_CKPT`.
- **Matching is checked.** `encode` writes the checkpoint's sha256 to
  `meta.json`. The diffusion model refuses to train if `first_stage` is a
  different file, because latents from one autoencoder decode to garbage with
  another.
- **Scale factor:** it's read from `meta.json` (1 / latent std, so latents
  have unit variance) and saved in every diffusion checkpoint. Inference needs
  neither the latents nor `meta.json`.
- **Flip augmentation:** `inference.flip=true` stores each image's mirror
  too (`<name>__flip`), doubling the data. Random crops would need encoding
  on the fly.
- **Checkpoints stay small.** They hold only the U-Net (plus its EMA
  weights); the autoencoder is loaded from `first_stage` when needed.
- **Monitoring:**
  - `val_loss` is deterministic (fixed noise and timesteps), with one curve
    per timestep (`val_loss_t100`, `val_loss_t500`, `val_loss_t900`).
  - `val/samples` in W&B shows the same seeded grid every few epochs, so
    you see progress rather than luck.
- **Options:** `prediction_type: v_prediction` and Min-SNR weighting
  (`snr_gamma`) are config switches.

### Text-to-image (captions + classifier-free guidance)

`configs/ldm/coco17-kl-text.yaml` inherits the unconditional config and adds:
- **U-Net:** swaps in a `UNet2DConditionModel` that cross-attends to the
  token embeddings of a frozen CLIP ViT-L/14. The first use downloads about
  1.7 GB, then it's cached. Like the autoencoder, CLIP is kept out of
  checkpoints.
- **Data:** `CaptionedLatents` pairs each latent (flipped copies included)
  with one of its ~5 COCO captions, chosen at random each time in training
  and always the first in validation.
- **Caption dropout:** `cond_drop_prob: 0.1` replaces 10% of captions with
  the empty prompt, so one model learns both conditional and unconditional
  denoising.
- **Guided sampling:** sampling mixes the two predictions,
  `uncond + guidance_scale × (cond − uncond)`. Higher scales follow the
  prompt more closely but lose variety; 3–7 is a good range to try.

```bash
python main.py fit -c configs/ldm/coco17-kl-text.yaml
python main.py infer -c configs/inference/sample.yaml --set inference.checkpoint=runs/ldm-coco17-kl-text/checkpoints/last.ckpt \
    'inference.prompts=[a cat sleeping on a couch, a red bus on a city street]' inference.images_per_prompt=4 inference.guidance_scale=5
```

`inference.prompts` can also be a text file with one prompt per line.
`prompts.json` in the output folder maps each image to its prompt. The W&B
sample grid (`val/samples`) uses fixed prompts, captioned under each image.

Two more sampling options (in `sample` and `evaluate`):
- `negative_prompt` (e.g. `blurry, distorted face`) replaces the empty prompt
  as `uncond`, so guidance also steers away from it.
- `guidance_rescale` (0 = off, about 0.7 is typical) scales the guided
  prediction back towards the conditional prediction's standard deviation.
  This reduces the over-saturated colours of high guidance scales.

### Scoring samples

The `evaluate` task gives two numbers per checkpoint, written to
`metrics.json`:
- **FID** (realism; lower is better): generated images vs the real images in
  `input`.
- **`text_score`** (prompt match; higher is better): SigLIP image–text cosine
  similarity. The prompts are the real images' captions. `text_score_real`,
  the real images scored against their own captions, is the reference.

```bash
python main.py infer -c configs/inference/evaluate.yaml --set inference.checkpoint=runs/ldm-faces-kl-text/checkpoints/last.ckpt
```

FID depends on the number of samples and on the reference images, so only
compare runs evaluated with the same settings. The faces LDM is conditioned
on the same SigLIP that scores it, which can flatter `text_score`. For a
stricter check, set `text_score.params.version` to a CLIP model.

## Inference

`main.py fit` stores the resolved config inside every checkpoint, so a
checkpoint path is all inference needs. The model, the validation transform
and the value range all come from it.

| Task | Input | Output |
|---|---|---|
| `reconstruct` | image folder | `input\|reconstruction` PNGs + `metrics.json` (L1, MSE, PSNR) |
| `encode` | image folder | `latents_00000.pt` shards (`{"latents", "names"}`) + `meta.json` (shape, mean/std, suggested scale factor, checkpoint sha256) |
| `decode` | latent shards | PNGs named after the source images |
| `sample` | a diffusion checkpoint (+ prompts for text models) | generated PNGs (+ `prompts.json`; latent shards with `save_latents: true`) |
| `evaluate` | a diffusion checkpoint + real images (+ their captions) | `metrics.json` (FID, SigLIP / CLIP prompt-match score) + the first few samples |

For the KL-VAE, `encode_kwargs: {sample: true}` uses posterior samples
instead of means.

## Extending

To add a new component, write the class and reference it from a config:

- **Model**: a `LightningModule` taking its sub-components as `{target,
  params}` dicts. To support inference it needs `encode_latents(x)` and
  `decode_latents(z)`.
- **Dataset**: any `Dataset` returning `(image, index)`. A `transform`
  parameter receives the built transform list. Expose `names` to name
  inference outputs.
- **LR schedule**: a function `(optimizer, total_steps, ...)`. Models pass
  `total_steps` to targets that accept it.
- **Callback / logger**: any Lightning callback or logger.

## Tests

```bash
pytest tests/
```

| File | Covers |
|---|---|
| `tests/test_config.py` | the config system and every shipped config |
| `tests/test_models.py` | quantizers, VAE losses, gradient accumulation, EMA |
| `tests/test_export.py` | slim checkpoints: the KL-VAE, VQ-VAE and text LDM give the same outputs as the full checkpoints, fp16 copies, no training from a slim one |
| `tests/test_pipeline.py` | training the debug autoencoders, then reconstruct / encode / decode |
| `tests/test_hub_logging.py` | Hub upload (with a fake Hub client), `hf://` paths, resuming the logger run |
| `tests/test_ldm.py` | stage 2: training targets, Min-SNR, the latent hash check, sampling, caption data, caption dropout, the guidance formula, negative prompts and guidance rescale, the evaluate task (toy FID features and scorer), the CLIP wrapper (tiny test model; skipped offline), and end-to-end runs for both the unconditional and text models |

All tests run on CPU with tiny models.
