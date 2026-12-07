"""Write an inference-only copy of a training checkpoint (see latent_diffusion/export.py).

Keeps the EMA weights and the run config; drops optimizer state, the raw
weights, and for an autoencoder the discriminator and perceptual loss, so
loading needs no LPIPS / VGG. Training cannot resume from the result.

    # the faces autoencoder, then the LDM pointing at the slim autoencoder
    python scripts/slim_checkpoint.py hf://<owner>/kaggle-faces-kl@<rev>/checkpoints/last.ckpt slim/faces-kl.ckpt
    python scripts/slim_checkpoint.py hf://<owner>/kaggle-ldm-faces-text@<rev>/checkpoints/last.ckpt slim/ldm-faces-text.ckpt \\
        --first-stage hf://<owner>/kaggle-faces-kl@<rev>/slim/faces-kl.ckpt

Upload with e.g. ``hf upload <owner>/kaggle-faces-kl slim/faces-kl.ckpt slim/faces-kl.ckpt``.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_diffusion.export import slim_checkpoint  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", help="training checkpoint: local path or hf://owner/repo[@rev]/path")
    parser.add_argument("dst", help="output .ckpt path")
    parser.add_argument("--raw", action="store_true", help="keep the raw training weights instead of the EMA ones")
    parser.add_argument("--half", action="store_true", help="store float16 weights (half the size)")
    parser.add_argument("--first-stage", help="diffusion models: the autoencoder checkpoint to decode with "
                                              "(e.g. a slim one); default: keep the configured one")
    args = parser.parse_args(argv)
    summary = slim_checkpoint(args.src, args.dst, use_ema=not args.raw, half=args.half, first_stage=args.first_stage)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
