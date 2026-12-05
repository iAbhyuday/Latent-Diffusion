"""Single entrypoint: everything about a run comes from its YAML config.

    python main.py fit      -c configs/coco17-kl.yaml [--set trainer.max_epochs=1 ...] [--resume CKPT]
    python main.py validate -c configs/coco17-kl.yaml --ckpt CKPT
    python main.py infer    -c configs/inference/reconstruct.yaml --set inference.checkpoint=CKPT
    python main.py print-config -c configs/coco17-kl.yaml [--set ...]

Training config sections (see configs/ and README.md):
    model, data          {target, params} built with instantiate_from_config
    trainer              kwargs for pytorch_lightning.Trainer
    callbacks            name -> {target, params}; set a name to null to drop it
    logger               {target, params}, or false; omitted = Lightning default
    seed                 optional, passed to seed_everything
    float32_matmul_precision  optional ("high" enables TF32 on Ampere+)
    resume               optional checkpoint to resume full training state from
    init_from            optional checkpoint to load model weights from (fresh run)
"""
import argparse
import json
import sys

import torch
import pytorch_lightning as pl

from latent_diffusion.callbacks import SaveConfig
from latent_diffusion.config import dump_config, instantiate_from_config, load_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fit", "validate", "infer", "print-config"])
    parser.add_argument("-c", "--config", required=True, help="YAML config file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. trainer.max_epochs=1")
    parser.add_argument("--resume", default=None,
                        help="fit: checkpoint to resume full training state from")
    parser.add_argument("--ckpt", default=None, help="validate: checkpoint to evaluate")
    return parser.parse_args(argv)


def build_trainer(cfg: dict) -> pl.Trainer:
    callbacks = [instantiate_from_config(c) for c in (cfg.get("callbacks") or {}).values() if c]
    callbacks.append(SaveConfig(cfg))
    logger_cfg = cfg.get("logger", True)
    logger = instantiate_from_config(logger_cfg) if isinstance(logger_cfg, dict) else logger_cfg
    return pl.Trainer(**(cfg.get("trainer") or {}), logger=logger, callbacks=callbacks)


def setup(cfg: dict):
    if cfg.get("seed") is not None:
        pl.seed_everything(cfg["seed"], workers=True)
    if cfg.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(cfg["float32_matmul_precision"])
    model = instantiate_from_config(cfg["model"])
    if cfg.get("init_from"):
        state = torch.load(cfg["init_from"], map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state.get("state_dict", state), strict=False)
        print(f"init_from {cfg['init_from']}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    data = instantiate_from_config(cfg["data"])
    return model, data


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)

    if args.command == "print-config":
        sys.stdout.write(dump_config(cfg))
        return

    if args.command == "infer":
        from latent_diffusion.inference import run_inference
        print(json.dumps(run_inference(cfg), indent=2))
        return

    model, data = setup(cfg)
    trainer = build_trainer(cfg)
    if args.command == "fit":
        trainer.fit(model, datamodule=data, ckpt_path=args.resume or cfg.get("resume"))
    else:
        trainer.validate(model, datamodule=data, ckpt_path=args.ckpt)


if __name__ == "__main__":
    main()
