"""Single entrypoint: everything about a run comes from its YAML config.

    python main.py fit      -c configs/coco17-kl.yaml [--set trainer.max_epochs=1 ...] [--resume CKPT]
    python main.py validate -c configs/coco17-kl.yaml --ckpt CKPT
    python main.py infer    -c configs/inference/reconstruct.yaml --set inference.checkpoint=CKPT
    python main.py print-config -c configs/coco17-kl.yaml [--set ...]

Training config sections (see configs/ and README.md):
    model, data          {target, params} built with instantiate_from_config
    trainer              kwargs for pytorch_lightning.Trainer; `strategy` may be a
                         {target, params} object, e.g. DDPStrategy with process_group_backend: gloo
    callbacks            name -> {target, params}; set a name to null to drop it
    logger               {target, params}, or false; omitted = Lightning default
    seed                 optional, passed to seed_everything
    float32_matmul_precision  optional ("high" enables TF32 on Ampere+)
    resume               optional checkpoint to resume full training state from
    init_from            optional checkpoint to load model weights from (fresh run)
    env                  optional NAME: value environment variables set before training
                         (e.g. NCCL_P2P_DISABLE: 1). Variables already set in the shell win.

Checkpoint paths may be local or on the Hugging Face Hub:
hf://<owner>/<repo>[@revision]/<path/in/repo>. Resuming also continues the
logger's run (same W&B run id / TensorBoard version) unless the logger config
sets one explicitly.
"""
import argparse
import inspect
import json
import os
import sys

import torch
import pytorch_lightning as pl

from latent_diffusion.callbacks import SaveConfig
from latent_diffusion.config import dump_config, get_obj_from_str, instantiate_from_config, load_config
from latent_diffusion.hub import resolve_checkpoint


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


def _load_checkpoint_meta(path: str) -> dict:
    try:  # mmap avoids reading every tensor just to get metadata
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def logger_config_for_resume(logger_cfg, ckpt_path: str):
    """Point the logger at the run stored in ``ckpt_path`` (W&B run id or
    TensorBoard version), so a resumed run keeps logging to the same curves."""
    if not isinstance(logger_cfg, dict) or not ckpt_path:
        return logger_cfg
    params = dict(logger_cfg.get("params") or {})
    if params.get("version") is not None or params.get("id") is not None:
        return logger_cfg  # set explicitly in config
    try:
        accepts_version = "version" in inspect.signature(get_obj_from_str(logger_cfg["target"])).parameters
    except (TypeError, ValueError):
        accepts_version = False
    version = _load_checkpoint_meta(ckpt_path).get("logger_version") if accepts_version else None
    if version is None:
        return logger_cfg
    params["version"] = version
    if logger_cfg["target"].endswith("WandbLogger"):
        params.setdefault("resume", "allow")
    print(f"resuming logger run {version!r} from {ckpt_path}")
    return {**logger_cfg, "params": params}


def apply_env(cfg: dict) -> dict:
    """Set the config's `env:` variables (shell values take precedence).

    Runs before the Trainer starts, so DDP worker processes inherit them; this
    is how NCCL settings (NCCL_P2P_DISABLE, ...) live in config.
    """
    applied = {}
    for name, value in (cfg.get("env") or {}).items():
        if value is None:
            continue
        if name not in os.environ:
            os.environ[name] = str(value)
            applied[name] = str(value)
    if applied:
        print("env from config:", " ".join(f"{k}={v}" for k, v in applied.items()))
    return applied


def build_trainer(cfg: dict, resume_from: str = None) -> pl.Trainer:
    callbacks = [instantiate_from_config(c) for c in (cfg.get("callbacks") or {}).values() if c]
    callbacks.append(SaveConfig(cfg))
    logger_cfg = logger_config_for_resume(cfg.get("logger", True), resume_from)
    logger = instantiate_from_config(logger_cfg) if isinstance(logger_cfg, dict) else logger_cfg
    trainer_kwargs = dict(cfg.get("trainer") or {})
    if isinstance(trainer_kwargs.get("strategy"), dict):  # e.g. DDPStrategy(process_group_backend="gloo")
        trainer_kwargs["strategy"] = instantiate_from_config(trainer_kwargs["strategy"])
    return pl.Trainer(**trainer_kwargs, logger=logger, callbacks=callbacks)


def setup(cfg: dict):
    apply_env(cfg)
    if cfg.get("seed") is not None:
        pl.seed_everything(cfg["seed"], workers=True)
    if cfg.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(cfg["float32_matmul_precision"])
    model = instantiate_from_config(cfg["model"])
    if cfg.get("init_from"):
        state = torch.load(resolve_checkpoint(cfg["init_from"]), map_location="cpu", weights_only=False)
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
    if args.command == "fit":
        resume = resolve_checkpoint(args.resume or cfg.get("resume"))
        trainer = build_trainer(cfg, resume_from=resume)
        trainer.fit(model, datamodule=data, ckpt_path=resume)
    else:
        trainer = build_trainer(cfg)
        trainer.validate(model, datamodule=data, ckpt_path=resolve_checkpoint(args.ckpt))


if __name__ == "__main__":
    main()
