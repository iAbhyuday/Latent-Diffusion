"""Hugging Face Hub upload, hf:// checkpoint paths and logger run resumption.

The Hub is replaced by a fake HfApi that records calls (no network, no token).
Logger resumption is tested with CSVLogger, which uses the same `version`
mechanism as WandbLogger/TensorBoardLogger without needing those installed.
"""
import os

import pytest
import torch
import yaml

import main
from latent_diffusion import hub

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY_VQ = os.path.join(REPO, "configs", "debug", "tiny-vq.yaml")


class FakeHfApi:
    fail = False
    instances = []

    def __init__(self, *args, **kwargs):
        self.calls = []
        FakeHfApi.instances.append(self)

    def create_repo(self, repo_id, private=True, exist_ok=False, **kwargs):
        self.calls.append(("create_repo", repo_id, private, exist_ok))
        return f"https://huggingface.co/{repo_id}"

    def create_commit(self, repo_id, operations, commit_message, revision=None, **kwargs):
        self.calls.append(("create_commit", sorted(op.path_in_repo for op in operations)))

    def upload_folder(self, repo_id, folder_path, path_in_repo, commit_message,
                      revision=None, delete_patterns=None, **kwargs):
        if FakeHfApi.fail:
            raise RuntimeError("network down")
        # Load every staged file: proves uploads never see a half-written checkpoint
        files = {f: torch.load(os.path.join(folder_path, f), map_location="cpu",
                               weights_only=False)["global_step"]
                 for f in sorted(os.listdir(folder_path))}
        self.calls.append(("upload_folder", path_in_repo, commit_message, files, list(delete_patterns)))

    def super_squash_history(self, repo_id, branch=None, commit_message=None, **kwargs):
        self.calls.append(("squash", repo_id))


def hub_override(**params):
    params = {"repo_id": "me/test-repo", "dirpath": "${output_dir}/checkpoints", **params}
    inner = ", ".join(f"{k}: {v if isinstance(v, bool) else repr(v)}" for k, v in params.items())
    inner = inner.replace("True", "true").replace("False", "false")
    return f"callbacks.hub={{target: latent_diffusion.callbacks.HubCheckpointUpload, params: {{{inner}}}}}"


def fit(tmp_path, monkeypatch, *sets, resume=None):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "runs"))
    argv = ["fit", "-c", TINY_VQ, "--set", *sets]
    if resume:
        argv += ["--resume", resume]
    main.main(argv)
    return tmp_path / "runs" / "debug-tiny-vq"


def test_hub_upload_mirrors_checkpoints(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    FakeHfApi.fail, FakeHfApi.instances = False, []

    run_dir = fit(tmp_path, monkeypatch, hub_override(squash_history=True))
    calls = FakeHfApi.instances[-1].calls
    kinds = [c[0] for c in calls]

    assert calls[0] == ("create_repo", "me/test-repo", True, True)
    assert ("create_commit", ["README.md", "config.yaml"]) in calls
    uploads = [c for c in calls if c[0] == "upload_folder"]
    assert len(uploads) >= 2                      # after epoch 0, and at the end
    assert kinds.count("squash") == len(uploads)
    path_in_repo, _, files, delete_patterns = uploads[-1][1:]
    assert path_in_repo == "checkpoints"
    assert delete_patterns == ["last.ckpt", "best-*.ckpt"]
    local_last = torch.load(run_dir / "checkpoints" / "last.ckpt", map_location="cpu",
                            weights_only=False)["global_step"]
    assert files["last.ckpt"] == local_last       # final upload has the final weights
    assert any(f.startswith("best-") for f in files)
    assert not (run_dir / ".hub_upload_staging").exists()


def test_hub_upload_failure_does_not_stop_training(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    FakeHfApi.fail, FakeHfApi.instances = True, []
    try:
        run_dir = fit(tmp_path, monkeypatch, hub_override())
    finally:
        FakeHfApi.fail = False
    assert (run_dir / "checkpoints" / "last.ckpt").exists()


def test_hub_disabled_without_repo_id(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    FakeHfApi.instances = []
    fit(tmp_path, monkeypatch, "callbacks.hub={target: latent_diffusion.callbacks.HubCheckpointUpload, "
                               "params: {repo_id: null, dirpath: x}}")
    assert FakeHfApi.instances == []


def test_hf_paths(monkeypatch):
    assert hub.parse_hf_path("hf://me/repo/checkpoints/last.ckpt") == ("me/repo", "checkpoints/last.ckpt", None)
    assert hub.parse_hf_path("hf://me/repo@v2/last.ckpt") == ("me/repo", "last.ckpt", "v2")
    with pytest.raises(ValueError):
        hub.parse_hf_path("hf://me/repo")
    assert hub.resolve_checkpoint("runs/x/last.ckpt") == "runs/x/last.ckpt"
    assert hub.resolve_checkpoint(None) is None

    import huggingface_hub
    seen = {}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda **kw: seen.update(kw) or "/cache/last.ckpt")
    assert hub.resolve_checkpoint("hf://me/repo@main/checkpoints/last.ckpt") == "/cache/last.ckpt"
    assert seen == {"repo_id": "me/repo", "filename": "checkpoints/last.ckpt", "revision": "main"}


def test_logger_config_for_resume(tmp_path):
    ckpt = str(tmp_path / "x.ckpt")
    torch.save({"logger_version": "run123"}, ckpt)
    wandb_cfg = {"target": "pytorch_lightning.loggers.WandbLogger", "params": {"project": "p"}}
    out = main.logger_config_for_resume(wandb_cfg, ckpt)
    assert out["params"] == {"project": "p", "version": "run123", "resume": "allow"}
    assert wandb_cfg["params"] == {"project": "p"}                 # not mutated
    explicit = {"target": "pytorch_lightning.loggers.WandbLogger", "params": {"id": "mine"}}
    assert main.logger_config_for_resume(explicit, ckpt) == explicit
    csv = {"target": "pytorch_lightning.loggers.CSVLogger", "params": {"save_dir": "d"}}
    assert main.logger_config_for_resume(csv, ckpt)["params"]["version"] == "run123"
    assert main.logger_config_for_resume(False, ckpt) is False
    assert main.logger_config_for_resume(wandb_cfg, None) == wandb_cfg
    empty = str(tmp_path / "y.ckpt")
    torch.save({}, empty)
    assert main.logger_config_for_resume(wandb_cfg, empty) == wandb_cfg


def test_run_config_logged_and_resume_continues_logger_run(tmp_path, monkeypatch):
    csv = ("logger={target: pytorch_lightning.loggers.CSVLogger, "
           "params: {save_dir: '${output_dir}', name: csv}}")
    lr_monitor = ("callbacks.lr_monitor={target: pytorch_lightning.callbacks.LearningRateMonitor, "
                  "params: {logging_interval: step}}")
    # the tiny run has 8 steps; log every step so step metrics appear
    run_dir = fit(tmp_path, monkeypatch, csv, lr_monitor, "trainer.log_every_n_steps=1")
    ckpt = run_dir / "checkpoints" / "last.ckpt"
    assert torch.load(ckpt, map_location="cpu", weights_only=False)["logger_version"] == 0
    hparams = yaml.safe_load(open(run_dir / "csv" / "version_0" / "hparams.yaml"))
    assert hparams["model"]["target"] == "latent_diffusion.models.VQVAE"   # full run config
    assert hparams["name"] == "debug-tiny-vq"

    fit(tmp_path, monkeypatch, csv, lr_monitor, "trainer.log_every_n_steps=1",
        "trainer.max_epochs=3", resume=str(ckpt))
    assert sorted(os.listdir(run_dir / "csv")) == ["version_0"]           # same run, no version_1
    header, *rows = open(run_dir / "csv" / "version_0" / "metrics.csv").read().splitlines()
    assert any(col.startswith("lr-") for col in header.split(","))      # LR monitor logged
    epoch_col = header.split(",").index("epoch")
    epochs = {r.split(",")[epoch_col] for r in rows if r.split(",")[epoch_col]}
    assert "2" in epochs                                                  # resumed epoch logged there


def test_save_config_reads_log_dir_on_every_rank(tmp_path):
    """trainer.log_dir broadcasts across processes: every rank must read it, or
    multi-GPU runs deadlock (rank 0 in the broadcast, others in their first
    gradient all-reduce). Only rank 0 writes config.yaml."""
    from latent_diffusion.callbacks import SaveConfig

    class FakeTrainer:
        def __init__(self, rank):
            self.is_global_zero = rank == 0
            self.default_root_dir = str(tmp_path / f"rank{rank}")
            self.logger = None
            self.log_dir_reads = 0

        @property
        def log_dir(self):
            self.log_dir_reads += 1          # stands in for strategy.broadcast(...)
            return self.default_root_dir

    from pytorch_lightning.utilities import rank_zero_only

    saved_rank = rank_zero_only.rank
    try:
        for rank in (0, 1):
            rank_zero_only.rank = rank       # as Lightning sets it in each DDP process
            trainer = FakeTrainer(rank)
            SaveConfig({"name": "run"}).on_fit_start(trainer, None)
            assert trainer.log_dir_reads == 1, f"rank {rank} skipped the broadcast"
    finally:
        rank_zero_only.rank = saved_rank
    assert (tmp_path / "rank0" / "config.yaml").exists()
    assert not (tmp_path / "rank1").exists()
