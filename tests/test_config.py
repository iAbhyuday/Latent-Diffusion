"""Unit tests for latent_diffusion.config (no torch models involved)."""
import glob
import os
import textwrap

import pytest

from latent_diffusion.config import (
    apply_overrides,
    call_with_supported_kwargs,
    instantiate_from_config,
    load_config,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text))
    return str(path)


def test_scientific_floats_without_dot_are_floats(tmp_path):
    cfg = load_config(write(tmp_path, "a.yaml", "lr: 2e-4\nmin: 1E-7\nx: 1.5e-3\nn: 10\n"))
    assert cfg == {"lr": 2e-4, "min": 1e-7, "x": 1.5e-3, "n": 10}
    assert all(isinstance(cfg[k], float) for k in ("lr", "min", "x"))


def test_base_deep_merge_and_list_replace(tmp_path):
    write(tmp_path, "base.yaml", """
        model: {params: {a: 1, b: {c: 2, d: 3}, lst: [1, 2, 3]}}
        keep: yes
    """)
    child = write(tmp_path, "child.yaml", """
        base: base.yaml
        model: {params: {b: {c: 20}, lst: [9]}}
    """)
    cfg = load_config(child)
    assert cfg["model"]["params"] == {"a": 1, "b": {"c": 20, "d": 3}, "lst": [9]}
    assert cfg["keep"] is True
    assert "base" not in cfg


def test_changing_target_replaces_component(tmp_path):
    write(tmp_path, "base.yaml", """
        data: {target: pkg.A, params: {root: /x, download: true, batch: 4}}
        same: {target: pkg.B, params: {a: 1, b: 2}}
    """)
    child = write(tmp_path, "child.yaml", """
        base: base.yaml
        data: {target: pkg.C, params: {n: 3}}
        same: {target: pkg.B, params: {b: 5}}
    """)
    cfg = load_config(child)
    assert cfg["data"] == {"target": "pkg.C", "params": {"n": 3}}
    assert cfg["same"] == {"target": "pkg.B", "params": {"a": 1, "b": 5}}


def test_overrides_parse_yaml_and_index_lists():
    cfg = {"a": {"b": 1}, "items": [{"x": 1}, {"x": 2}]}
    out = apply_overrides(cfg, ["a.b=3e-4", "items.1.x=[1, 2]", "a.new.deep=null", "c=text"])
    assert out["a"]["b"] == 3e-4
    assert out["items"][1]["x"] == [1, 2]
    assert out["a"]["new"] == {"deep": None}
    assert out["c"] == "text"
    assert cfg["a"]["b"] == 1  # input untouched


def test_references_keep_type_and_format_strings(tmp_path, monkeypatch):
    monkeypatch.setenv("LD_TEST_ROOT", "/mnt/vol")
    cfg = load_config(write(tmp_path, "a.yaml", """
        name: run1
        res: 128
        root: ${env:LD_TEST_ROOT}
        fallback: ${env:LD_TEST_MISSING,./data}
        out: ${root}/${name}
        size: ["${res}", "${res}"]
        nested: {r: "${res}"}
    """))
    assert cfg["out"] == "/mnt/vol/run1"
    assert cfg["fallback"] == "./data"
    assert cfg["size"] == [128, 128]
    assert cfg["nested"]["r"] == 128


def test_override_feeds_references(tmp_path):
    cfg = load_config(write(tmp_path, "a.yaml", "res: 32\nsize: ${res}\n"), ["res=64"])
    assert cfg["size"] == 64


def test_bad_reference_and_cycle_raise(tmp_path):
    with pytest.raises(KeyError):
        load_config(write(tmp_path, "a.yaml", "x: ${missing.key}\n"))
    with pytest.raises(ValueError):
        load_config(write(tmp_path, "b.yaml", "a: ${b}\nb: ${a}\n"))
    with pytest.raises(KeyError):
        load_config(write(tmp_path, "c.yaml", "a: ${env:LD_SURELY_UNSET_VAR}\n"))


def test_instantiate_and_supported_kwargs():
    obj = instantiate_from_config({"target": "collections.OrderedDict", "params": {"a": 1}}, b=2)
    assert dict(obj) == {"a": 1, "b": 2}
    # Only kwargs the target accepts are passed
    frac = call_with_supported_kwargs(
        {"target": "fractions.Fraction", "params": {"numerator": 3}}, denominator=4, total_steps=9
    )
    assert float(frac) == 0.75


ALL_CONFIGS = sorted(glob.glob(os.path.join(REPO, "configs", "**", "*.yaml"), recursive=True))
# Partial files (configs/_base/*, and any file whose name starts with "_", like
# configs/kaggle/_t4x2.yaml) are only inherited via `base:`, not run on their own
RUNNABLE_CONFIGS = [p for p in ALL_CONFIGS
                    if f"{os.sep}_base{os.sep}" not in p and not os.path.basename(p).startswith("_")]
# Training configs have a model to fit; inference configs (configs/inference/*,
# configs/kaggle/encode-*) have an `inference:` section instead
TRAINING_CONFIGS = [p for p in RUNNABLE_CONFIGS if "inference" not in load_config(p)]


@pytest.mark.parametrize("path", RUNNABLE_CONFIGS)
def test_every_shipped_config_resolves(path):
    cfg = load_config(path)
    assert cfg


@pytest.mark.parametrize("path", TRAINING_CONFIGS)
def test_training_configs_inherit_shared_runtime(path):
    """Every training config gets paths, last.ckpt and the logger from _base/runtime.yaml."""
    cfg = load_config(path)
    assert cfg["output_dir"].endswith(cfg["name"])
    assert cfg["trainer"]["default_root_dir"] == cfg["output_dir"]
    last = cfg["callbacks"]["last_checkpoint"]["params"]
    assert last["filename"] == "last" and last["dirpath"] == f"{cfg['output_dir']}/checkpoints"
    if cfg.get("logger"):
        assert cfg["logger"]["params"]["name"] == cfg["name"]


def test_env_section_sets_missing_vars_only(monkeypatch):
    import main

    monkeypatch.setenv("LD_TEST_KEEP", "from-shell")
    monkeypatch.delenv("LD_TEST_NEW", raising=False)
    monkeypatch.delenv("LD_TEST_NULL", raising=False)
    applied = main.apply_env({"env": {"LD_TEST_NEW": 1, "LD_TEST_KEEP": "from-config", "LD_TEST_NULL": None}})
    assert applied == {"LD_TEST_NEW": "1"}
    assert os.environ["LD_TEST_NEW"] == "1"                 # values become strings
    assert os.environ["LD_TEST_KEEP"] == "from-shell"       # the shell wins
    assert "LD_TEST_NULL" not in os.environ                 # null = leave unset
    monkeypatch.delenv("LD_TEST_NEW")


def test_trainer_strategy_can_be_an_object():
    import main
    from pytorch_lightning.strategies import DDPStrategy

    trainer = main.build_trainer({"trainer": {
        "accelerator": "cpu", "devices": 1, "enable_progress_bar": False,
        "strategy": {"target": "pytorch_lightning.strategies.DDPStrategy",
                     "params": {"process_group_backend": "gloo"}}}, "logger": False})
    assert isinstance(trainer.strategy, DDPStrategy)
    assert trainer.strategy.process_group_backend == "gloo"


def test_nccl_check_script_imports_without_cuda():
    import importlib.util

    spec = importlib.util.spec_from_file_location("nccl_check", os.path.join(REPO, "scripts", "nccl_check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    labels = [label for label, _ in mod.ATTEMPTS]
    assert labels[0] == "nccl default" and labels[-1] == "gloo backend"
    assert all(isinstance(env, dict) for _, env in mod.ATTEMPTS)
