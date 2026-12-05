"""Config loading and object instantiation.

Every component (model, data, callbacks, logger, optimizers, transforms,
inference inputs) is described in YAML as::

    target: python.import.path.ClassOrFunction
    params: {keyword: argument, ...}

and built with :func:`instantiate_from_config`, so adding a new component
means writing the class and referencing it from a config. No glue code.

YAML features handled by :func:`load_config`:

* ``base: other.yaml`` (or a list): deep-merged underneath this file. Paths
  are relative to the file that names them. Dicts merge key by key; any other
  value (lists included) is replaced. A component whose ``target`` changes is
  replaced as a whole, so the old class's params are not carried over.
* ``--set a.b.c=value`` overrides (``a.0.b`` indexes lists). Values are parsed
  as YAML, so ``1e-4`` is a float, ``null`` removes a component, ``[1, 2]`` is
  a list.
* ``${a.b.c}`` references another value. A string that is exactly a reference
  keeps the referenced type; references inside longer strings are formatted.
* ``${env:NAME}`` / ``${env:NAME,default}`` reads an environment variable.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import os
import re
from typing import Any, Iterable

import yaml

__all__ = [
    "load_config",
    "instantiate_from_config",
    "get_obj_from_str",
    "dump_config",
    "call_with_supported_kwargs",
]


# --------------------------------------------------------------------------
# YAML loading
# --------------------------------------------------------------------------
class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-4`` / ``2E5`` as floats.

    PyYAML follows YAML 1.1, where a float needs a dot (``1.0e-4``), so
    ``1e-4`` would otherwise load as the string "1e-4" and reach torch as text.
    """


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _read_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.load(f, Loader=_Loader) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level of a config must be a mapping")
    return data


def parse_value(text: str) -> Any:
    """Parse a command-line override value the same way YAML values are."""
    return yaml.load(text, Loader=_Loader)


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        # Swapping a component's class replaces it: the old class's params
        # mean nothing to the new one.
        if "target" in override and override["target"] != base.get("target"):
            return copy.deepcopy(override)
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _deep_merge(base[key], value) if key in base else copy.deepcopy(value)
        return merged
    return copy.deepcopy(override)


def _load_with_bases(path: str, _seen: tuple = ()) -> dict:
    path = os.path.abspath(path)
    if path in _seen:
        raise ValueError(f"circular `base:` chain: {' -> '.join(_seen + (path,))}")
    data = _read_yaml(path)
    bases = data.pop("base", None)
    if bases is None:
        return data
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        base_path = os.path.join(os.path.dirname(path), base)
        merged = _deep_merge(merged, _load_with_bases(base_path, _seen + (path,)))
    return _deep_merge(merged, data)


# --------------------------------------------------------------------------
# Overrides: a.b.0.c=value
# --------------------------------------------------------------------------
def _split_key(key: str) -> list:
    return [int(p) if p.lstrip("-").isdigit() else p for p in key.split(".")]


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.path=value")
        key, raw = item.split("=", 1)
        parts = _split_key(key.strip())
        node = cfg
        for part in parts[:-1]:
            if isinstance(node, list):
                node = node[part]
                continue
            if node.get(part) is None:
                node[part] = {}
            node = node[part]
        last = parts[-1]
        node[last] = parse_value(raw)
    return cfg


# --------------------------------------------------------------------------
# ${...} references
# --------------------------------------------------------------------------
_REF = re.compile(r"\$\{([^}]+)\}")
_MISSING = object()


def _lookup(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in _split_key(dotted):
        try:
            node = node[part]
        except (KeyError, IndexError, TypeError):
            raise KeyError(f"config reference ${{{dotted}}} does not exist") from None
    return node


def _resolve_ref(expr: str, cfg: dict, stack: tuple) -> Any:
    expr = expr.strip()
    if expr.startswith("env:"):
        name, has_default, default = expr[4:].partition(",")
        value = os.environ.get(name.strip(), _MISSING)
        if value is _MISSING:
            if not has_default:
                raise KeyError(f"environment variable {name.strip()!r} is not set and has no default")
            return parse_value(default.strip())
        return parse_value(value)
    if expr in stack:
        raise ValueError(f"circular reference: {' -> '.join(stack + (expr,))}")
    return _resolve_node(_lookup(cfg, expr), cfg, stack + (expr,))


def _resolve_node(node: Any, cfg: dict, stack: tuple = ()) -> Any:
    if isinstance(node, dict):
        return {k: _resolve_node(v, cfg, stack) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_node(v, cfg, stack) for v in node]
    if isinstance(node, str) and "${" in node:
        full = _REF.fullmatch(node)
        if full:
            return _resolve_ref(full.group(1), cfg, stack)
        return _REF.sub(lambda m: str(_resolve_ref(m.group(1), cfg, stack)), node)
    return node


def load_config(path: str, overrides: Iterable[str] = ()) -> dict:
    """Load a YAML config: merge ``base`` files, apply overrides, resolve refs."""
    cfg = _load_with_bases(path)
    cfg = apply_overrides(cfg, overrides)
    return _resolve_node(cfg, cfg)


def dump_config(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None)


# --------------------------------------------------------------------------
# Instantiation
# --------------------------------------------------------------------------
def get_obj_from_str(path: str) -> Any:
    """Import ``package.module.Name`` and return ``Name``."""
    module, _, name = path.rpartition(".")
    if not module:
        raise ValueError(f"target {path!r} must be a full import path like pkg.module.Name")
    return getattr(importlib.import_module(module), name)


def instantiate_from_config(config: dict, **kwargs: Any) -> Any:
    """Build ``target(**params, **kwargs)`` from ``{target, params}``.

    ``kwargs`` are runtime-only arguments the config cannot hold, such as the
    model parameters an optimizer needs. They override same-named params.
    """
    if not isinstance(config, dict) or "target" not in config:
        raise KeyError(f"expected a mapping with a `target` key, got: {config!r}")
    params = dict(config.get("params") or {})
    params.update(kwargs)
    return get_obj_from_str(config["target"])(**params)


def call_with_supported_kwargs(config: dict, **runtime: Any) -> Any:
    """Like :func:`instantiate_from_config`, but only passes the runtime
    kwargs the target accepts. Lets one call site build both torch schedulers
    and in-repo factories that also take e.g. ``total_steps``.
    """
    target = get_obj_from_str(config["target"])
    try:
        sig = inspect.signature(target)
        accepts_var_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        runtime = {k: v for k, v in runtime.items() if accepts_var_kw or k in sig.parameters}
    except (TypeError, ValueError):
        pass
    return instantiate_from_config(config, **runtime)
