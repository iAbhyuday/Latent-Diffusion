"""Hugging Face Hub helpers.

Checkpoint paths anywhere a checkpoint is read (``--resume``, ``init_from``,
``validate --ckpt``, ``inference.checkpoint``) may point at the Hub::

    hf://<owner>/<repo>/<path/in/repo>
    hf://<owner>/<repo>@<revision>/<path/in/repo>

The file is downloaded to the local Hugging Face cache and its local path is
used. Private repos need ``HF_TOKEN`` (or ``huggingface-cli login``).
"""

HF_PREFIX = "hf://"


def parse_hf_path(path: str):
    """``hf://owner/repo[@rev]/file`` -> ``(repo_id, filename, revision)``."""
    spec = path[len(HF_PREFIX):]
    parts = spec.split("/")
    if len(parts) < 3 or not all(parts[:3]):
        raise ValueError(f"expected hf://<owner>/<repo>[@revision]/<path/in/repo>, got {path!r}")
    repo, _, revision = "/".join(parts[:2]).partition("@")
    return repo, "/".join(parts[2:]), revision or None


def resolve_checkpoint(path):
    """Return a local path for ``path``, downloading ``hf://`` paths first."""
    if not isinstance(path, str) or not path.startswith(HF_PREFIX):
        return path
    from huggingface_hub import hf_hub_download

    repo_id, filename, revision = parse_hf_path(path)
    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
