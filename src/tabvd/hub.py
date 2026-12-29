"""The released models and where their weights come from.

MODELS lists every released model this version of the package reads: its Hugging Face repository, the weights file
in it, and the commit of the repository the package is pinned to (so a later push to the repository does not
change what the package loads). A new release adds an entry here (and, when its network differs, an architecture
in tabvd.architectures.ARCHITECTURES).

resolve_weights(source) gives the local path of a weights file:

    a name in MODELS        that model's file, downloaded once into the Hugging Face cache (huggingface_hub)
    any other str / path    a local weights file, returned as is
    None                    the environment variable TABVD_WEIGHTS (a local file) when set, else DEFAULT_MODEL
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Release:
    """One released model: `filename` of the Hugging Face repository `repo_id` at the commit `revision` (None: not
    pinned yet, so the weights are passed as a local path)."""

    repo_id: str
    filename: str
    revision: str | None


MODELS: dict[str, Release] = {
    "tabvd-small-v0.3b": Release("vdrivelab/tabvd-small-v0.3b", "tabvd-small-v0.3b.safetensors",
                                 revision="3f914961db4c059e809ea487b4a2e58e0fe2fbb8"),
    "tabvd-small-v1.0": Release("vdrivelab/tabvd-small-v1.0", "tabvd-small-v1.0.safetensors",
                                revision="4861ac0d3f07c2c4ecf107ca1c504f09f88972c4"),
}
DEFAULT_MODEL = "tabvd-small-v1.0"  # what from_pretrained() loads without an argument
ENV_WEIGHTS = "TABVD_WEIGHTS"


def resolve_weights(source: str | os.PathLike | None = None) -> Path:
    """The local path of a weights file: see the module docstring."""
    if source is None:
        env = os.environ.get(ENV_WEIGHTS)
        if env:
            return Path(env)
        source = DEFAULT_MODEL
    release = MODELS.get(source) if isinstance(source, str) else None
    if release is None:
        return Path(source)
    if release.revision is None:
        raise ValueError(f"this version of tabvd pins no revision of {release.repo_id}: pass the path of a weights "
                         f"file (a .safetensors file) or set the environment variable {ENV_WEIGHTS}")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(release.repo_id, release.filename, revision=release.revision))
