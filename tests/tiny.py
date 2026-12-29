"""Helpers of the tests: a tiny TabVD network with random weights written as a weights file, and tables.

The helpers take the architecture as a parameter (default ARCHITECTURE); TINY_NETWORKS holds the tiny sizes of each
architecture."""

from __future__ import annotations

import contextlib
import json

import numpy as np
import torch
from safetensors.torch import save_file

from tabvd import estimator
from tabvd.architectures import ARCHITECTURES
from tabvd.checkpoint import FORMAT, FORMAT_VERSION, check_config

ARCHITECTURE = "tabvd_v0_3b"
TINY = dict(num_classes=8, num_quantiles=9, cell_channels=16, num_embedding_layers=1, num_embedding_heads=2,
            num_inducing_points=4, group_size=3, num_frequencies=4, num_readout_tokens=2, icl_channels=24,
            num_icl_layers=2, num_icl_heads=2)
TINY_NETWORKS: dict[str, dict] = {"tabvd_v0_3b": TINY, "tabvd_v1_0": {**TINY, "num_embedding_layers": 2}}
TASKS = ["classification", "regression"]


def tiny_config(architecture: str = ARCHITECTURE, **network) -> dict:
    return {"name": "tiny", "architecture": architecture, "network": {**TINY_NETWORKS[architecture], **network},
            "tasks": TASKS, "precision": "fp32", "num_parameters": 0}


def tiny_model(task: str, architecture: str = ARCHITECTURE, **network) -> torch.nn.Module:
    """The model of `task` of a tiny network with random weights (random_state, seed 0), in train mode."""
    module = ARCHITECTURES[architecture]
    network = {**TINY_NETWORKS[architecture], **network}
    model = module.get_architecture(module.parse_config(network), task, device="cpu")
    model.load_state_dict(random_state(network, architecture=architecture)[0], strict=True)
    return model


def random_state(network: dict, seed: int = 0,
                 architecture: str = ARCHITECTURE) -> tuple[dict[str, torch.Tensor], int]:
    """(state dict, parameter count) of the network with every trainable parameter drawn from a seeded normal
    distribution (the package itself initializes nothing). The attention scales and the read-out projections are
    drawn larger, so that the attention is not near uniform and the outputs differ between rows by a few percent:
    tests that compare predictions would pass on a constant network otherwise."""
    module = ARCHITECTURES[architecture]
    model = module.get_architecture(module.parse_config(network), "classification", device="cpu")
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:  # the rotary frequencies keep their values
                continue
            value = 0.5 * torch.randn(p.shape, generator=generator)
            if name.endswith("head_scale"):
                value += 3.0
            if ".icl_block.head." in name:
                value *= 4.0
            p.copy_(value)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return state, sum(p.numel() for p in model.parameters())


def write_file(path, config: dict, state: dict[str, torch.Tensor]) -> None:
    metadata = {"format": FORMAT, "format_version": FORMAT_VERSION, "config": json.dumps(config, sort_keys=True)}
    save_file({k: v.clone() for k, v in state.items()}, str(path), metadata=metadata)


def write_tiny(path, *, seed: int = 0, precision: str = "fp32", tasks=TASKS, architecture: str = ARCHITECTURE,
               **network):
    """A random tiny network saved as a weights file at path -> (config written, the state dict)."""
    state, count = random_state({**TINY_NETWORKS[architecture], **network}, seed, architecture)
    config = check_config({**tiny_config(architecture, **network), "tasks": list(tasks), "precision": precision,
                           "num_parameters": count})
    write_file(path, config, state)
    return config, state


def table(task: str, n: int = 70, n_query: int = 25, n_features: int = 5, n_classes: int = 3, seed: int = 0):
    """(X, y, X_query, cat_idx): NaN cells, one categorical column (codes), one constant column."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + n_query, n_features)).astype(np.float32)
    X[:, 1] = rng.integers(0, 5, size=n + n_query)
    X[:, 2] = 1.5
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, 2] = 1.5
    if task == "classification":
        y = rng.integers(0, n_classes, size=n)
        y[:n_classes] = np.arange(n_classes)
        y = np.array([f"class-{i}" for i in y])
    else:
        y = 10.0 + 3.0 * np.nan_to_num(X[:n, 0]) + rng.normal(scale=0.1, size=n)
    return X[:n], y, X[n:], [1]


@contextlib.contextmanager
def network_calls(model: torch.nn.Module, change=None):
    """The outputs the network gives while the block runs: a list of (rows, K) tensors, one per network pass that
    predicts rows, in call order. `change(index, output)` may return another output for the pass to give. A model
    with a context cache is watched at `encode` (passes with query rows only) and `query`, any other at `forward`.
    With a cache a prediction runs member by member, without one chunk by chunk (see member_major). While the
    block runs, an estimator gives every member its own pass on every device (tabvd.estimator.PASS_CELLS is 0), so
    that a pass is a member."""
    seen: list[torch.Tensor] = []

    def record(output: torch.Tensor) -> torch.Tensor:
        seen.append(output.clone())
        new = None if change is None else change(len(seen) - 1, output)
        return output if new is None else new

    if not member_major(model):
        hook = model.register_forward_hook(lambda module, args, output: record(output[0])[None])
        try:
            yield seen
        finally:
            hook.remove()
        return
    encode, query, cells = model.encode, model.query, estimator.PASS_CELLS

    def watched(output: torch.Tensor) -> torch.Tensor:  # (rows, K) of one table, or (1, rows, K)
        return record(output) if output.dim() == 2 else record(output[0])[None]

    def watched_encode(x_context, y_context, x_query=None, **settings):
        cache, output = encode(x_context, y_context, x_query, **settings)
        return cache, (output if x_query is None else watched(output))

    model.encode, model.query = watched_encode, lambda cache, x_query: watched(query(cache, x_query))
    estimator.PASS_CELLS = 0
    try:
        yield seen
    finally:
        estimator.PASS_CELLS = cells
        del model.encode, model.query


def member_major(model: torch.nn.Module) -> bool:
    """Whether a prediction's network passes run member by member (a model with a context cache: every member
    predicts all chunks of a block) or chunk by chunk (any other model)."""
    return hasattr(type(model), "encode")
