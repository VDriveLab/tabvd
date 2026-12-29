"""Weights files: one safetensors file per released model.

The file holds the model's state dict and a string-to-string metadata header:

    "format"          "tabvd-weights"
    "format_version"  "1"
    "config"          a JSON object:
        name            the model name, e.g. "tabvd-small-v1.0"
        architecture    a key of ARCHITECTURES
        network         the sizes of the network: the fields of the architecture's config
        tasks           the tasks the weights serve, e.g. ["classification", "regression"]
        precision       "bf16" or "fp32": the autocast precision the model runs in on CUDA
        num_parameters  the model's parameter count

ARCHITECTURES (tabvd.architectures) is how the package holds more than one model generation: a release with
another network adds its file under tabvd.architectures and an entry there, its weights file names that entry, and
the estimators stay the same. It is an explicit allow-list: nothing read from a file is ever imported.

The model interface (what an architecture's get_architecture returns; the estimators and the fine-tuning code call
only this): a torch module with the attributes `task`, `num_outputs` (class logits or quantiles per query row),
`num_bins` (the bins of the regression read-out), `architecture` (its key in ARCHITECTURES), `config` (the
architecture's Config of the network sizes), `gradient_checkpointing` (bool, default False) and

    model((x (B, R, C), y_context (B, c)), context_size=c, *, cat_mask=None, standardized=False, output=None)
        -> (B, R - c, K) float32
    model.bin_targets(y_context (B, c), y (B, Q)) -> (B, Q) int64

`x`: the context rows, then the query rows; NaN = missing. `cat_mask` (B, C) or (1, C) bool marks the categorical
columns (values are category codes; None: all numeric). `standardized=True`: the features are standardized already.
`y_context`: class ids 0..K-1, or regression targets. `output=None` (prediction): class logits (K = num_outputs) or
quantiles (K = num_outputs). `output="logits"` (training): the class logits for classification; for regression the
logits of the bin distribution over `num_bins` bins cut at the context targets (K = num_bins). `bin_targets` gives
the bin of each value y on those bins; the regression training loss is the cross-entropy of
`model(..., output="logits")` against `model.bin_targets(y_context, y_query)`; the classification loss is the
cross-entropy of the class logits against the class ids, with the logits of classes absent from the context masked
out. `gradient_checkpointing=True`: with gradients enabled, the layers recompute their activations in the backward
pass instead of keeping them; predictions (gradients disabled) are the same either way.

Loading reads no pickle and runs no initialization: the model is built on the meta device (no memory), the names,
shapes and dtypes of the file's tensors are compared with it from the file's header, and only then are the tensors
read, directly onto the target device, and assigned. Saving (save_network) writes a model with this interface, a
fine-tuned one for instance, in the same format.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

import torch
from torch import nn

from tabvd.architectures import ARCHITECTURES

FORMAT = "tabvd-weights"
FORMAT_VERSION = "1"
PRECISIONS = ("bf16", "fp32")
TASKS = ("classification", "regression")
CONFIG_KEYS = ("name", "architecture", "network", "tasks", "precision", "num_parameters")
SAFETENSORS_DTYPES = {torch.float32: "F32", torch.float64: "F64", torch.float16: "F16", torch.bfloat16: "BF16"}


def check_config(config: Any, source: object = "config") -> dict:
    """The configuration of a weights file, checked: the keys of CONFIG_KEYS exactly, a known architecture and
    network sizes that fit it, known tasks and precision. Returns it unchanged."""
    if not isinstance(config, dict):
        raise ValueError(f"{source}: the config must be a JSON object")
    keys = sorted(config)
    if keys != sorted(CONFIG_KEYS):
        raise ValueError(f"{source}: config keys {keys}, expected {sorted(CONFIG_KEYS)}")
    if not isinstance(config["name"], str) or not config["name"]:
        raise ValueError(f"{source}: name must be a non-empty string, got {config['name']!r}")
    architecture = config["architecture"]
    if not isinstance(architecture, str) or architecture not in ARCHITECTURES:
        raise ValueError(f"{source}: unknown architecture {architecture!r}; this version of tabvd knows "
                         f"{', '.join(ARCHITECTURES)} (a newer model needs a newer tabvd)")
    try:
        ARCHITECTURES[architecture].parse_config(config["network"])
    except ValueError as err:
        raise ValueError(f"{source}: {err}") from err
    tasks = config["tasks"]
    if (not isinstance(tasks, list) or not tasks or any(t not in TASKS for t in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError(f"{source}: tasks must be a non-empty list of distinct {TASKS}, got {tasks!r}")
    if config["precision"] not in PRECISIONS:
        raise ValueError(f"{source}: precision must be one of {PRECISIONS}, got {config['precision']!r}")
    count = config["num_parameters"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"{source}: num_parameters must be a non-negative integer, got {count!r}")
    return config


def _open(path: str | os.PathLike):
    """safetensors' handle of the file. A file that is not readable as safetensors (cut short, not safetensors at
    all, a directory) raises a ValueError naming it; a missing file raises FileNotFoundError."""
    from safetensors import SafetensorError, safe_open

    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no weights file at {path}")
    try:
        return safe_open(path, framework="pt")
    except (SafetensorError, OSError) as err:
        raise ValueError(f"{path} cannot be read as a safetensors file (an incomplete download, or not a TabVD "
                         f"weights file): {err}") from err


def load_config(path: str | os.PathLike) -> dict:
    """The configuration stored in a weights file (module docstring), checked."""
    with _open(path) as f:
        header = dict(f.metadata() or {})
    if header.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file (format {header.get('format')!r})")
    if header.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: format_version {header.get('format_version')!r}, this version of tabvd reads "
                         f"{FORMAT_VERSION!r}")
    try:
        config = json.loads(header["config"])
    except (KeyError, json.JSONDecodeError) as err:
        raise ValueError(f"{path}: no readable config in the header") from err
    return check_config(config, path)


def _check_tensors(path: str | os.PathLike, model: nn.Module) -> None:
    """The file's tensors against the model's, from the file's header alone: the same names, shapes and dtypes."""
    with _open(path) as f:
        slices = {name: f.get_slice(name) for name in f.keys()}
        found = {name: (s.get_dtype(), tuple(s.get_shape())) for name, s in slices.items()}
    expected = {name: (SAFETENSORS_DTYPES.get(t.dtype, str(t.dtype)), tuple(t.shape))
                for name, t in model.state_dict().items()}
    if found != expected:
        missing = sorted(set(expected) - set(found))[:3]
        extra = sorted(set(found) - set(expected))[:3]
        differ = [f"{name}: {found[name]}, expected {expected[name]}"
                  for name in sorted(set(found) & set(expected)) if found[name] != expected[name]][:3]
        raise ValueError(f"{path}: the tensors do not fit the architecture (missing {missing}, unexpected {extra}, "
                         f"different {differ})")


def load_network(path: str | os.PathLike, task: str, device: str | torch.device = "cpu") -> nn.Module:
    """The eval-mode model of `task` ("classification" or "regression") in a weights file, on `device`: the model
    interface of the module docstring. Built fresh on every call. A task the file does not serve is refused."""
    from safetensors.torch import load_file

    config = load_config(path)
    if task not in config["tasks"]:
        raise ValueError(f"{path} does not serve the task {task!r} (it serves: {', '.join(config['tasks'])})")
    module = ARCHITECTURES[config["architecture"]]
    model = module.get_architecture(module.parse_config(config["network"]), task, device="meta")
    _check_tensors(path, model)
    count = sum(p.numel() for p in model.parameters())
    if count != config["num_parameters"]:
        raise ValueError(f"{path}: the header says {config['num_parameters']} parameters, the network has {count}")
    model.load_state_dict(load_file(os.fspath(path), device=str(torch.device(device))), strict=True, assign=True)
    left = [name for name, t in model.state_dict().items() if t.is_meta]
    if left:
        raise RuntimeError(f"{path}: tensors left unloaded: {left[:3]}")
    return model.eval()


def save_network(path: str | os.PathLike, model: nn.Module, *, name: str, tasks: list[str], precision: str,
                 overwrite: bool = False) -> dict:
    """Write a weights file of `model` (an object with the model interface of the module docstring, e.g. a
    fine-tuned model of load_network) at `path`: its state dict, saved on the CPU and contiguous, and the header of
    the module docstring (`architecture` = model.architecture, `network` = the fields of model.config, the
    parameter count of the model), checked with check_config. `tasks`: the tasks the weights serve; `precision`:
    "bf16" or "fp32". An existing path is refused unless `overwrite` is True; the file is then written under a
    temporary name in the same directory and moved over `path` in one step (os.replace), so `path` always holds a
    complete file, the old one or the new one. Returns the config written."""
    from safetensors.torch import save_file

    path = os.fspath(path)
    if not overwrite and os.path.exists(path):
        raise FileExistsError(f"{path} exists: save_network overwrites nothing without overwrite=True")
    config = check_config({"name": name, "architecture": model.architecture,
                           "network": dataclasses.asdict(model.config), "tasks": list(tasks),
                           "precision": precision, "num_parameters": sum(p.numel() for p in model.parameters())})
    # one copy per entry: the state dict names a shared tensor (the rotary frequencies) more than once, and every
    # name is an entry of the file
    tensors = {k: v.detach().cpu().clone(memory_format=torch.contiguous_format) for k, v in model.state_dict().items()}
    metadata = {"format": FORMAT, "format_version": FORMAT_VERSION, "config": json.dumps(config, sort_keys=True)}
    if not overwrite:
        save_file(tensors, path, metadata=metadata)
        return config
    temporary = f"{path}.{os.getpid()}.tmp"
    try:
        save_file(tensors, temporary, metadata=metadata)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return config
