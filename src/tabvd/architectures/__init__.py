"""The networks of the released TabVD models: one file per model generation.

Each file `tabvd_vX.py` holds the whole network of one model generation and the module contract the package calls:
NAME (its key here and the "architecture" entry of a weights header), TASKS, Config (the frozen dataclass of the
network sizes), parse_config(network) -> Config (strict: ValueError naming unknown or missing fields or bad values)
and get_architecture(config, task, device=None) -> the model of one task (not initialized, tensors on `device`), a
torch module with the model interface of tabvd.checkpoint.

A released architecture file is never edited: a new model generation is a new file and a new entry here, and each
file imports only torch and the standard library, never another architecture file or anything of the package, so a
released file stays the same when a newer model is added. Model sizes (small, and later medium or large) are not
new files: they are other `network` values in the weights header, served by the same file.

ARCHITECTURES is an explicit allow-list: nothing read from a weights file is ever imported.
"""

from __future__ import annotations

from types import ModuleType

from tabvd.architectures import tabvd_v0_3b, tabvd_v1_0

ARCHITECTURES: dict[str, ModuleType] = {
    "tabvd_v0_3b": tabvd_v0_3b,  # TabVD-Small-v0.3b
    "tabvd_v1_0": tabvd_v1_0,  # TabVD-Small-v1.0
}
