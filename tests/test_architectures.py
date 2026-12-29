"""The architecture files: the module contract, and that each file imports only torch and the standard library."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from tabvd.architectures import ARCHITECTURES

FILES = sorted(p for p in (Path(__file__).parents[1] / "src" / "tabvd" / "architectures").glob("tabvd_v*.py"))


def imported_modules(path: Path) -> set[str]:
    """The top-level names of every module the file imports, at any depth of its code (relative imports as '.')."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add("." if node.level else node.module.split(".")[0])
    return names


def test_every_file_is_registered():
    assert FILES and sorted(p.stem for p in FILES) == sorted(ARCHITECTURES)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_an_architecture_file_imports_nothing_of_the_package(path):
    modules = imported_modules(path)
    assert "tabvd" not in modules and "." not in modules
    assert modules - {"torch"} <= set(sys.stdlib_module_names), modules


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_module_contract(name):
    module = ARCHITECTURES[name]
    assert module.NAME == name
    assert tuple(module.TASKS) == ("classification", "regression")
    assert callable(module.parse_config) and callable(module.get_architecture)
    with pytest.raises(ValueError):
        module.parse_config({})
    with pytest.raises(ValueError):
        module.parse_config(None)
