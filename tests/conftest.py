"""Shared fixtures of the tests."""

from __future__ import annotations

import pytest
from tiny import write_tiny

from tabvd.architectures import ARCHITECTURES


@pytest.fixture(scope="session")
def tiny_file(tmp_path_factory):
    """A tiny weights file of the default architecture of tiny.py."""
    path = tmp_path_factory.mktemp("weights") / "tiny.safetensors"
    write_tiny(path)
    return path


@pytest.fixture(scope="session")
def cached_file(tmp_path_factory):
    """A tiny weights file of an architecture with a context cache."""
    path = tmp_path_factory.mktemp("weights") / "tiny-cached.safetensors"
    write_tiny(path, architecture="tabvd_v1_0")
    return path


@pytest.fixture(scope="session", params=sorted(ARCHITECTURES))
def architecture(request):
    """The name of every architecture in turn."""
    return request.param


@pytest.fixture(scope="session")
def arch_file(tmp_path_factory, architecture):
    """A tiny weights file of every architecture in turn."""
    path = tmp_path_factory.mktemp("weights") / f"tiny-{architecture}.safetensors"
    write_tiny(path, architecture=architecture)
    return path
