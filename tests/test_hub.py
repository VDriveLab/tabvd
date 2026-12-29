"""resolve_weights: a released model's name, a path as given, the environment variable, an unpinned release."""

from __future__ import annotations

from pathlib import Path

import pytest

import tabvd
from tabvd import hub


def test_released_models():
    assert hub.DEFAULT_MODEL in tabvd.MODELS
    release = tabvd.MODELS["tabvd-small-v0.3b"]
    assert (release.repo_id, release.filename) == ("vdrivelab/tabvd-small-v0.3b", "tabvd-small-v0.3b.safetensors")
    release = tabvd.MODELS["tabvd-small-v1.0"]
    assert (release.repo_id, release.filename) == ("vdrivelab/tabvd-small-v1.0", "tabvd-small-v1.0.safetensors")
    assert hub.DEFAULT_MODEL == "tabvd-small-v1.0"
    # every released model is pinned to a full commit id of its repository
    assert all(len(release.revision) == 40 and int(release.revision, 16) >= 0 for release in tabvd.MODELS.values())


def test_local_path_is_returned_as_is(tmp_path):
    assert tabvd.resolve_weights(tmp_path / "x.safetensors") == tmp_path / "x.safetensors"
    assert tabvd.resolve_weights("relative/x.safetensors") == Path("relative/x.safetensors")
    assert tabvd.resolve_weights("tabvd-small-v0.3b.safetensors") == Path("tabvd-small-v0.3b.safetensors")


def test_environment_variable_replaces_the_default_model_only(monkeypatch, tmp_path):
    monkeypatch.setenv("TABVD_WEIGHTS", str(tmp_path / "env.safetensors"))
    assert tabvd.resolve_weights() == tmp_path / "env.safetensors"
    assert tabvd.resolve_weights(tmp_path / "x.safetensors") == tmp_path / "x.safetensors"


def test_a_pinned_release_is_downloaded_at_its_revision(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []

    def fake(repo_id, filename, revision=None):
        calls.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.delenv("TABVD_WEIGHTS", raising=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    monkeypatch.setitem(hub.MODELS, "tabvd-test", hub.Release("org/tabvd-test", "test.safetensors", "abc123"))
    assert tabvd.resolve_weights("tabvd-test") == tmp_path / "test.safetensors"
    monkeypatch.setattr(hub, "DEFAULT_MODEL", "tabvd-test")
    assert tabvd.resolve_weights() == tmp_path / "test.safetensors"
    assert calls == [("org/tabvd-test", "test.safetensors", "abc123")] * 2


def test_an_unpinned_release_asks_for_a_path(monkeypatch):
    monkeypatch.delenv("TABVD_WEIGHTS", raising=False)
    monkeypatch.setitem(hub.MODELS, "tabvd-test", hub.Release("org/tabvd-test", "test.safetensors", None))
    with pytest.raises(ValueError, match="pass the path"):
        tabvd.resolve_weights("tabvd-test")
    with pytest.raises(ValueError, match="pass the path"):
        tabvd.TabVDClassifier.from_pretrained("tabvd-test")
