"""A released model on a small table, when a copy of its weights is at hand:

    TABVD_WEIGHTS=/path/to/tabvd-small-v0.3b.safetensors pytest tests/test_released.py

The file may be of any model of tabvd.MODELS; its header says which.
Skipped without the environment variable: the weights are not part of the package, and the tests download nothing.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import tabvd

WEIGHTS = os.environ.get("TABVD_WEIGHTS")
pytestmark = pytest.mark.skipif(not WEIGHTS, reason="set TABVD_WEIGHTS to a released weights file")


def blobs(n: int, classes: int = 3, features: int = 4, seed: int = 0):
    """Rows around one center per class, two units apart: (X float32, class of each row, a linear target)."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, classes, size=n)
    label[:classes] = np.arange(classes)
    X = rng.normal(scale=0.5, size=(n, features)).astype(np.float32)
    X[:, 0] += 2.0 * label
    target = 3.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=n)
    return X, label, target


def test_the_file_is_a_released_model():
    config = tabvd.load_config(WEIGHTS)
    assert config["name"] in tabvd.MODELS
    for task in config["tasks"]:
        model = tabvd.load_network(WEIGHTS, task)
        assert sum(p.numel() for p in model.parameters()) == config["num_parameters"]
        assert not model.training


@pytest.mark.parametrize("settings", [dict(recipe=None), dict(num_estimators=2)], ids=["single", "sdm2"])
def test_classification(settings):
    X, label, _ = blobs(260)
    clf = tabvd.TabVDClassifier.from_pretrained(WEIGHTS, device="cpu", **settings).fit(X[:200], label[:200])
    proba = clf.predict_proba(X[200:])
    assert proba.shape == (60, 3) and np.allclose(proba.sum(1), 1.0, atol=1e-5)
    assert (clf.predict(X[200:]) == label[200:]).mean() > 0.9


@pytest.mark.parametrize("settings", [dict(recipe=None), dict(num_estimators=2)], ids=["single", "sdm2"])
def test_regression(settings):
    X, _, target = blobs(260)
    reg = tabvd.TabVDRegressor.from_pretrained(WEIGHTS, device="cpu", **settings).fit(X[:200], target[:200])
    quantiles = reg.predict_quantiles(X[200:])
    mean = reg.predict(X[200:])
    assert quantiles.shape == (60, reg.model.num_outputs) and (np.diff(quantiles, axis=1) >= 0).all()
    residual = ((mean - target[200:]) ** 2).sum() / ((target[200:] - target[200:].mean()) ** 2).sum()
    assert residual < 0.1  # R2 above 0.9
