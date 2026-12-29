"""Importing tabvd, a single-pass prediction and the recipes load neither sdm nor pandas nor the Hugging Face client nor
matplotlib, and tabvd.visualization loads matplotlib only for a plot."""

from __future__ import annotations

import os
import subprocess
import sys

SCRIPT = """
import sys
import numpy as np
import tabvd
from tiny import write_tiny
write_tiny({path!r})
clf = tabvd.TabVDClassifier(tabvd.load_network({path!r}, "classification"), device="cpu")
X = np.random.default_rng(0).normal(size=(30, 3)).astype(np.float32)
clf.fit(X[:20], np.arange(20) % 2).predict_proba(X[20:])
reg = tabvd.TabVDRegressor(tabvd.load_network({path!r}, "regression"), device="cpu")
reg.fit(X[:20], X[:20, 0]).predict(X[20:])
optional = ("sdm", "pandas", "sklearn", "huggingface_hub", "scipy", "matplotlib")
print("loaded=" + ",".join(m for m in optional if m in sys.modules))
"""

RECIPE_SCRIPT = """
import sys
import numpy as np
import tabvd
from tiny import table, write_tiny
write_tiny({path!r})
for recipe in ("sdm", "tabvd"):
    for task, cls in (("classification", tabvd.TabVDClassifier), ("regression", tabvd.TabVDRegressor)):
        X, y, Xq, cat_idx = table(task)
        for max_context in (None, 40):
            est = cls(tabvd.load_network({path!r}, task), device="cpu", recipe=recipe, num_estimators=3,
                      max_context=max_context).fit(X, y, cat_idx)
            assert len(est.predict(Xq)) == len(Xq) and len(est.ensemble_.x_context) == 3
optional = ("sdm", "pandas", "sklearn", "huggingface_hub", "scipy", "matplotlib")
print("loaded=" + ",".join(m for m in optional if m in sys.modules))
"""

DENSITY_SCRIPT = """
import sys
from tabvd.visualization import predicted_density
assert predicted_density([0.0, 1.0, 2.0], [0.5, 1.0], 0.1).shape == (2,)
print("loaded=" + ",".join(m for m in ("matplotlib",) if m in sys.modules))
"""


def last_line(script: str) -> str:
    """The last line a fresh interpreter prints when it runs the script."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.dirname(__file__), *sys.path])}
    out = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True, env=env, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_single_pass_imports_no_optional_package(tmp_path):
    assert last_line(SCRIPT.format(path=str(tmp_path / "w.safetensors"))) == "loaded="


def test_the_recipes_import_no_optional_package(tmp_path):
    assert last_line(RECIPE_SCRIPT.format(path=str(tmp_path / "w.safetensors"))) == "loaded="


def test_predicted_density_imports_no_matplotlib():
    assert last_line(DENSITY_SCRIPT) == "loaded="
