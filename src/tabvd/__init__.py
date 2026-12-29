"""TabVD: in-context tabular foundation models for classification and regression.

    import tabvd

    clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0").fit(X_train, y_train)
    proba = clf.predict_proba(X_test)

    reg = tabvd.TabVDRegressor.from_pretrained("tabvd-small-v1.0").fit(X_train, y_train)
    mean = reg.predict(X_test)

X may be a numpy array or a pandas DataFrame, with text, category and date columns (tabvd.inputs).
tabvd.estimate_memory gives the device memory a table needs. The released models are listed in tabvd.MODELS.
Importing the package loads torch and numpy only; safetensors, the Hugging Face client and matplotlib (for
tabvd.visualization) are imported when they are used.
"""

from tabvd.checkpoint import load_config, load_network, save_network
from tabvd.classifier import TabVDClassifier
from tabvd.hub import MODELS, resolve_weights
from tabvd.memory import estimate_memory
from tabvd.regressor import TabVDRegressor

__version__ = "0.3.0"

__all__ = [
    "MODELS",
    "TabVDClassifier",
    "TabVDRegressor",
    "__version__",
    "estimate_memory",
    "load_config",
    "load_network",
    "resolve_weights",
    "save_network",
]
