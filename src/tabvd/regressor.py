"""TabVDRegressor: an sklearn-style regressor around the regression model of a TabVD weights file (quantile
outputs).

fit() stores the context (capped at max_context rows) and the target's standardization on the context (mean and
population std; scale 1 for a constant target); predict() runs the network once per chunk of query rows, takes the
mean of the predicted quantiles (sorted first) and maps it back to the target's scale. predict_quantiles,
quantile_mean and standardize expose those steps for scoring. The settings are described in
tabvd.estimator.TabVDEstimator.

recipe "sdm" or "tabvd" (default None: one pass as above): the default recipe of structured-data-models or TabVD's own,
an ensemble of num_estimators members (default 8) around the network, fitted in fit() (tabvd.recipe). predict_quantiles
then gives the members' combined quantiles, still on the scale of the standardized target.

Above max_context rows the context is a random subsample, drawn from a generator keyed by (context_key, seed,
number of rows). max_context "auto" sets the cap from the package's limits on the context (tabvd.estimator) and the
free memory of the device (tabvd.memory).
"""

from __future__ import annotations

import numpy as np
import torch

from tabvd.estimator import TabVDEstimator
from tabvd.recipe import member_rows
from tabvd.seeding import keyed_rng


def _quantile_mean(quantiles: torch.Tensor) -> torch.Tensor:
    """(..., Q) predicted quantiles -> (...) their mean, the mean of the predicted distribution; sorted first (a fix
    for crossing quantiles). The same statement as the architectures' quantile_mean, kept here so that the regressor
    imports no architecture file."""
    return torch.sort(quantiles, dim=-1).values.mean(dim=-1)


class TabVDRegressor(TabVDEstimator):
    """Regressor on a regression model (tabvd.load_network(path, "regression")).

    TabVDRegressor.from_pretrained() loads a released model with the default recipe (tabvd.recipe.DEFAULT_RECIPE,
    8 members). The constructor's defaults are a single forward pass without a context cap. Attributes a caller may
    change between calls: device (through to()), query_chunk, query_pad, max_context and seed (read at the next fit),
    amp.

    Fitted: y_mean_ and y_scale_, the target's standardization: a value z on the scale of predict_quantiles is
    z * y_scale_ + y_mean_ on the target's scale; inputs_ (the encoder of the table, tabvd.inputs), n_features_in_
    (the columns of the table) and n_features_ (those after the encoding); n_rows_in_ (the rows of fit), n_context_
    (the context rows in use), context_cap_ (the cap that applied, None when every row is in the context) and
    memory_limited_ (whether max_context "auto" lowered the rows for the device memory)."""

    task = "regression"

    def fit(self, X, y, cat_idx=None) -> TabVDRegressor:
        """Store the context: X (n, C) numbers (NaN = missing) or a table with text, category and date columns
        (tabvd.inputs), y (n,) finite targets. cat_idx: the categorical columns among the numeric ones (non-negative
        category codes, NaN = missing), by position or by the name of a DataFrame column; None = only those the
        types tell. With a recipe, its members are fitted here. A fit that fails leaves the regressor as it was."""
        return self._fit_safely(X, y, cat_idx)

    def _fit(self, X, y, cat_idx) -> TabVDRegressor:
        X, cat_idx = self._context_features(X, cat_idx)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(y) != len(X) or not np.isfinite(y).all():
            raise ValueError(f"y must hold one finite target per row of X ({len(X)} rows)")
        cap = self._context_cap(len(X))
        X_all, y_all = X, y
        if cap is not None:
            rng = keyed_rng(self.context_key, self.seed, len(X))
            keep = np.sort(rng.choice(len(X), cap, replace=False))
            X, y = X[keep], y[keep]
        # StandardScaler: population std, scale 1 for a constant target
        self.y_mean_ = float(y.mean())
        std = float(y.std())
        self.y_scale_ = std if std > 0 else 1.0
        self.n_context_ = len(X)
        self.X_context_ = X
        self.y_context_ = ((y - self.y_mean_) / self.y_scale_).astype(np.float32)
        self.cat_mask_ = self._cat_mask(cat_idx)
        if self.recipe is not None:
            self._fit_members(X_all, y_all, cat_idx)
            # the members hold their own (transformed) context; a second copy of the table is not kept
            self.X_context_ = self.y_context_ = None
        self._fitted()
        return self

    def _fit_members(self, X: np.ndarray, y: np.ndarray, cat_idx) -> None:
        """The recipe's members on all rows, or above max_context each member on its own subsample (member 0: the
        single-pass one, X_context_). Every member's context targets are this estimator's standardized targets of
        its rows, negated for a member that sees flipped targets (Members.set_targets): the network reads its quantiles
        out of the context targets, so the recipe's own target step is not used."""
        n = len(X)

        def draw(k: int) -> np.ndarray:
            keys = (self.context_key, self.seed, n) if k == 0 else (self.context_key, self.seed, n, k)
            return np.sort(keyed_rng(*keys).choice(n, self.context_cap_, replace=False))

        rows = member_rows(n, self.context_cap_, self.num_estimators, draw)
        self.ensemble_ = self._make_members().fit(X, y, cat_idx, rows)
        self.ensemble_.set_targets((y - self.y_mean_) / self.y_scale_)

    @torch.no_grad()
    def predict_quantiles(self, X) -> np.ndarray:
        """(rows, Q) float32 predicted quantiles of the standardized target (with a recipe: the members' quantiles
        combined by the recipe's output step, tabvd.recipe). Column i is the quantile at level (i + 1) / (Q + 1):
        0.001 .. 0.999 for Q = 999. On the target's scale they are predict_quantiles(X) * y_scale_ + y_mean_."""
        X = self._query_features(X)
        out = []
        for outputs in self._outputs(X):
            quantiles = outputs[0] if self.recipe is None else self.ensemble_.quantile_output(outputs)
            out.append(quantiles.float().cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.model.num_outputs), dtype=np.float32)

    def predict(self, X) -> np.ndarray:
        """(rows,) float64: the mean of the predicted distribution, on the target's scale."""
        return self.quantile_mean(self.predict_quantiles(X))

    def quantile_mean(self, quantiles: np.ndarray) -> np.ndarray:
        """(rows,) float64: the mean of quantiles (rows, Q) of predict_quantiles, on the target's scale. With
        predict_quantiles it gives quantiles and mean from one forward pass."""
        return _quantile_mean(torch.from_numpy(quantiles)).double().numpy() * self.y_scale_ + self.y_mean_

    def standardize(self, y) -> np.ndarray:
        """Targets on the scale of predict_quantiles: standardized as fit() standardized the context, float64."""
        return (np.asarray(y, dtype=np.float64) - self.y_mean_) / self.y_scale_
