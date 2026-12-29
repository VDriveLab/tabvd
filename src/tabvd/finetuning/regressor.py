"""FinetunedTabVDRegressor: a TabVDRegressor whose network is first fine-tuned on the table of fit
(tabvd.finetuning.base). Loss: the cross-entropy of the query targets' bins, on the bins of the context targets.
Validation metric: the root mean squared error over the standard deviation of the training targets."""

from __future__ import annotations

import numpy as np
import torch.nn.functional as F
from torch import Tensor

from tabvd.finetuning.base import FinetunedTabVDBase
from tabvd.regressor import TabVDRegressor


class FinetunedTabVDRegressor(FinetunedTabVDBase):
    """Fine-tune a regression model on one table, then predict with it. The settings and the fitted attributes are
    described in tabvd.finetuning.base.FinetunedTabVDBase; the scale of the target (y_mean_, y_scale_) is that of
    estimator_."""

    task = "regression"
    estimator_class = TabVDRegressor

    def _encode(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if not np.isfinite(y).all():
            raise ValueError("the targets must be finite numbers")
        return y

    _encode_validation = _encode

    def _check_trainable(self, y: np.ndarray) -> None:
        if len(y) < 3 or y.min() == y.max():
            raise ValueError("fine-tuning needs at least 3 training rows whose targets are not all equal, got "
                             f"{len(y)} rows with targets from {y.min()} to {y.max()}")

    def _split(self, y: np.ndarray, held_out: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        order = rng.permutation(len(y))
        return np.sort(order[held_out:]), np.sort(order[:held_out])

    def _step_targets(self, y_context: np.ndarray, y_query: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Standardized with the mean and population std of the context, as TabVDRegressor.fit does. A constant
        context puts every target into one bin, so it teaches nothing."""
        if y_context.min() == y_context.max():
            return None
        mean, std = y_context.mean(), y_context.std()
        scale = std if std > 0 else 1.0
        return tuple(((y - mean) / scale).astype(np.float32) for y in (y_context, y_query))

    def _member_targets(self, members, k: int, y_context: Tensor, y_query: Tensor) -> tuple[Tensor, Tensor]:
        """The step's own standardized targets, times the member's sign, as Members.set_targets gives them to the
        members of the estimators: the network reads its bins out of the context targets, so the recipe's own target
        step is not used."""
        return members.signs[k] * y_context, members.signs[k] * y_query

    def _loss(self, model, logits: Tensor, y_context: Tensor, y_query: Tensor) -> Tensor:
        return F.cross_entropy(logits[0], model.bin_targets(y_context, y_query)[0])

    def _metric(self, estimator, X: np.ndarray, y: np.ndarray, y_train: np.ndarray) -> float:
        """Root mean squared error of the predicted mean over the std of the training targets."""
        return float(np.sqrt(np.mean((estimator.predict(X) - y) ** 2)) / y_train.std())

    def predict_quantiles(self, X) -> np.ndarray:
        """(rows, Q) float32 quantiles of the standardized target (TabVDRegressor.predict_quantiles)."""
        return self._fitted().predict_quantiles(X)

    def quantile_mean(self, quantiles: np.ndarray) -> np.ndarray:
        """(rows,) the mean of quantiles of predict_quantiles, on the target's scale."""
        return self._fitted().quantile_mean(quantiles)

    def standardize(self, y) -> np.ndarray:
        """Targets on the scale of predict_quantiles."""
        return self._fitted().standardize(y)
