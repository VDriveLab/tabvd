"""FinetunedTabVDClassifier: a TabVDClassifier whose network is first fine-tuned on the table of fit
(tabvd.finetuning.base). Loss: the cross-entropy of the query rows over the classes of the context. Validation
metric: the log loss."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from tabvd.classifier import TabVDClassifier, stratified_subsample
from tabvd.finetuning.base import FinetunedTabVDBase


class FinetunedTabVDClassifier(FinetunedTabVDBase):
    """Fine-tune a classification model on one table, then predict with it. The settings and the fitted attributes are
    described in tabvd.finetuning.base.FinetunedTabVDBase; also fitted: classes_ (the sorted labels of fit; the
    columns of predict_proba). Every split is stratified: each class keeps at least one training row, and each class
    of a training table at least one context row."""

    task = "classification"
    estimator_class = TabVDClassifier

    def _encode(self, y) -> np.ndarray:
        y = np.asarray(y).reshape(-1)
        if y.dtype.kind == "f" and np.isnan(y).any():
            raise ValueError("y holds NaN labels: drop or label those rows before fit")
        try:
            self.classes_, ids = np.unique(y, return_inverse=True)
        except TypeError as err:
            raise ValueError("y must hold labels of one sortable type (no None, no mixed types)") from err
        if len(self.classes_) > self._max_classes:
            raise ValueError(f"{len(self.classes_)} classes, but the model predicts at most {self._max_classes}")
        if self.max_context is not None and self.max_context < len(self.classes_):
            raise ValueError(f"max_context ({self.max_context}) is below the number of classes ({len(self.classes_)}): "
                             "the context keeps at least one row per class")
        return ids

    def _encode_validation(self, y) -> np.ndarray:
        ids = {label: i for i, label in enumerate(self.classes_.tolist())}
        labels = np.asarray(y).reshape(-1).tolist()
        unknown = [label for label in labels if label not in ids]
        if unknown:
            raise ValueError(f"y_val holds labels that are not in y, e.g. {unknown[0]!r}")
        return np.array([ids[label] for label in labels], dtype=np.int64)

    def _check_trainable(self, y: np.ndarray) -> None:
        counts = np.bincount(y)
        if (counts > 0).sum() < 2 or counts.max() < 2:
            raise ValueError("fine-tuning needs training rows of at least two classes, and a class with at least two "
                             f"of them (class counts: {counts.tolist()})")

    def _split(self, y: np.ndarray, held_out: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        kept = stratified_subsample(y, max(len(y) - held_out, len(np.unique(y))), rng)
        return kept, np.setdiff1d(np.arange(len(y)), kept, assume_unique=True)

    def _step_targets(self, y_context: np.ndarray, y_query: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Class ids 0..k-1 of the classes of this table (the split leaves each of them in the context)."""
        classes, ids = np.unique(y_context, return_inverse=True)
        return (ids, np.searchsorted(classes, y_query)) if len(classes) > 1 else None

    def _member_targets(self, members, k: int, y_context: Tensor, y_query: Tensor) -> tuple[Tensor, Tensor]:
        """Member k's own class codes: its context labels (members.y_context[k]), and the query classes recoded the
        same way (members.classes[k][j] is the class id, as a string, that member k coded j)."""
        names = members.classes[k]
        code = torch.empty(len(names), dtype=torch.int64, device=y_query.device)
        code[torch.tensor([int(float(name)) for name in names], device=y_query.device)] = torch.arange(
            len(names), device=y_query.device)
        return members.y_context[k][None].long().to(y_query.device), code[y_query]

    def _loss(self, model, logits: Tensor, y_context: Tensor, y_query: Tensor) -> Tensor:
        absent = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
        absent[y_context[0]] = False
        return F.cross_entropy(logits[0].masked_fill(absent, torch.finfo(torch.float32).min), y_query[0])

    def _metric(self, estimator, X: np.ndarray, y: np.ndarray, y_train: np.ndarray) -> float:
        """The log loss, probabilities clipped at 1e-12."""
        proba = estimator.predict_proba(X)[np.arange(len(y)), y].astype(np.float64)
        return float(-np.log(np.maximum(proba, 1e-12)).mean())

    def predict_proba(self, X) -> np.ndarray:
        """(rows, classes) float32 class probabilities, columns in the order of classes_."""
        return self._fitted().predict_proba(X)
