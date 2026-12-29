"""TabVDClassifier: an sklearn-style classifier around the classification model of a TabVD weights file.

fit() only stores the context (label-encoded, capped at max_context rows) and which columns are categorical;
predict_proba() runs the network. With fit_mode "fit_with_cache" fit() also encodes the context in the network and
keeps the result, so that predict_proba() costs its query rows only. Query rows attend only to context rows, so
predicting the queries in chunks (query_chunk rows at a time) gives the same result as one pass, up to
floating-point rounding (the matrix products run on other shapes). The settings are described in
tabvd.estimator.TabVDEstimator.

recipe "sdm" or "tabvd" (default None: one pass as above): the default recipe of structured-data-models or TabVD's own,
an ensemble of num_estimators members (default 8) around the network, fitted in fit() (tabvd.recipe).

Above max_context rows the context is a stratified random subsample (every class kept; recipe "tabvd": the small
classes over-represented, see tabvd.recipe), drawn from a generator keyed by (context_key, seed, number of rows).
max_context "auto" sets the cap from the package's limits on the context (tabvd.estimator) and the free memory of
the device (tabvd.memory).

With more classes than the network has outputs (32 for the released models) the table is answered in T sub-problems
of at most that many labels each, by error-correcting output codes (tabvd.ecoc). A sub-problem is a classifier of its
own, with the same network and settings, fitted on the same rows with the sub-problem's labels, so recipes, context
cap and context cache work in it as in any fit. The cap draws the context rows of a sub-problem by its labels: every
class keeps a row in the sub-problems in which it has its own label (in the others it may have none), and recipe
"tabvd" corrects for the shares of those labels.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator

import numpy as np
import torch

from tabvd.ecoc import code_book, merge_probabilities, num_subproblems
from tabvd.estimator import TabVDEstimator
from tabvd.recipe import member_rows
from tabvd.seeding import keyed_rng


def stratified_subsample(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted indices of n rows that keep every class (at least one row each) and the class shares; n is at least
    the number of classes."""
    classes, counts = np.unique(y, return_counts=True)
    quota = np.minimum(counts, np.maximum(1, np.floor(counts / counts.sum() * n).astype(int)))
    while quota.sum() < n:
        quota[np.argmax(counts - quota)] += 1
    while quota.sum() > n:
        quota[np.argmax(quota)] -= 1
    picks = [rng.choice(np.flatnonzero(y == c), q, replace=False) for c, q in zip(classes, quota) if q]
    return np.sort(np.concatenate(picks))


def balanced_subsample(y: np.ndarray, n: int, rng: np.random.Generator, power: float) -> np.ndarray:
    """Sorted indices of n rows, the classes in proportion to their sizes to the power `power` (0: the same number of
    rows for every class, 0.5: in proportion to the square roots, 1: the class shares of y). A class with fewer rows
    than its share gives all of them, and the others share the rest in the same proportion; every class keeps at
    least one row. n is at least the number of classes and at most len(y)."""
    classes, counts = np.unique(y, return_counts=True)
    quota, open_ = np.zeros(len(classes), dtype=np.int64), np.ones(len(classes), dtype=bool)
    while open_.any():  # water-filling: classes that cannot fill their share are taken whole, the rest re-shared
        left = n - quota.sum()
        share = counts[open_].astype(np.float64) ** power
        want = np.maximum(1, np.floor(left * share / share.sum()).astype(np.int64))
        short = want >= counts[open_]
        if not short.any():
            quota[open_] = want
            break
        taken = np.flatnonzero(open_)[short]
        quota[taken], open_[taken] = counts[taken], False
    while quota.sum() < n:  # the rounding: one more row for the class with the most rows left
        quota[np.argmax(counts - quota)] += 1
    while quota.sum() > n:  # the floor of one row per class can overshoot
        quota[np.argmax(quota)] -= 1
    picks = [rng.choice(np.flatnonzero(y == c), q, replace=False) for c, q in zip(classes, quota) if q]
    return np.sort(np.concatenate(picks))


class TabVDClassifier(TabVDEstimator):
    """Classifier on a classification model (tabvd.load_network(path, "classification")).

    TabVDClassifier.from_pretrained() loads a released model with the default recipe (tabvd.recipe.DEFAULT_RECIPE,
    8 members). The constructor's defaults are a single forward pass without a context cap. Attributes a caller may
    change between calls: device (through to()), query_chunk, query_pad, max_context and seed (read at the next fit),
    amp.

    Any number of classes: with K classes on a network of M = model.num_outputs outputs, K > M, a prediction runs T
    sub-problems (tabvd.ecoc) and takes T times the network passes of a prediction at or below M classes. For M = 32,
    T is 8 for 33 to 248 classes and ceil(K / 31) above (17 for 500 classes, 33 for 1,000). fit takes T times the
    preprocessing, and what it stores (the members' contexts, and with "fit_with_cache" the context caches) is T times
    as large too. At or below M classes nothing of this runs.

    Fitted: classes_ (the sorted labels of fit; the columns of predict_proba); inputs_ (the encoder of the table,
    tabvd.inputs), n_features_in_ (the columns of the table) and n_features_ (those after the encoding); n_rows_in_
    (the rows of fit), n_context_ (the context rows in use), context_cap_ (the cap that applied, None when every row
    is in the context) and memory_limited_ (whether max_context "auto" lowered the rows for the device memory).
    Above M classes also code_book_ (T, K), the label of every class in every sub-problem, and subproblems_, the T
    fitted classifiers; both are None otherwise."""

    task = "classification"
    code_book_: np.ndarray | None = None
    subproblems_: list[TabVDClassifier] | None = None

    def fit(self, X, y, cat_idx=None) -> TabVDClassifier:
        """Store the context: X (n, C) numbers (NaN = missing) or a table with text, category and date columns
        (tabvd.inputs), y (n,) labels of one sortable type. cat_idx: the categorical columns among the numeric ones
        (non-negative category codes, NaN = missing), by position or by the name of a DataFrame column; None =
        only those the types tell. With a recipe, its members are fitted here. A fit that fails leaves the
        classifier as it was."""
        return self._fit_safely(X, y, cat_idx)

    def _drop_caches(self) -> None:
        super()._drop_caches()
        for sub in self.subproblems_ or []:
            sub.caches_ = None

    def _fit(self, X, y, cat_idx) -> TabVDClassifier:
        X, cat_idx = self._context_features(X, cat_idx)
        y = np.asarray(y).reshape(-1)
        if len(y) != len(X):
            raise ValueError(f"y must hold one label per row of X, got {len(y)} labels for {len(X)} rows")
        if y.dtype.kind == "f" and np.isnan(y).any():
            raise ValueError("y holds NaN labels: drop or label those rows before fit")
        try:
            self.classes_, y_enc = np.unique(y, return_inverse=True)
        except TypeError as err:
            raise ValueError("y must hold labels of one sortable type (no None, no mixed types)") from err
        many = len(self.classes_) > self.model.num_outputs
        copies = num_subproblems(len(self.classes_), self.model.num_outputs) if many else 1
        cap = self._context_cap(len(X), copies=copies, least=len(self.classes_))
        if cap is not None and cap < len(self.classes_):
            raise ValueError(f"max_context ({cap}) is below the number of classes "
                             f"({len(self.classes_)}): the context keeps at least one row per class")
        self.code_book_ = self.subproblems_ = None
        if many:
            self._fit_subproblems(X, y_enc, cat_idx, cap)
            return self
        X_all, y_all = X, y_enc
        if cap is not None:
            keep = stratified_subsample(y_enc, cap, keyed_rng(self.context_key, self.seed, len(X)))
            X, y_enc = X[keep], y_enc[keep]
        self.n_context_ = len(X)
        self.X_context_, self.y_context_ = X, y_enc.astype(np.float32)
        self.cat_mask_ = self._cat_mask(cat_idx)
        if self.recipe is not None:
            self._fit_members(X_all, y_all, cat_idx)
            # the members hold their own (transformed) context; a second copy of the table is not kept
            self.X_context_ = self.y_context_ = None
        self._fitted()
        return self

    def _fit_subproblems(self, X: np.ndarray, y_enc: np.ndarray, cat_idx, cap: int | None) -> None:
        """A classifier per sub-problem of the code book, fitted on the same rows with the sub-problem's labels. They
        are copies of this one: the network is shared, the settings are those of this fit, with the context cap
        this fit resolved (`cap`). This classifier holds no context of its own then."""
        self.X_context_ = self.y_context_ = self.ensemble_ = self.caches_ = None  # those of an earlier fit
        k = len(self.classes_)
        book = code_book(k, self.model.num_outputs, keyed_rng("tabvd-code-book", self.seed, k))
        subproblems = []
        for codes in book:
            sub = copy.copy(self)
            sub.max_context = cap
            subproblems.append(sub.fit(X, codes[y_enc], cat_idx))
        self.n_context_ = subproblems[0].n_context_
        self.code_book_, self.subproblems_ = book, subproblems

    def _subproblem_probabilities(self, X: np.ndarray) -> Iterator[np.ndarray]:
        """predict_proba of every sub-problem in turn, under the settings this classifier has now."""
        for sub in self.subproblems_:
            for name in ("query_chunk", "query_pad", "amp", "fit_mode"):  # those a fitted classifier may change
                setattr(sub, name, getattr(self, name))
            yield sub.predict_proba(X)

    def cache_nbytes(self) -> int:
        """The bytes the context caches hold on the device, of all sub-problems (0 without caches)."""
        return super().cache_nbytes() + sum(sub.cache_nbytes() for sub in self.subproblems_ or [])

    def to(self, device) -> TabVDClassifier:
        """As TabVDEstimator.to, the sub-problems included."""
        super().to(device)
        for sub in self.subproblems_ or []:
            sub.to(device)
        return self

    def _fit_members(self, X: np.ndarray, y_enc: np.ndarray, cat_idx) -> None:
        """The recipe's members on all rows, or above max_context each member on its own subsample, stratified for
        classes: with the class shares of the table (member 0: the single-pass subsample, X_context_), or, for
        members that ask for it (Members.row_power below 1, recipe "tabvd"'s context_rows), with the small classes
        over-represented (balanced_subsample)."""
        n, members = len(X), self._make_members()

        def draw(k: int) -> np.ndarray:
            keys = (self.context_key, self.seed, n) if k == 0 else (self.context_key, self.seed, n, k)
            if members.row_power == 1.0:
                return stratified_subsample(y_enc, self.context_cap_, keyed_rng(*keys))
            return balanced_subsample(y_enc, self.context_cap_, keyed_rng(*keys), members.row_power)

        rows = member_rows(n, self.context_cap_, self.num_estimators, draw)
        self.ensemble_ = members.fit(X, y_enc, cat_idx, rows)

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        """(rows, classes) float32 class probabilities, columns in the order of classes_. Without a recipe the
        softmax of the network's logits; with one the recipe's output step over its members (tabvd.recipe). Above
        model.num_outputs classes those are the probabilities of the sub-problems, merged (tabvd.ecoc)."""
        X = self._query_features(X)
        if self.subproblems_ is not None:
            return merge_probabilities(self.code_book_, self._subproblem_probabilities(X))
        k, out = len(self.classes_), []
        for outputs in self._outputs(X):
            if self.recipe is None:
                proba = torch.softmax(outputs[0][:, :k].float(), dim=-1)
            else:
                proba = self.ensemble_.class_output([logits[:, :k] for logits in outputs])
            out.append(proba.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, k), dtype=np.float32)

    def predict(self, X) -> np.ndarray:
        """(rows,) the most probable class of each row."""
        proba = self.predict_proba(X)  # first: an estimator that is not fitted says so there
        return self.classes_[proba.argmax(axis=1)]
