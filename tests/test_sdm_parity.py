"""Bit-for-bit parity (CPU) of the recipes with structured-data-models (sdm), the oracle of sdm_oracle.py: the members,
both output steps, and the estimators on tiny networks. Skipped without sdm and pandas (the `dev` extra)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tiny import TASKS
from tiny import table as tiny_table

import tabvd
import tabvd.recipe
from tabvd.preprocessing import SDM_OPTIONS, ProcessedMembers

sdm = pytest.importorskip("sdm", reason="needs structured-data-models", exc_type=ImportError)
pytest.importorskip("pandas", reason="needs pandas", exc_type=ImportError)


def supported(version: str) -> bool:
    """0.3.1 (its development builds included) up to, not including, 0.5."""
    major, minor, *rest = version.split(".")
    patch = int(rest[0]) if rest and rest[0].isdigit() else 0
    return (0, 3, 1) <= (int(major), int(minor), patch) < (0, 5)


if not supported(sdm.__version__):
    pytest.skip(f"the oracle needs structured-data-models >=0.3.1,<0.5, found {sdm.__version__}",
                allow_module_level=True)

from sdm_oracle import PERTURBED, SDM_ORDER, OracleMembers, flip_signs, recipe_members  # noqa: E402

KINDS = ("plain", "integers", "outliers", "infinite", "zeros", "missing", "special")
ORDERS = {"sdm": SDM_ORDER, "perturbed": PERTURBED}


def assert_same(name: str, want, got) -> None:
    """Equal lists of tensors: dtype, shape and bits (NaN by position; -0.0 is not 0.0), or of tuples."""
    assert len(want) == len(got), name
    for k, (a, b) in enumerate(zip(want, got)):
        if isinstance(a, tuple):
            assert a == b, (name, k)
            continue
        assert (a.dtype, a.shape) == (b.dtype, b.shape), (name, k)
        a, b = a.contiguous().numpy(), b.contiguous().numpy()
        np.testing.assert_array_equal(a, b, err_msg=f"{name} of member {k}")
        if a.dtype.kind == "f":
            assert np.array_equal(np.signbit(a) & ~np.isnan(a), np.signbit(b) & ~np.isnan(b)), (name, k, "sign")


def compare(X, cat_idx, y, task, members=8, seed=0, rows=None, options=SDM_ORDER, target_step=True, Q=None) -> None:
    settings = dict(options=options, target_step=target_step)
    want = OracleMembers(members, seed, task, **settings).fit(X, y, cat_idx, rows)
    got = ProcessedMembers(members, seed, "cpu", task, **settings).fit(X, y, cat_idx, rows)
    for name in ("x_context", "masks", "y_context", "classes"):
        assert_same(name, getattr(want, name), getattr(got, name))
    Q = queries(X, cat_idx) if Q is None else Q
    for query in (Q, Q[:1]):
        assert_same("transform", want.transform(query), got.transform(query))
    generator = torch.Generator().manual_seed(seed)
    if task == "classification":
        if len({frozenset(c) for c in want.classes}) == 1:
            logits = [5 * torch.randn(33, len(c), generator=generator) for c in want.classes]
            assert_same("class_output", [want.class_output(logits)], [got.class_output(logits)])
    else:
        quantiles = [torch.randn(33, 99, generator=generator) for _ in range(members)]
        assert_same("quantile_output", [want.quantile_output(quantiles)], [got.quantile_output(quantiles)])


def make_table(rng, n, columns, kind="plain", cats=0, card=5):
    """(X float64 (n, columns), cat_idx): numerical columns of mixed scales, the last `cats` columns categorical."""
    X = rng.standard_normal((n, columns)) * 10.0 ** rng.integers(-3, 4, columns)
    X[:, ::4] = np.exp(rng.standard_normal(X[:, ::4].shape))  # skewed, positive
    X[:, 5::6] = -np.abs(X[:, 5::6])
    cat_idx = list(range(columns - cats, columns))
    X[:, cat_idx] = rng.integers(0, card, (n, cats)) * 3 - 4 if cats else 0
    if kind == "integers":
        X = np.round(X.clip(-8, 8))
    if kind == "outliers":
        for j in range(columns - cats):
            X[rng.integers(0, n), j] = [1e6, 1e30, -1e30, 1e-30][j % 4]
    if kind == "infinite":
        X[rng.random(X.shape) < 0.03] = np.inf
        X[rng.random(X.shape) < 0.03] = -np.inf
    if kind == "zeros":
        X[rng.random(X.shape) < 0.5] = 0.0
        X[rng.random(X.shape) < 0.1] = -0.0
    if kind in ("missing", "special"):
        X[rng.random(X.shape) < 0.15] = np.nan
    if kind == "special" and columns >= 4:
        X[:, 0], X[:, 1], X[:, 2] = 7.25, np.nan, 1.5
        X[rng.integers(0, n), 2] = 1.75
        X[:, 3] = np.where(rng.random(n) < 0.5, np.nan, 3.0)  # constant but for missing cells
    return X, cat_idx


def queries(X, cat_idx, rows=40):
    """Rows of X with noise, missing cells, unseen categories and values far outside the range."""
    rng = np.random.default_rng(3)
    Q = X[rng.integers(0, len(X), rows)].copy()
    numerical = np.setdiff1d(np.arange(X.shape[1]), cat_idx)
    Q[:, numerical] *= 1 + 0.1 * rng.standard_normal((rows, len(numerical)))
    far = rng.random(Q.shape)
    for i, value in enumerate((np.nan, 1e30, -1e8, 777.0, np.inf)):
        Q[(far > 0.02 * i) & (far < 0.02 * (i + 1))] = value
    return Q


def targets(rng, n, task, classes=3):
    return rng.permutation(np.arange(n) % classes) if task == "classification" else rng.standard_normal(n) * 40


def subsamples(rng, n, members, cap):
    return np.stack([np.sort(rng.choice(n, cap, replace=False)) for _ in range(members)])


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("kind", KINDS)
def test_cells(kind, order, task):
    """Every kind of cell, by context size and by numerical and categorical columns."""
    rng = np.random.default_rng(1)
    for n in (1, 5, 200):
        for columns, cats, card in ((6, 0, 0), (12, 5, 120), (4, 4, 3), (1, 0, 0)):
            X, cat_idx = make_table(rng, n, columns, kind, cats, card)
            compare(X, cat_idx, targets(rng, n, task, min(3, n)), task, options=ORDERS[order])


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("order", ORDERS)
def test_members_and_seeds(order, task):
    rng = np.random.default_rng(2)
    X, cat_idx = make_table(rng, 80, 10, "special", 5, 7)
    for members in (1, 2, 3, 5, 8, 11):
        for seed in (0, 1, 12345):
            compare(X, cat_idx, targets(rng, 80, task, 5), task, members, seed, options=ORDERS[order])


@pytest.mark.parametrize("order", ORDERS)
def test_counts_and_the_context_cap(order):
    """49 to 52 categories (a count column above 50), whole and capped, where members see fewer of them and keep
    different columns."""
    rng = np.random.default_rng(3)
    X = np.stack([np.arange(520) % card for card in (49, 50, 51, 52)] + [rng.standard_normal(520)] * 2, 1) * 1.0
    X[:, 5] = 1.0
    X[rng.integers(0, 520, 6), 5] = 2.0  # constant for some members
    for task in TASKS:
        for cap in (None, 1, 30, 160, 400):
            for members in (1, 3, 8) if cap else (8,):
                rows = None if cap is None else subsamples(rng, 520, members, cap)
                compare(X, [0, 1, 2, 3], targets(rng, 520, task), task, members, rows=rows, options=ORDERS[order])
    compare(X, [0, 1, 2, 3], targets(rng, 520, "regression"), "regression", rows=subsamples(rng, 520, 8, 160),
            options=ORDERS[order], target_step=False)


@pytest.mark.parametrize("order", ORDERS)
def test_wide_and_long_tables(order):
    """More than the 500 kept columns; more rows than the 8192 knots of the rank option."""
    rng = np.random.default_rng(4)
    for columns in (499, 501, 700):
        X, cat_idx = make_table(rng, 40, columns, "missing", 100, 6)
        compare(X, cat_idx, targets(rng, 40, "regression"), "regression", 3, options=ORDERS[order])
    X, cat_idx = make_table(rng, 9000, 4, "outliers", 1, 70)
    X[:, 1] = np.round(X[:, 1])
    compare(X, cat_idx, targets(rng, 9000, "regression"), "regression", 4, options=ORDERS[order])


@pytest.mark.parametrize("classes", [1, 2, 10, 32])
def test_classes(classes):
    rng = np.random.default_rng(5)
    X, cat_idx = make_table(rng, 90, 5, "missing", 2, 6)
    compare(X, cat_idx, targets(rng, 90, "classification", classes) * 5 - 2, "classification", 9)


@pytest.mark.parametrize("y", [np.full(50, 3.7), 1e7 + np.arange(50.0), np.arange(50) * 1e25, np.arange(50) * 1e-20])
def test_regression_targets(y):
    X, cat_idx = make_table(np.random.default_rng(6), 50, 5, "missing", 2, 6)
    compare(X, cat_idx, y, "regression")
    compare(np.asfortranarray(X), cat_idx, y, "regression")


# --- where sdm itself fails (the module docstring of tabvd.preprocessing) ---

@pytest.mark.parametrize("task", TASKS)
def test_sdm_raises_when_some_members_have_no_numerical_column(task, monkeypatch):
    X = np.zeros((40, 5))
    X[[0, 1, 2], [0, 1, 2]] = 1.0
    X[:, 3:] = np.random.default_rng(0).integers(0, 9, (40, 2))
    rows = subsamples(np.random.default_rng(0), 40, 12, 10)
    y = targets(np.random.default_rng(1), 40, task, 2)
    for case in ((np.array([[0.0], [0.0], [1.0]]), [], np.arange(3) % 2, task, 2, 0, np.array([[0, 1], [0, 2]])),
                 (X[:, :3], [], y, task, 12, 0, rows), (X, [3, 4], y, task, 12, 0, rows)):
        with pytest.raises(RuntimeError, match="unspecified dimension size -1"):
            compare(*case)
        with monkeypatch.context() as patch:  # that one statement of sdm repaired: the rest is compared
            patch.setattr(sdm.processing.FlipSign, "_transform_ensemble", flip_signs)
            compare(*case)


@pytest.mark.parametrize("task", TASKS)
def test_sdm_refuses_the_query_rows_of_a_table_without_columns(task):
    X, y = np.zeros((20, 0)), targets(np.random.default_rng(0), 20, task)
    want = OracleMembers(3, 0, task).fit(X, y)
    got = ProcessedMembers(3, 0, "cpu", task).fit(X, y)
    for name in ("x_context", "masks", "y_context", "classes"):
        assert_same(name, getattr(want, name), getattr(got, name))
    with pytest.raises(ValueError, match="all blocks are 'None'"):
        want.transform(X[:4])
    assert [t.shape for t in got.transform(X[:4])] == [(4, 0)] * 3


# --- the recipes and the estimators ---

@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("cap", [None, 30])
@pytest.mark.parametrize("recipe", ["sdm", "tabvd"])
def test_the_members_of_the_recipes(recipe, cap, task):
    """make_members against sdm's members for the same number of members and the same seed."""
    rng = np.random.default_rng(7)
    X, cat_idx = make_table(rng, 80, 10, "missing", 5, 60)
    X = X.astype(np.float32)
    y, Q = targets(rng, 80, task), queries(X, cat_idx)
    clean = recipe == "tabvd"
    for members, seed in ((2, 0), (5, 3), (8, 12345)):
        rows = None if cap is None else subsamples(rng, 80, members, cap)
        want = recipe_members(recipe, members, seed, task)
        want.fit(X, y, cat_idx, rows[1:] if clean and cap else rows)
        got = tabvd.recipe.make_members(recipe, members, seed, "cpu", task).fit(X, y, cat_idx, rows)
        for name in ("x_context", "masks") + (("y_context", "classes") if task == "classification" else ()):
            assert_same(name, getattr(want, name), getattr(got, name)[clean:])
        assert_same("transform", want.transform(Q), got.transform(Q)[clean:])



def predict(path, task, X, y, Xq, cat_idx, **settings):
    cls = tabvd.TabVDClassifier if task == "classification" else tabvd.TabVDRegressor
    est = cls(tabvd.load_network(path, task), device="cpu", query_chunk=10, **settings).fit(X, y, cat_idx)
    return est.predict_proba(Xq) if task == "classification" else est.predict_quantiles(Xq)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("max_context", [None, 40])
@pytest.mark.parametrize("recipe, options", [("sdm", None), ("tabvd", None), ("tabvd", {
    "target_flip": "alternate", "class_combine": "probabilities", "quantile_combine": "pool"})])
def test_the_estimators(arch_file, task, max_context, recipe, options, monkeypatch):
    """The predictions with the package's own members against those with sdm's members and output step. What sdm runs
    is set here and does not follow the settings that the code under test passes on."""
    X, y, Xq, cat_idx = tiny_table(task, n=120)
    X[:, 3] = np.arange(120) % 55  # a count column
    cat_idx = [*cat_idx, 3]
    for members in (1, 2, 8):
        settings = dict(recipe=recipe, num_estimators=members, recipe_options=options, max_context=max_context,
                        seed=members)
        got = predict(arch_file, task, X, y, Xq, cat_idx, **settings)
        with monkeypatch.context() as patch:
            patch.setattr(tabvd.recipe, "ProcessedMembers",
                          lambda *_, **__: recipe_members(recipe, members, members, task))  # the seed is `members`
            want = predict(arch_file, task, X, y, Xq, cat_idx, **settings)
        np.testing.assert_array_equal(got, want)


def test_the_option_orders():
    assert SDM_OPTIONS == SDM_ORDER and tabvd.recipe.TabVDMembers.OPTION_ORDER == PERTURBED
