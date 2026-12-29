"""The preprocessing ensemble (tabvd.preprocessing) against references written here in float64 numpy, and its draws. It
needs no sdm, so it protects the recipes where test_sdm_parity.py is skipped."""

from __future__ import annotations

import copy
import pickle
from statistics import NormalDist

import numpy as np
import pytest
import torch
from tiny import TASKS

from tabvd import preprocessing as pre
from tabvd.preprocessing import SDM_OPTIONS, ProcessedMembers

N, NAN = 150, np.nan  # context rows of make_table


# --- the references: each takes the context values of a column and returns the fitted map ---

def z_score(context, eps=1e-6):
    values = context[np.isfinite(context)]
    mean, std = values.mean(), values.std()
    return lambda x: np.clip((x - mean) / (std + eps), -100, 100)


def yeo_johnson(x, lam):
    with np.errstate(invalid="ignore"):
        above = np.log1p(x) if abs(lam) < 1e-12 else ((1 + x) ** lam - 1) / lam
        below = -np.log1p(-x) if abs(lam - 2) < 1e-12 else -((1 - x) ** (2 - lam) - 1) / (2 - lam)
    return np.where(x >= 0, above, below)


def log_likelihood(x, lam):
    return -len(x) / 2 * np.log(yeo_johnson(x, lam).var()) + (lam - 1) * (np.sign(x) * np.log1p(np.abs(x))).sum()


def best_lambda(x):
    low, high = -20.0, 22.0
    for _ in range(8):
        grid = np.linspace(low, high, 85)
        i = int(np.argmax([log_likelihood(x, lam) for lam in grid]))
        low, high = grid[max(i - 1, 0)], grid[min(i + 1, 84)]
    return (low + high) / 2


def power(context):
    values = context[~np.isnan(context)]
    lam = best_lambda(values)
    fitted = yeo_johnson(values, lam)
    return lambda x: (yeo_johnson(x, lam) - fitted.mean()) / fitted.std()


def robust(context):
    low, median, high = np.quantile(context[~np.isnan(context)], [0.25, 0.5, 0.75])

    def transform(x):
        x = (x - median) / (high - low if high > low else 1.0)
        return x / np.sqrt(1 + (x / 3) ** 2)
    return transform


def rank(context):
    values = context[~np.isnan(context)]
    knots = np.unique(values)
    middle = [((values < v).sum() + (values <= v).sum()) / (2 * len(values)) for v in knots]
    return lambda x: np.array([NAN if np.isnan(v) else NormalDist().inv_cdf(np.interp(v, knots, middle)) for v in x])


def sigma_clip(context):
    values = context[~np.isnan(context)]
    kept = values[np.abs(values - values.mean()) <= 4 * max(values.std(ddof=1), 1e-6)]
    low, high = (kept.mean() + sign * 4 * max(kept.std(ddof=1), 1e-6) for sign in (-1, 1))
    return lambda x: np.minimum(np.maximum(x, low - np.log1p(np.abs(x))), high + np.log1p(np.abs(x)))


OPTIONS = {"identity": lambda context: lambda x: x, "power": power, "robust": robust, "rank": rank}


def reference(context, query, option):
    """Steps 3 to 6 on one column: (context, query) transformed, or None for a dropped column."""
    if np.isnan(context).all() or (context == context[0]).all():
        return None
    for fit in (z_score, OPTIONS[option], sigma_clip):
        transform = fit(context)
        context, query = transform(context), transform(query)
    return np.concatenate([context, query])


def codes(context, query):
    """The codes and the count column of a categorical column, for context and query rows."""
    values = np.unique(context[~np.isnan(context)])
    code = [np.array([np.flatnonzero(values == v)[0] if v in values else -1 for v in part]) * 1.0
            for part in (context, query)]
    count = [np.log1p([(code[0] == c).sum() for c in part]) for part in code]
    return code, count, len(values)


# --- the tables ---

def make_table(seed=0):
    """(X, cat_idx) with N context rows, then 40 query rows: every kind of column."""
    rng = np.random.default_rng(seed)
    n = N + 40
    X = np.stack([rng.normal(size=n), np.exp(1.5 * rng.normal(size=n)), -5 - 2 * rng.exponential(size=n),
                  np.round(2 * rng.normal(size=n)), rng.normal(size=n), np.full(n, 3.0), np.full(n, NAN),
                  np.where(np.arange(n) < N - 9, 0.0, 1.0), rng.normal(size=n),
                  rng.integers(0, 5, n) * 3.0 - 4, rng.permutation(np.arange(n) % 51), np.arange(n) % 50], axis=1)
    X[3, 0], X[7, 1] = 9.0, 90.0
    X[rng.random(n) < 0.2, 4] = NAN
    X[[5, 6], 8] = np.inf, -np.inf
    X[N:, 6] = 1.0  # missing in every context row
    X[:51, 10] = np.arange(51)
    X[60:66, 9], X[70:75, 10] = NAN, NAN
    X[N + 1], X[N + 2, 9:], X[N + 3, :5] = NAN, 777.0, 1e6  # a missing row, unseen categories, far outside
    return X.astype(np.float32), [9, 10, 11]


def expected_columns(X, cat_idx, option, context=slice(0, N), query=slice(N, None)):
    """(the member's columns up to order and sign, which of them are codes)."""
    X = X.astype(np.float64)
    columns, is_code = [], []
    for j in range(X.shape[1]):
        a, b = X[context, j], X[query, j]
        parts = [(a, b, False)]
        if j in cat_idx:
            code, count, size = codes(a, b)
            parts = [(*code, True)] + ([(*count, False)] if size > 50 else [])
        for a, b, flag in parts:
            column = reference(a, b, option)
            if column is not None:
                columns.append(column)
                is_code.append(flag)
    return columns, is_code


def member_table(members, k, query):
    return torch.cat([members.x_context[k], query[k]]).numpy().astype(np.float64)


def places(table, columns, **tolerance):
    """For every expected column: (its place in the table, its sign); every column of the table is used once."""
    assert table.shape[1] == len(columns)
    found = []
    for i, column in enumerate(columns):
        matches = [(j, sign) for j in range(table.shape[1]) for sign in (1, -1)
                   if np.allclose(table[:, j], sign * column, equal_nan=True, **tolerance)]
        assert len(matches) == 1, f"column {i}: {matches}"
        found += matches
    assert len({j for j, _ in found}) == len(columns)
    return found


def wide(n, columns, seed=0):
    return np.random.default_rng(seed).normal(size=(n, columns)).astype(np.float32)


def fit(X, y=None, members=8, seed=0, task="regression", **settings):
    y = np.random.default_rng(1).normal(size=len(X)) if y is None else y
    fit_settings = {name: settings.pop(name) for name in ("cat_idx", "rows") if name in settings}
    return ProcessedMembers(members, seed, "cpu", task, **settings).fit(X, y, **fit_settings)


def tensors(members, X):
    return [*members.x_context, *members.masks, *members.y_context, *members.transform(X)]


def same(a, b):
    return len(a) == len(b) and all(s.dtype == t.dtype and np.array_equal(s.numpy(), t.numpy(), equal_nan=True)
                                    for s, t in zip(a, b))


# --- the features ---

@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("options", [SDM_OPTIONS, ("power", "robust", "rank", "identity"), ("rank", "power")])
def test_members_against_the_reference(options, capped):
    """All steps of every member: values, dropped columns, codes, count columns, masks, missing cells; member k has the
    option k % len(options), and its statistics come from its own context rows."""
    X, cat_idx = make_table()
    rows = np.stack([np.sort(np.random.default_rng(k).choice(N, 110, replace=False)) for k in range(6)])
    members = fit(X[:N], members=6, options=options, cat_idx=cat_idx, rows=rows if capped else None)
    query = members.transform(X[N:])
    signs = []
    for k in range(6):
        context = rows[k] if capped else slice(0, N)
        columns, is_code = expected_columns(X, cat_idx, options[k % len(options)], context)
        table = member_table(members, k, query)
        assert members.x_context[k].dtype == query[k].dtype == torch.float32
        found = places(table, columns, rtol=2e-4, atol=2e-4)
        mask = members.masks[k].numpy()
        assert [bool(mask[j]) for j, _ in found] == is_code
        assert all(sign == 1 for (_, sign), column in zip(found, is_code) if column)
        signs += [sign for (_, sign), column in zip(found[:7], is_code) if not column]
        if not capped:
            assert table.shape[1] == 7 + 3 + 1  # two numerical columns dropped; one count column, of 51 categories
    assert {1, -1} == set(signs)


def test_z_score_statistics():
    """The scale is the population standard deviation plus eps, over the finite cells; the result is clamped."""
    x = np.random.default_rng(0).normal(3, 7, size=(20_000, 2))
    x[0, 0], x[1, 1], x[2, 1] = 1e9, NAN, np.inf
    mean, scale = (t[0, 0].numpy() for t in pre.standardize_fit(torch.from_numpy(x)[None], 1e-2))
    for j in range(2):
        values = x[np.isfinite(x[:, j]), j]
        np.testing.assert_allclose([mean[j], scale[j]], [values.mean(), values.std() + 1e-2], rtol=1e-12)
    members = fit(x, options=("identity",), members=1)
    largest = members.x_context[0].abs().nan_to_num().max()
    assert 4 < largest <= 100  # clamped to 100 by the z-score, then again by the sigma clip
    steps = pre._NumericalSteps(("identity",))
    tables = pre._Tables([torch.from_numpy(x)[None]], [((0, "value"), (1, "value"))], [(0, 0)])
    out = steps.standardize(tables, True).data[0]
    assert float(out[0, 0, 0]) == 100.0 and float(out[0, 2, 1]) == 100.0 and out[0, 1, 1].isnan()
    small = np.random.default_rng(1).normal(scale=1e-9, size=(200, 1)).astype(np.float32)  # eps outweighs its spread
    expected = z_score(small[:, 0].astype(np.float64))(small[:, 0])
    assert np.abs(expected).max() < 0.01
    out = fit(small, options=("identity",), members=1).x_context[0][:, 0].abs().numpy()
    np.testing.assert_allclose(out, np.abs(expected), rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("lam", [-1.5, 0.0, 0.7, 1.0, 2.0, 3.2])
def test_yeo_johnson(lam):
    x = np.linspace(-6, 6, 41)
    out = pre._yeo_johnson(torch.from_numpy(x)[:, None], torch.tensor([[lam]], dtype=torch.float64))
    np.testing.assert_allclose(out[:, 0].numpy(), yeo_johnson(x, lam), rtol=1e-9, atol=1e-12)


def test_the_chosen_lambda_maximizes_the_likelihood():
    rng = np.random.default_rng(0)
    x = np.stack([rng.normal(size=300), np.exp(rng.normal(size=300)), -rng.exponential(size=300),
                  rng.exponential(size=300) ** 2 - 1], axis=1)
    x[5, 0] = NAN
    lambdas, mean, scale = (t[0, 0].numpy() for t in pre.power_fit(torch.from_numpy(x)[None]))
    for j in range(4):
        values = x[~np.isnan(x[:, j]), j]
        best = log_likelihood(values, lambdas[j])
        assert all(best >= log_likelihood(values, lam) - 1e-9 for lam in np.linspace(-3, 5, 801))
        fitted = yeo_johnson(values, lambdas[j])
        np.testing.assert_allclose([mean[j], scale[j]], [fitted.mean(), fitted.std()], rtol=1e-9, atol=1e-12)
    assert len(set(np.round(lambdas, 2))) == 4


def test_the_power_option_at_its_limits():
    """The search interval of -x mirrors that of x at lambda 1, the transform of 20 times the largest value is finite
    inside it, a column of one value keeps lambda 1 and scale 1, and a far query cell stays finite."""
    x = torch.from_numpy(np.exp(np.random.default_rng(0).normal(size=(50, 3)) * [1, 3, 9]))[None]
    low, high = pre._yeo_johnson_bounds(x)
    mirrored = pre._yeo_johnson_bounds(-x)
    assert torch.equal(mirrored[0], 2 - high) and torch.equal(mirrored[1], 2 - low) and (low < high).all()
    largest = 20 * x.amax(dim=-2, keepdim=True)
    assert all(pre._yeo_johnson(largest, bound).isfinite().all() for bound in (low, high))
    lambdas, _, scale = pre.power_fit(torch.full((1, 30, 1), 0.1, dtype=torch.float64))
    assert lambdas.item() == scale.item() == 1.0
    far = torch.tensor([[[1e300], [-1e300]]], dtype=torch.float64)
    one = torch.ones(1, 1, 1, dtype=torch.float64)
    assert pre.power_apply(far, 3 * one, 0 * one, one).isfinite().all()


def test_robust_scale():
    x = np.random.default_rng(0).normal(size=(101, 3)) ** 3
    x[:80, 1] = 2.0  # quantiles 25% and 75% equal: scale 1
    x[4, 2] = NAN
    data = torch.from_numpy(x)[None]
    out = pre.robust_apply(data, *pre.robust_fit(data))[0].numpy()
    np.testing.assert_allclose(out, np.stack([robust(x[:, j])(x[:, j]) for j in range(3)], 1), rtol=1e-9, atol=1e-12)
    assert np.nanmax(np.abs(out)) < 3 < np.nanmax(np.abs(x))
    one = torch.ones(1, 1, 1, dtype=torch.float64)
    far = pre.robust_apply(torch.tensor([[[1e300], [-1e300]]], dtype=torch.float64), 0 * one, one)
    np.testing.assert_allclose(far[0, :, 0].numpy(), [3, -3])  # the square of the cell would overflow


def test_rank_gaussian_on_a_small_column():
    data = torch.tensor([10.0, 20.0, 20.0, 40.0, NAN], dtype=torch.float64)[None, :, None]
    statistics = pre.rank_fit(data)
    # mid-ranks (L + R) / 2N of 10, 20, 40: 1/8, 4/8, 7/8; 30 is halfway between the last two
    query = torch.tensor([10.0, 20.0, 40.0, 30.0, -5.0, 99.0, NAN], dtype=torch.float64)[None, :, None]
    out = pre.rank_apply(query, *statistics)[0, :, 0].numpy()
    expected = [NormalDist().inv_cdf(p) for p in (1 / 8, 4 / 8, 7 / 8, 11 / 16, 1 / 8, 7 / 8)]
    np.testing.assert_allclose(out, [*expected, NAN], atol=1e-12)


def test_rank_gaussian_above_the_knots():
    """More rows than knots: up to 8192 distinct values are exact, more are interpolated closely."""
    rng = np.random.default_rng(0)
    x = np.stack([rng.integers(0, 50, 9000) * 1.0, rng.normal(size=9000)], axis=1)
    data = torch.from_numpy(x)[None]
    values, probabilities = pre.rank_fit(data)
    assert values.shape == probabilities.shape == (1, 2, 8192)
    # the distinct values, padded with the last one; or the rows closest to evenly spaced normal quantiles
    assert np.array_equal(values[0, 0].numpy(), np.arange(8192).clip(max=49))
    middle = (np.arange(9000) + 0.5) / 9000
    levels = [NormalDist().cdf(z) for z in np.linspace(*(NormalDist().inv_cdf(p) for p in middle[[0, -1]]), 8192)]
    closest = [int(np.abs(middle - level).argmin()) for level in levels]
    assert np.array_equal(values[0, 1].numpy(), np.sort(x[:, 1])[closest])
    np.testing.assert_allclose(probabilities[0, 1].numpy(), middle[closest], rtol=1e-12)
    query = np.quantile(x, np.linspace(0, 1, 60), axis=0)
    out = pre.rank_apply(torch.from_numpy(query)[None], values, probabilities)[0].numpy()
    np.testing.assert_allclose(out[:, 0], rank(x[:, 0])(query[:, 0]), atol=1e-9)
    np.testing.assert_allclose(out[:, 1], rank(x[:, 1])(query[:, 1]), atol=1e-3)


def test_sigma_clip():
    x = np.random.default_rng(0).normal(size=(500, 2))
    x[0, 0], x[1, 0], x[2, 1] = 50.0, -300.0, NAN
    data = torch.from_numpy(x)[None]
    out = pre.clip_sigma_apply(data, *pre.clip_sigma_fit(data))[0].numpy()
    np.testing.assert_allclose(out, np.stack([sigma_clip(x[:, j])(x[:, j]) for j in range(2)], 1), rtol=1e-9)
    assert 4 < out[0, 0] < 20 and -20 < out[1, 0] < -4 and np.array_equal(out[2:, 0], x[2:, 0])
    x = np.r_[1.0, np.tile([0.07, -0.07], 9)]  # 1.0 lies between 4 sample and 4 population std from the mean
    assert 4 * x.std() < 1 - x.mean() < 4 * x.std(ddof=1)
    out = pre.clip_sigma_fit(torch.from_numpy(x)[None, :, None])
    np.testing.assert_allclose([t.item() for t in out], x.mean() + np.array([-4, 4]) * x.std(ddof=1), rtol=1e-12)


def test_dropped_columns():
    """A constant column and one without a value go; one that is constant but for missing cells stays, and so does
    every column of a single context row."""
    X = np.stack([np.full(20, 7.0), np.full(20, NAN), np.r_[NAN, np.full(19, 3.0)], np.arange(20.0)], axis=1)
    assert pre.informative_columns(torch.from_numpy(X)[None]).tolist() == [[False, False, True, True]]
    members = fit(X, members=3)
    assert [t.shape for t in members.x_context] == [(20, 2)] * 3
    assert [t.shape[1] for t in fit(X[1:2], members=2).x_context] == [4, 4]
    assert [t.shape[1] for t in fit(X, members=2, cat_idx=[0, 1, 3]).x_context] == [2, 2]


@pytest.mark.parametrize("categories, width", [(6, 1), (49, 1), (50, 1), (51, 2), (52, 2)])
def test_count_columns(categories, width):
    x = (np.arange(200) % categories).astype(np.float32)[:, None]
    members = fit(x, members=4, cat_idx=[0])
    assert [t.shape for t in members.x_context] == [(200, width)] * 4
    assert [int(m.sum()) for m in members.masks] == [1] * 4


def test_unseen_and_missing_categories_have_code_minus_one():
    x = np.array([5.0, 9.0, 5.0, 7.0, NAN, 9.0], dtype=np.float32)[:, None]
    members = fit(x, members=1, options=("identity",), cat_idx=[0])
    code = np.array([0.0, 2.0, 0.0, 1.0, -1.0, 2.0])
    np.testing.assert_allclose(members.x_context[0][:, 0].numpy(), (code - code.mean()) / code.std(), rtol=1e-5)
    query = members.transform(np.array([[9.0], [8.0], [NAN], [-1.0]]))[0][:, 0].numpy()
    np.testing.assert_allclose(query, (np.array([2, -1, -1, -1]) - code.mean()) / code.std(), rtol=1e-5)


# --- signs and columns ---

def test_signs():
    """Every numerical column of every member is negated with probability 1/2; codes and counts never are."""
    rng = np.random.default_rng(0)
    X = np.concatenate([wide(120, 30), rng.integers(0, 4, (120, 5)), (np.arange(120) % 70)[:, None]], 1)
    X = X.astype(np.float32)
    members = fit(X, members=8, options=("identity",), cat_idx=range(30, 36))
    columns, is_code = expected_columns(X, range(30, 36), "identity", slice(None), slice(0, 0))
    assert len(columns) == 37 and sum(is_code) == 6
    signs = np.array([[sign for _, sign in places(x.numpy().astype(np.float64), columns, atol=1e-4)]
                      for x in members.x_context])
    assert (signs[:, 30:] == 1).all()
    assert 85 <= (signs[:, :30] == -1).sum() <= 155  # of 240, 4.5 standard deviations around the half
    assert len({tuple(row) for row in signs}) == 8


@pytest.mark.parametrize("width", [2, 7, 12])
def test_the_column_orders_are_a_latin_design(width):
    """Members k < width hold different columns at every place; member width + k has the order of member k."""
    X = wide(40, width)
    members = fit(X, members=width + 3, options=("identity",))
    columns, _ = expected_columns(X, [], "identity", slice(None), slice(0, 0))
    order = np.empty((width + 3, width), dtype=int)
    for k, table in enumerate(members.x_context):
        for column, (place, _) in enumerate(places(table.numpy().astype(np.float64), columns, atol=1e-4)):
            order[k, place] = column
    for place in range(width):
        assert sorted(order[:width, place]) == list(range(width))
    assert np.array_equal(order[width : width + min(3, width)], order[: min(3, width)])


def expected_draws(seed, classes, members, target_signs, numerical, width):
    """The random choices as the module docstring words them: (class offsets, signs (members, numerical), per member the
    permutation of its columns). They are drawn here with the same torch calls, because the numbers behind a seed differ
    between builds of torch."""
    generator = torch.Generator().manual_seed(seed)

    def flips(n):
        return (1 - 2 * torch.empty((1, n), dtype=torch.float64).bernoulli_(0.5, generator=generator))[0].numpy()

    offsets = []
    while classes > 1 and len(offsets) < members:
        offsets += torch.randperm(classes, generator=generator).tolist()
    if target_signs:
        for _ in range(members):
            torch.empty((1, 1), dtype=torch.float32).bernoulli_(0.5, generator=generator)
    signs = np.stack([flips(numerical) for _ in range(members)])
    a, b = (torch.randperm(width, generator=generator).tolist() for _ in range(2))
    orders = [[a[(k - b[i]) % width] for i in range(width)] for k in range(members)]
    return offsets[:members], signs, orders


@pytest.mark.parametrize("seed", [0, 5])
@pytest.mark.parametrize("case", ["classification", "regression", "no target step"])
def test_the_draws(case, seed):
    """Which class offset, signs and columns every member gets: the draws, their order, and how each is used."""
    rng = np.random.default_rng(0)
    X = np.concatenate([wide(120, 6), rng.integers(0, 4, (120, 1)), (np.arange(120) % 70)[:, None]], 1)
    X = X.astype(np.float32)
    y = rng.permutation(np.arange(120) % 5)
    task = "classification" if case == "classification" else "regression"
    members = fit(X, y, members=7, seed=seed, task=task, options=("identity",), cat_idx=[6, 7],
                  target_step=case != "no target step")
    offsets, signs, orders = expected_draws(seed, 5 if task == "classification" else 1, 7, case == "regression", 6, 9)
    columns, is_code = expected_columns(X, [6, 7], "identity", slice(None), slice(0, 0))
    assert is_code == [False] * 6 + [True, True, False]
    table = np.stack(columns, 1)[:, [0, 1, 2, 3, 4, 5, 8, 6, 7]]  # numerical, count columns, codes
    for k in range(7):
        view = np.concatenate([table[:, :6] * signs[k], table[:, 6:]], 1)[:, orders[k]]
        np.testing.assert_allclose(members.x_context[k].numpy(), view, atol=1e-4)
        assert members.masks[k].tolist() == [place > 6 for place in orders[k]]
        if task == "classification":
            assert members.y_context[k].tolist() == ((y - offsets[k]) % 5).tolist()


def test_the_first_500_columns_are_kept():
    X = wide(30, 620)
    members = fit(X, members=2, options=("identity",), target_step=False)
    _, signs, orders = expected_draws(0, 1, 2, False, 620, 620)
    table = np.stack(expected_columns(X, [], "identity", slice(None), slice(0, 0))[0], 1)
    for k in range(2):
        np.testing.assert_allclose(members.x_context[k].numpy(), (table * signs[k])[:, orders[k][:500]], atol=1e-4)


@pytest.mark.parametrize("width, kept", [(499, 499), (500, 500), (501, 500), (640, 500)])
def test_at_most_500_columns(width, kept):
    members = fit(wide(12, width), members=2)
    assert [t.shape for t in members.x_context] == [(12, kept)] * 2 and [len(m) for m in members.masks] == [kept] * 2
    assert [t.shape for t in members.transform(wide(3, width, 1))] == [(3, kept)] * 2


# --- targets ---

def test_class_shifts():
    """code = (class - offset) mod K, one offset per member; every offset appears before one repeats."""
    y = np.random.default_rng(0).permutation(np.arange(60) % 5) * 10 - 7  # any ids
    members = fit(wide(60, 3), y, members=13, task="classification")
    offsets = []
    for codes_of_member, classes in zip(members.y_context, members.classes, strict=True):
        assert codes_of_member.dtype == torch.int64
        assert [int(classes[c]) for c in codes_of_member] == y.tolist()
        offset = {(rank_ - c) % 5 for rank_, c in zip(((y + 7) // 10).tolist(), codes_of_member.tolist())}
        assert len(offset) == 1
        offsets += offset
    assert sorted(offsets[:5]) == sorted(offsets[5:10]) == [0, 1, 2, 3, 4] and len(set(offsets[10:])) == 3
    single = fit(wide(9, 3), np.zeros(9, dtype=int), task="classification")
    assert single.classes == [("0",)] * 8 and all((c == 0).all() for c in single.y_context)


def test_regression_targets():
    X, y = wide(50, 3), 7 + 3 * np.random.default_rng(3).normal(size=50)
    members = fit(X, y, members=16)
    z = (y - y.mean()) / y.std()
    signs = [1 if np.allclose(t, z, atol=1e-5) else -1 if np.allclose(t, -z, atol=1e-5) else 0
             for t in members.y_context]
    assert set(signs) == {1, -1}
    # without the target step nothing is drawn for the targets, as for a single class
    without, one_class = fit(X, y, target_step=False), fit(X, np.zeros(50, dtype=int), task="classification")
    assert without.y_context == [] and same(without.x_context, one_class.x_context)
    assert not same(without.x_context, fit(X, y).x_context)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("y", [np.arange(20) * 1e40, np.arange(20) * 1e300, np.full(20, 5.0)])
def test_unusual_regression_targets_neither_warn_nor_change_the_features(y):
    X = wide(20, 4)
    assert same(fit(X, y).x_context, fit(X, np.arange(20.0)).x_context)


# --- the object ---

@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("capped", [False, True])
def test_seeds_generators_and_copies(task, capped):
    """A seed repeats its result, another seed gives another one, the global generators are neither read nor moved;
    a pickled, copied or moved object predicts the same."""
    X, cat_idx = make_table()
    y = np.arange(N) % 3
    rows = np.stack([np.sort(np.random.default_rng(k).choice(N, 90, replace=False)) for k in range(5)])
    settings = dict(members=5, task=task, cat_idx=cat_idx, rows=rows if capped else None)
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
    members = fit(X[:N], y, **settings)
    result = tensors(members, X[N:])
    assert torch.equal(torch_state, torch.get_rng_state())
    assert np.array_equal(numpy_state[1], np.random.get_state()[1]) and numpy_state[2] == np.random.get_state()[2]
    torch.rand(3)
    np.random.rand(3)
    assert same(result, tensors(fit(X[:N], y, **settings), X[N:]))
    assert not same(members.x_context, fit(X[:N], y, seed=1, **settings).x_context)
    for other in (pickle.loads(pickle.dumps(members)), copy.deepcopy(members), members.to("cpu")):
        assert same(result, tensors(other, X[N:]))
    assert members.to("meta") is members and members.device == torch.device("meta")
    kept = [members.x_context, members.masks, members.y_context, members.signs, members.columns,
            members.numerical.state["standardize"], members.categorical.state["clip_sigma"],
            members.categories.lookup]
    assert all(t.is_meta for part in kept for item in part for t in (item if isinstance(item, tuple) else [item]))


def test_refused_arguments():
    with pytest.raises(ValueError, match="task must be"):
        ProcessedMembers(2, 0, "cpu", "ranking")
    with pytest.raises(ValueError, match="num_members must be positive"):
        ProcessedMembers(0, 0, "cpu", "regression")
    with pytest.raises(ValueError, match="options must be"):
        ProcessedMembers(2, 0, "cpu", "regression", options=("identity", "log"))
    X = wide(10, 3)
    with pytest.raises(ValueError, match="one value for each"):
        fit(X, np.zeros(9))
    with pytest.raises(ValueError, match="cat_idx"):
        fit(X, cat_idx=[3])
    with pytest.raises(ValueError, match="context rows of 8 members"):
        fit(X, rows=np.zeros((7, 4), dtype=int))


# --- the output steps ---

@pytest.mark.parametrize("members", [1, 2, 3, 8])
def test_class_output(members):
    y = np.arange(40) % 4
    own = fit(wide(40, 3), y, members=members, task="classification")
    scores = np.random.default_rng(0).normal(size=(members, 9, 4))  # by class
    logits = [torch.tensor(scores[k][:, [int(c) for c in own.classes[k]]], dtype=torch.float32)
              for k in range(members)]
    expected = np.exp(scores.mean(0))
    np.testing.assert_allclose(own.class_output(logits).numpy(), expected / expected.sum(1, keepdims=True), rtol=1e-5)
    with pytest.raises(ValueError, match="expected 4 logits"):
        own.class_output([out[:, :3] for out in logits])


@pytest.mark.parametrize("members, cut", [(1, 0), (2, 0), (4, 0), (5, 1), (8, 1), (10, 2)])
def test_quantile_output(members, cut):
    own = fit(wide(40, 3), members=members)
    values = np.random.default_rng(0).normal(size=(members, 9, 11)).astype(np.float32)
    ordered = np.sort(np.sort(values, axis=2), axis=0)
    out = own.quantile_output([torch.from_numpy(v) for v in values])
    np.testing.assert_allclose(out.numpy(), ordered[cut : members - cut].mean(0), rtol=1e-4, atol=1e-6)


# --- where sdm raises and this module gives a result ---

@pytest.mark.parametrize("task", TASKS)
def test_some_members_without_a_numerical_column(task):
    X = np.array([[0.0], [0.0], [1.0]])
    members = fit(X, np.arange(3) % 2, members=2, task=task, rows=np.array([[0, 1], [0, 2]]))
    assert [t.shape for t in members.x_context] == [(2, 0), (2, 1)]
    assert [t.shape for t in members.transform(X)] == [(3, 0), (3, 1)]
    np.testing.assert_allclose(members.x_context[1].abs().numpy(), 1.0, atol=0.5)
    X = np.concatenate([X, [[4.0], [5.0], [5.0]]], axis=1)  # with a categorical column that every member keeps
    members = fit(X, np.arange(3) % 2, members=2, task=task, cat_idx=[1], rows=np.array([[0, 1], [0, 2]]))
    assert [t.shape for t in members.transform(X)] == [(3, 1), (3, 2)]
    assert [int(m.sum()) for m in members.masks] == [1, 1]


@pytest.mark.parametrize("task", TASKS)
def test_a_table_without_columns(task):
    members = fit(np.zeros((10, 0)), np.arange(10) % 2, members=3, task=task)
    assert [t.shape for t in members.x_context] == [(10, 0)] * 3
    assert [(t.shape, t.dtype) for t in members.transform(np.zeros((4, 0)))] == [((4, 0), torch.float32)] * 3


def test_the_default_dtype_does_not_matter():
    X, cat_idx = make_table()
    result = tensors(fit(X[:N], cat_idx=cat_idx), X[N:])
    torch.set_default_dtype(torch.float64)
    try:
        assert same(result, tensors(fit(X[:N], cat_idx=cat_idx), X[N:]))
    finally:
        torch.set_default_dtype(torch.float32)
