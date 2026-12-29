"""The inference recipes (tabvd.recipe): the members of recipe "tabvd", their options, and the output steps. What a
processed view is made of: test_preprocessing.py."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from tiny import TASKS, member_major, network_calls, table
from torch import nn

import tabvd
from tabvd import recipe as recipes
from tabvd.classifier import balanced_subsample, stratified_subsample
from tabvd.preprocessing import ProcessedMembers
from tabvd.recipe import (
    OPTIONS,
    combine_logits,
    combine_quantiles,
    make_members,
    outlier_bounds,
    parse_options,
    parse_recipe,
    prior_shift,
)

ESTIMATORS = {"classification": tabvd.TabVDClassifier, "regression": tabvd.TabVDRegressor}
PROPORTIONAL = {"context_rows": "proportional"}  # above a cap: the rows of the single pass and of recipe "sdm"
FLIP = {"target_flip": "alternate", **PROPORTIONAL}

def build(path, task, **settings):
    return ESTIMATORS[task](tabvd.load_network(path, task), device="cpu", **settings)


def predictions(est, X):
    return est.predict_proba(X) if est.task == "classification" else est.predict_quantiles(X)


def network_outputs(est, X) -> list[torch.Tensor]:
    """What the network returns in every pass of one prediction: (rows, K) each."""
    with network_calls(est.model) as seen:
        predictions(est, X)
    return seen


# --- the clean member ---

@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("max_context", [None, 40])
@pytest.mark.parametrize("categorical", [True, False])
def test_one_member_is_the_single_pass(arch_file, task, max_context, categorical):
    X, y, Xq, cat_idx = table(task)
    settings = dict(max_context=max_context, query_chunk=10)
    cat_idx = cat_idx if categorical else None
    single = build(arch_file, task, **settings).fit(X, y, cat_idx)
    for options in ({}, {name: values[1] for name, values in OPTIONS.items()}):
        one = build(arch_file, task, recipe="tabvd", num_estimators=1, recipe_options={**options, **PROPORTIONAL},
                    **settings)
        one.fit(X, y, cat_idx)
        assert np.array_equal(predictions(one, Xq), predictions(single, Xq))
        assert np.array_equal(one.predict(Xq), single.predict(Xq))


@pytest.mark.parametrize("task", TASKS)
def test_which_members_are_processed(task):
    """One member of recipe "tabvd" runs no preprocessing; N have N - 1 processed views, and those of "sdm" are N."""
    X, y, _, cat_idx = table(task)
    y = np.unique(y, return_inverse=True)[1]
    fitted = {(recipe, n): make_members(recipe, n, 0, "cpu", task).fit(X, y, cat_idx)
              for recipe in ("sdm", "tabvd") for n in (1, 3)}
    assert fitted["tabvd", 1].processed is None
    assert [fitted[key].processed.num_members for key in (("tabvd", 3), ("sdm", 1), ("sdm", 3))] == [2, 1, 3]
    assert fitted["tabvd", 3].standardized == [False, True, True] and fitted["sdm", 3].standardized == [True] * 3
    if task == "regression":  # the targets come from set_targets only
        for members in fitted.values():
            assert members.y_context == []
            z = np.arange(len(X), dtype=np.float64)
            targets = members.set_targets(z).y_context
            assert all(np.array_equal(t.numpy(), sign * z) for t, sign in zip(targets, members.signs, strict=True))
            assert len(members.y_context) == members.num_members
        assert fitted["tabvd", 3].signs == [1.0, -1.0, 1.0] and fitted["sdm", 3].signs == [1.0] * 3  # target_flip


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("cap", [None, 40])
def test_the_processed_views_of_a_recipe(task, cap):
    """The seed, the number of members, the options and the rows that each recipe gives its processed views."""
    X, y, Xq, cat_idx = table(task)
    y = np.unique(y, return_inverse=True)[1]
    rng = np.random.default_rng(0)
    rows = None if cap is None else np.stack([np.sort(rng.permutation(70)[:cap]) for _ in range(5)])
    baseline, own = (make_members(r, 5, 3, "cpu", task).fit(X, y, cat_idx, rows) for r in ("sdm", "tabvd"))
    views = ProcessedMembers(5, 3, "cpu", task, options=("identity", "power", "robust", "rank"))
    perturbed = ProcessedMembers(4, 3, "cpu", task, options=("power", "robust", "rank", "identity"), target_step=False)
    for members, expected, first in ((baseline, views.fit(X, y, cat_idx, rows), 0),
                                     (own, perturbed.fit(X, y, cat_idx, None if cap is None else rows[1:]), 1)):
        pairs = [(members.x_context, expected.x_context), (members.masks, expected.masks),
                 (members.transform(Xq), expected.transform(Xq))]
        if task == "classification":
            pairs.append((members.y_context, expected.y_context))
            assert members.classes[first:] == expected.classes
        for got, want in pairs:
            assert len(got) == 5
            for a, b in zip(got[first:], want, strict=True):
                assert torch.equal(a.nan_to_num(9e9), b.nan_to_num(9e9))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("max_context", [None, 40])
def test_member_0_is_the_single_pass(arch_file, task, max_context):
    X, y, Xq, cat_idx = table(task)
    settings = dict(max_context=max_context, query_chunk=10)
    single = network_outputs(build(arch_file, task, **settings).fit(X, y, cat_idx), Xq)
    ensemble = build(arch_file, task, recipe="tabvd", num_estimators=3, recipe_options=FLIP, **settings)
    members = network_outputs(ensemble.fit(X, y, cat_idx), Xq)
    assert len(single) == 3 and len(members) == 9  # chunks of 10, 10 and 5 rows, three members each
    major = member_major(ensemble.model)  # the order of the passes: member by member, or chunk by chunk
    for chunk in range(3):
        clean, perturbed = (chunk, 3 + chunk) if major else (3 * chunk, 3 * chunk + 1)
        assert torch.equal(members[clean], single[chunk])
        assert not torch.equal(members[perturbed], single[chunk])


# --- the perturbed members ---

def columns(x: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """The columns of a member's table without what is drawn at random: signs removed (of the numerical columns) and
    sorted; the first row says which are categorical."""
    x = torch.cat([mask[None].float(), torch.where(mask, x, x.abs())]).nan_to_num(nan=1e9).numpy()
    return x[:, np.lexsort(x)]


def test_perturbed_members_have_the_features_of_recipe_sdm():
    """Up to the random signs and column orders, perturbed member k has the features of member k of recipe "sdm": the
    same steps, with the transform option k % 4."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(size=(200, 2)), np.exp(2 * rng.normal(size=(200, 1))), np.full((200, 1), 2.0),
                        rng.integers(0, 4, size=(200, 1)), rng.integers(0, 60, size=(200, 1))], axis=1)
    X[3, 0], X[5:9, 1], X[7, 5] = 1e5, np.nan, np.nan
    y = rng.integers(0, 3, size=150)
    baseline, own = (make_members(r, 8, 0, "cpu", "classification").fit(X[:150], y, [4, 5]) for r in ("sdm", "tabvd"))
    queries = baseline.transform(X[150:]), own.transform(X[150:])
    seen = []
    for k in range(1, 8):
        a, b = (columns(torch.cat([m.x_context[k], q[k]]), m.masks[k]) for m, q in zip((baseline, own), queries))
        assert a.shape == (201, 6)  # the constant column dropped, a count column added
        np.testing.assert_array_equal(a, b)
        seen.append(b)
    assert all(np.array_equal(seen[k], seen[k + 4]) for k in range(3))  # options repeat with period 4
    assert not any(np.allclose(seen[i], seen[j]) for i in range(4) for j in range(i))
    assert own.standardized == [False] + [True] * 7 and baseline.standardized == [True] * 8


@pytest.mark.parametrize("task", TASKS)
def test_seeds(tiny_file, task):
    """Two fits of a seed agree; another seed gives other perturbed members and the same member 0."""
    X, y, Xq, cat_idx = table(task)
    a, b, c = (build(tiny_file, task, recipe="tabvd", num_estimators=4, seed=s).fit(X, y, cat_idx) for s in (0, 0, 1))
    again = predictions(a, Xq)
    assert np.array_equal(again, predictions(b, Xq))
    assert np.array_equal(again, predictions(a.fit(X, y, cat_idx), Xq))
    assert not np.array_equal(again, predictions(c, Xq))
    first, other = network_outputs(a, Xq), network_outputs(c, Xq)
    assert [torch.equal(p, q) for p, q in zip(first, other)] == [True, False, False, False]


@pytest.mark.parametrize("task", TASKS)
def test_context_cap(tiny_file, task):
    X, y, Xq, cat_idx = table(task)
    X[:, 0] = np.arange(len(X))  # tells the rows apart
    settings = dict(max_context=40)
    single = build(tiny_file, task, **settings).fit(X, y, cat_idx)
    est = build(tiny_file, task, recipe="tabvd", num_estimators=4, recipe_options=FLIP, **settings).fit(X, y, cat_idx)
    members = est.ensemble_
    assert np.array_equal(members.x_context[0].numpy(), single.X_context_, equal_nan=True)
    assert np.array_equal(members.y_context[0].numpy(), single.y_context_)
    assert np.array_equal(members.rows[0], single.X_context_[:, 0].astype(int))
    assert len({tuple(rows) for rows in members.rows.tolist()}) == 4
    for k in range(1, 4):
        assert len(members.x_context[k]) == len(members.y_context[k]) == 40
        if task == "regression":
            expected = est.standardize(y)[members.rows[k]].astype(np.float32) * (-1) ** k
            assert np.array_equal(members.y_context[k].numpy(), expected)
        else:
            labels = [f"class-{members.classes[k][code]}" for code in members.y_context[k].tolist()]
            assert labels == y[members.rows[k]].tolist()


def test_columns_that_no_member_sees_give_a_warning():
    """In recipe "tabvd" member 0 takes every column."""
    X = np.random.default_rng(0).normal(size=(12, 501)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_members("tabvd", 2, 0, "cpu", "regression").fit(X, X[:, 0])
        make_members("sdm", 2, 0, "cpu", "regression").fit(X, X[:, 0])
    with pytest.warns(RuntimeWarning, match="501 columns are seen by no member: 1 members take 500") as caught:
        make_members("sdm", 1, 0, "cpu", "regression").fit(X, X[:, 0])
    assert caught[0].filename == __file__


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("recipe", ["sdm", "tabvd"])
def test_a_table_of_constant_columns(tiny_file, recipe, task):
    """No processed member keeps a column, and the network still needs one."""
    _, y, Xq, _ = table(task)
    X = np.full((len(y), 3), 2.0)
    est = build(tiny_file, task, recipe=recipe, num_estimators=3).fit(X, y)
    assert [x.shape[1] for x in est.ensemble_.x_context] == [3 if recipe == "tabvd" else 0, 0, 0]
    out = predictions(est, Xq[:, :3])
    assert len(out) == len(Xq) and np.isfinite(out).all()


# --- the mapping of the outputs, on stand-in models ---

class LabelCounts(nn.Module):
    """Class logits that are a known function of the context labels: output j is the share of code j."""
    task, num_outputs = "classification", 8

    def forward(self, src, context_size, *, cat_mask=None, standardized=False, output=None):
        x, y = src
        share = torch.bincount(y[0].long(), minlength=8).float() / context_size
        return share.expand(1, x.shape[1] - context_size, 8)


class TargetQuantiles(nn.Module):
    """The quantiles of the context targets the model is given, for every query row."""
    task, num_outputs = "regression", 9

    def forward(self, src, context_size, *, cat_mask=None, standardized=False, output=None):
        x, y = src
        levels = torch.arange(1, 10, dtype=torch.float64) / 10
        return torch.quantile(y[0].double(), levels).float().expand(1, x.shape[1] - context_size, 9)


@pytest.mark.parametrize("method", OPTIONS["class_combine"])
def test_the_class_codes_are_mapped_back(method):
    X = np.random.default_rng(0).normal(size=(50, 3))
    y = np.repeat([0, 1, 2, 3], [5, 25, 12, 8])
    clf = tabvd.TabVDClassifier(LabelCounts(), device="cpu", recipe="tabvd", num_estimators=5,
                                recipe_options={"class_combine": method}).fit(X, y)
    members = clf.ensemble_
    # the clean member codes class c as c; the four others take every cyclic shift once
    assert members.classes[0] == ("0", "1", "2", "3") and len(set(members.classes[1:])) == 4
    logits = [out[:, :4] for out in clf._member_outputs(X[:2].astype(np.float32))]
    share = torch.tensor([5, 25, 12, 8]) / 50
    assert sum(not torch.equal(out[0], share) for out in logits) == 3
    assert torch.equal(members.member_logits(logits), share.expand(5, 2, 4))
    np.testing.assert_allclose(clf.predict_proba(X[:2]), torch.softmax(share, 0).expand(2, 4).numpy(), rtol=1e-6)


@pytest.mark.parametrize("method", OPTIONS["quantile_combine"])
def test_the_flipped_quantiles_are_mapped_back(method):
    X = np.random.default_rng(0).normal(size=(41, 3))
    y = np.exp(np.linspace(0, 3, 41))  # skewed: its quantiles are not those of -y
    settings = dict(device="cpu", recipe="tabvd", num_estimators=8)
    reg = tabvd.TabVDRegressor(TargetQuantiles(), recipe_options={**FLIP, "quantile_combine": method}, **settings)
    reg.fit(X, y)
    members, z = reg.ensemble_, reg.standardize(y).astype(np.float32)
    assert members.signs == [1.0, -1.0] * 4
    for k in range(8):
        assert np.array_equal(members.y_context[k].numpy(), -z if k in (1, 3, 5, 7) else z)
    outputs = reg._member_outputs(X[:2].astype(np.float32))
    expected = np.quantile(z.astype(np.float64), np.arange(1, 10) / 10)
    assert np.abs(outputs[1].numpy() - expected).max() > 0.1
    np.testing.assert_allclose(members.member_quantiles(outputs).numpy(), np.broadcast_to(expected, (8, 2, 9)),
                               atol=1e-6)
    np.testing.assert_allclose(reg.predict_quantiles(X[:2]), np.broadcast_to(expected, (2, 9)), atol=1e-6)
    default = tabvd.TabVDRegressor(TargetQuantiles(), **settings).fit(X, y).ensemble_
    assert default.signs == members.signs  # "alternate" is the default
    plain = tabvd.TabVDRegressor(TargetQuantiles(), recipe_options={"target_flip": "none"}, **settings).fit(X, y)
    assert plain.ensemble_.signs == [1.0] * 8 and all(np.array_equal(t.numpy(), z) for t in plain.ensemble_.y_context)


# --- the output steps ---

@pytest.mark.parametrize("members", range(1, 11))
def test_the_default_output_steps(members):
    """The mean of the logits, then a softmax; per level the mean without the int(0.2 E) lowest and highest members, as
    in the output steps of recipe "sdm"."""
    values = torch.randn(members, 40, 11, generator=torch.Generator().manual_seed(members))
    cut = members // 5
    ordered = np.sort(np.sort(values.double().numpy(), axis=2), axis=0)[cut : members - cut]
    trimmed = combine_quantiles(values, "trimmed_mean")
    np.testing.assert_allclose(trimmed.numpy(), ordered.mean(0), atol=1e-6)
    scores = np.exp(values.double().numpy().mean(0))
    logits = combine_logits(values, "logits")
    np.testing.assert_allclose(logits.numpy(), scores / scores.sum(1, keepdims=True), atol=1e-6)
    torch.testing.assert_close(combine_logits(values, "probabilities"),
                               sum(torch.softmax(v, -1) for v in values) / members)
    baseline = make_members("sdm", members, 0, "cpu", "regression")
    X = np.random.default_rng(0).normal(size=(20, 3))
    assert torch.equal(baseline.fit(X, X[:, 0]).quantile_output(list(values)), trimmed)
    baseline = make_members("sdm", members, 0, "cpu", "classification").fit(X, np.arange(20) % 11)
    own_codes = [v[:, [int(c) for c in classes]] for v, classes in zip(values, baseline.classes)]
    np.testing.assert_allclose(baseline.class_output(own_codes).numpy(), logits.numpy(), atol=1e-6)


@pytest.mark.parametrize("members", [1, 2, 3, 8])
def test_pool(members):
    values = torch.randn(members, 30, 9, generator=torch.Generator().manual_seed(members))
    pooled = combine_quantiles(values, "pool")
    assert pooled.shape == (30, 9) and pooled.dtype == torch.float32
    assert (pooled.diff(dim=-1) >= 0).all()
    torch.testing.assert_close(pooled.mean(-1), values.mean((0, 2)))
    for row in range(30):
        flat = sorted(values[:, row].flatten().tolist())
        expected = [sum(flat[i * members : (i + 1) * members]) / members for i in range(9)]
        np.testing.assert_allclose(pooled[row].numpy(), expected, rtol=1e-5, atol=1e-7)
    one = values[0].sort(-1).values
    assert torch.equal(combine_quantiles(one.expand(members, 30, 9), "pool"), one)
    if members == 1:
        assert torch.equal(pooled, one)
        X = np.zeros((9, 2))  # a single member's quantiles are returned as the network gave them
        for method in OPTIONS["quantile_combine"]:
            single = make_members("tabvd", 1, 0, "cpu", "regression", quantile_combine=method).fit(X, X[:, 0])
            assert torch.equal(single.quantile_output([values[0]]), values[0])


def test_unknown_combinations_are_refused():
    with pytest.raises(ValueError, match="class_combine"):
        combine_logits(torch.zeros(2, 3, 4), "pool")
    with pytest.raises(ValueError, match="quantile_combine"):
        combine_quantiles(torch.zeros(2, 3, 4), "logits")


# --- the settings ---

def test_recipe_names():
    assert parse_recipe("tabvd", None) == ("tabvd", 8) and parse_recipe("tabvd", 3) == ("tabvd", 3)
    assert recipes.DEFAULT_RECIPE == "tabvd"
    for wrong in (0, 1.5, True):
        with pytest.raises(ValueError, match="num_estimators"):
            parse_recipe("tabvd", wrong)
    with pytest.raises(ValueError, match="no members"):
        make_members("none", 1, 0, "cpu", "regression")


def unequal_classes(n: int = 70) -> np.ndarray:
    """Labels of three classes with 50, 15 and 5 rows, shuffled."""
    y = np.repeat(np.arange(3), [n - 20, 15, 5])
    return np.array([f"class-{c}" for c in np.random.default_rng(1).permutation(y)])


def test_balanced_subsample():
    y = np.random.default_rng(0).permutation(np.repeat(np.arange(4), [5000, 90, 12, 3]))
    for power, n, counts in ((0.0, 1000, [895, 90, 12, 3]), (0.0, 80, [33, 32, 12, 3]), (0.0, 16, [5, 4, 4, 3]),
                             (0.5, 1000, [895, 90, 12, 3]), (0.5, 80, [68, 8, 3, 1]), (1.0, 1000, [980, 17, 2, 1]),
                             (0.5, 4, [1, 1, 1, 1]), (0.0, len(y), [5000, 90, 12, 3])):
        rows = balanced_subsample(y, n, np.random.default_rng(1), power)
        assert len(rows) == n and (np.diff(rows) > 0).all()
        assert np.bincount(y[rows], minlength=4).tolist() == counts
    again = balanced_subsample(y, 80, np.random.default_rng(1), 0.5)
    assert np.array_equal(again, balanced_subsample(y, 80, np.random.default_rng(1), 0.5))
    assert not np.array_equal(again, balanced_subsample(y, 80, np.random.default_rng(2), 0.5))


def test_prior_shift():
    y = np.repeat(np.arange(4), [60, 30, 0, 10])  # class 2 has no rows
    rows = np.array([np.r_[0:10, 60:70, 90:100], np.r_[0:28, 60:61, 90:91]])
    shift = prior_shift(y, rows).numpy()
    assert shift.shape == (2, 4) and shift.dtype == np.float32 and (shift[:, 2] == 0).all()
    assert np.allclose(shift[0], np.log([0.6 * 3, 0.3 * 3, 1.0, 0.1 * 3]))
    assert np.allclose(shift[1], np.log([0.6 * 30 / 28, 0.3 * 30, 1.0, 0.1 * 30]))
    # a member that answers with the class shares of its own rows answers, shifted, with those of the table
    own = torch.log(torch.tensor([[1 / 3, 1 / 3, 1e-9, 1 / 3]]))
    assert torch.allclose(torch.softmax(own + torch.from_numpy(shift[0]), -1), torch.tensor([[0.6, 0.3, 0.0, 0.1]]),
                          atol=1e-6)


@pytest.mark.parametrize("value", OPTIONS["context_rows"])
def test_context_rows(tiny_file, value):
    """Above the cap every member's rows are drawn by context_rows and its logits corrected for the class shares of
    those rows; without a cap the option changes nothing."""
    X, _, Xq, cat_idx = table("classification")
    y = unequal_classes(len(X))
    codes = np.unique(y, return_inverse=True)[1]
    settings = dict(recipe="tabvd", num_estimators=3)
    est = build(tiny_file, "classification", max_context=40, recipe_options={"context_rows": value}, **settings)
    members = est.fit(X, y, cat_idx).ensemble_
    assert members.context_rows == value and members.rows.shape == (3, 40)
    assert len({tuple(rows) for rows in members.rows.tolist()}) == 3
    counts = {"proportional": [30, 8, 2], "sqrt": [23, 12, 5], "balanced": [20, 15, 5]}[value]
    for k, rows in enumerate(members.rows):
        assert np.bincount(codes[rows]).tolist() == counts
        assert np.array_equal(members.y_context[k].numpy() if k == 0 else
                              [int(members.classes[k][int(c)]) for c in members.y_context[k].tolist()], codes[rows])
    plain = build(tiny_file, "classification", max_context=40, recipe_options=PROPORTIONAL, **settings)
    plain.fit(X, y, cat_idx)
    assert np.array_equal(est.predict_proba(Xq), plain.predict_proba(Xq)) == (value == "proportional")
    if value == "proportional":
        assert members.prior_shift is None
        single = build(tiny_file, "classification", max_context=40).fit(X, y, cat_idx)
        assert np.array_equal(members.rows[0], stratified_subsample(codes, 40, tabvd.seeding.keyed_rng(
            single.context_key, single.seed, len(X))))
    else:
        expected = np.log(np.array([50, 15, 5]) / 70 / (np.array(counts) / 40))
        assert np.allclose(members.prior_shift.numpy(), np.tile(expected, (3, 1)), atol=1e-6)
        logits = [torch.randn(4, 3, generator=torch.Generator().manual_seed(k)) for k in range(3)]
        shifted = members.member_logits(logits)
        members.prior_shift = None
        assert torch.allclose(shifted, members.member_logits(logits) + torch.tensor(expected, dtype=torch.float32))
    free = build(tiny_file, "classification", recipe_options={"context_rows": value}, **settings).fit(X, y, cat_idx)
    default = build(tiny_file, "classification", **settings).fit(X, y, cat_idx)
    assert free.ensemble_.rows is None and free.ensemble_.prior_shift is None
    assert np.array_equal(free.predict_proba(Xq), default.predict_proba(Xq))


def test_sdm_rows_are_proportional(tiny_file):
    """Recipe "sdm" keeps the single pass's sampler above the cap, and no correction."""
    X, _, Xq, cat_idx = table("classification")
    y = unequal_classes(len(X))
    est = build(tiny_file, "classification", max_context=40, recipe="sdm", num_estimators=2).fit(X, y, cat_idx)
    codes = np.unique(y, return_inverse=True)[1]
    assert [np.bincount(codes[rows]).tolist() for rows in est.ensemble_.rows] == [[30, 8, 2]] * 2
    assert est.ensemble_.row_power == 1.0 and not hasattr(est.ensemble_, "prior_shift")


@pytest.mark.parametrize("name, value", [(name, value) for name, values in OPTIONS.items() for value in values
                                         if name not in ("context_rows", "outliers")])  # those have tests of their own
def test_every_option_value(tiny_file, name, value):
    """Each value reaches the members; the second one of an option changes the predictions of its task."""
    task = "classification" if name == "class_combine" else "regression"
    X, y, Xq, cat_idx = table(task)
    settings = dict(recipe="tabvd", num_estimators=3)
    est = ESTIMATORS[task].from_pretrained(tiny_file, device="cpu", recipe_options={name: value}, **settings)
    est.fit(X, y, cat_idx)
    assert est.recipe_options == {name: value} and getattr(est.ensemble_, name) == value
    default = build(tiny_file, task, query_pad=256, **settings).fit(X, y, cat_idx)
    assert np.array_equal(predictions(est, Xq), predictions(default, Xq)) == (value == OPTIONS[name][0])


def test_outlier_bounds():
    """Median -+ 20 robust standard deviations of the finite cells; no bounds for a categorical column, a column
    with a zero interquartile range and one without finite cells."""
    x = torch.zeros(9, 5)
    x[:, 0] = torch.arange(9.0)  # quartiles 2, 4, 6
    x[:, 1] = torch.arange(9.0)  # the same, categorical
    x[:, 2] = torch.tensor([0.0, 0, 0, 0, 0, 0, 0, 0, 1e6])  # interquartile range 0
    x[:, 3] = torch.nan
    x[:, 4] = torch.tensor([0.0, 1, 2, 3, 4, torch.nan, torch.inf, -torch.inf, torch.nan])  # finite: quartiles 1, 2, 3
    low, high = outlier_bounds(x, torch.tensor([False, True, False, False, False]))
    reach = recipes.CLIP_SIGMAS / 1.349
    assert torch.allclose(low, torch.tensor([4 - 4 * reach, -torch.inf, -torch.inf, -torch.inf, 2 - 2 * reach]))
    assert torch.allclose(high, torch.tensor([4 + 4 * reach, torch.inf, torch.inf, torch.inf, 2 + 2 * reach]))
    assert low.dtype == high.dtype == torch.float32


@pytest.mark.parametrize("task", TASKS)
def test_member_0_clips_far_outliers(tiny_file, task):
    """outliers="clip": a far cell of a numerical column is clipped in member 0's context and queries; missing cells
    (an infinite one is missing for the estimators), categorical columns and the processed members are left alone.
    "keep": the raw table."""
    X, y, Xq, cat_idx = table(task)
    numeric = next(j for j in range(X.shape[1]) if j not in cat_idx)
    X, Xq = X.copy(), Xq.copy()
    X[0, numeric], X[1, numeric], X[2, numeric], X[3, numeric] = 1e9, -1e9, np.nan, np.inf
    X[0, cat_idx[0]] = 1e9
    Xq[0, numeric], Xq[1, numeric] = 5e8, np.nan
    fits = {value: build(tiny_file, task, recipe="tabvd", num_estimators=3, recipe_options={"outliers": value})
            .fit(X, y, cat_idx) for value in OPTIONS["outliers"]}
    clip, keep = fits["clip"].ensemble_, fits["keep"].ensemble_
    raw = torch.from_numpy(np.where(np.isfinite(X), X, np.nan))
    assert keep.bounds is None and torch.equal(keep.x_context[0].nan_to_num(7.0), raw.nan_to_num(7.0))
    low, high = clip.bounds
    assert torch.isfinite(low[numeric]) and low[cat_idx[0]] == -torch.inf and high[cat_idx[0]] == torch.inf
    own = clip.x_context[0]
    assert own[0, numeric] == high[numeric] < 1e3 and own[1, numeric] == low[numeric] > -1e3
    assert torch.isnan(own[2, numeric]) and torch.isnan(own[3, numeric]) and own[0, cat_idx[0]] == 1e9
    changed = torch.zeros_like(raw, dtype=torch.bool)
    changed[0, numeric] = changed[1, numeric] = True
    assert torch.equal(own[~changed].nan_to_num(7.0), raw[~changed].nan_to_num(7.0))
    query = clip.transform(Xq)[0]
    assert query[0, numeric] == high[numeric] and torch.isnan(query[1, numeric])
    for a, b in zip(clip.x_context[1:], keep.x_context[1:], strict=True):  # the processed members: the same tables
        assert torch.equal(a.nan_to_num(7.0), b.nan_to_num(7.0))
    assert not np.array_equal(predictions(fits["clip"], Xq), predictions(fits["keep"], Xq))
    assert np.isfinite(predictions(fits["clip"], Xq)).all()
    moved = clip.to("cpu")
    assert moved.bounds[0].device.type == "cpu"


@pytest.mark.parametrize("recipe, options, match", [
    ("tabvd", {"flip": "none"}, "unknown name 'flip' in recipe_options"),
    ("tabvd", {"target_flip": "all"}, "target_flip must be one of"),
    ("tabvd", {"class_combine": "pool"}, "class_combine must be one of"),
    ("tabvd", {"quantile_combine": None}, "quantile_combine must be one of"),
    ("tabvd", ["target_flip"], "recipe_options must be None or a dict"),
    ("sdm", {"target_flip": "none"}, "need recipe 'tabvd'"),
    (None, {"target_flip": "none"}, "need recipe 'tabvd'")])
def test_refused_options(tiny_file, recipe, options, match):
    with pytest.raises(ValueError, match=match):
        build(tiny_file, "regression", recipe=recipe, recipe_options=options)
    assert parse_options(recipe, None) == parse_options(recipe, {}) == {}
