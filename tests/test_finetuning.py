"""The fine-tuning wrappers on tiny random networks, and (with TABVD_WEIGHTS set) one epoch of a released model."""

from __future__ import annotations

import copy
import logging
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tiny import TASKS, TINY_NETWORKS, write_tiny

import tabvd
from tabvd.finetuning import FinetunedTabVDClassifier, FinetunedTabVDRegressor, base
from tabvd.finetuning.base import lr_factor
from tabvd.recipe import SdmMembers, make_members, member_inputs

WEIGHTS = os.environ.get("TABVD_WEIGHTS")
WRAPPERS = {"classification": FinetunedTabVDClassifier, "regression": FinetunedTabVDRegressor}
FLIP = {"target_flip": "alternate"}
ESTIMATORS = {"classification": tabvd.TabVDClassifier, "regression": tabvd.TabVDRegressor}


@pytest.fixture(autouse=True)
def four_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(min(4, before))
    yield
    torch.set_num_threads(before)


def learnable(task: str, n: int = 120, seed: int = 0):
    """(X, y) with a signal in column 0, a categorical column 1 and a few missing cells; labels are strings."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    X[:, 1] = rng.integers(0, 4, size=n)
    if task == "classification":
        y = np.where(X[:, 0] > 0.4, "high", np.where(X[:, 0] < -0.4, "low", "mid"))
    else:
        y = 50.0 + 7.0 * X[:, 0].astype(np.float64)
    X[rng.random(n) < 0.05, 2] = np.nan
    return X, y


def wrapper(task: str, path, **settings):
    """A wrapper with cheap settings: the CPU, single-pass predictions and raw-view training steps (recipe None), a
    few epochs."""
    return WRAPPERS[task](path, **{**dict(device="cpu", recipe=None, epochs=3, learning_rate=1e-3), **settings})


def output(estimator, X):
    return estimator.predict_proba(X) if hasattr(estimator, "predict_proba") else estimator.predict_quantiles(X)


def same_weights(model, other) -> bool:
    a, b = model.state_dict(), other.state_dict()
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("task", TASKS)
def test_the_training_loss_falls(tiny_file, task):
    X, y = learnable(task)
    ft = wrapper(task, tiny_file, epochs=40, learning_rate=5e-3, validation_fraction=None, lr_schedule=None)
    ft.fit(X, y, cat_idx=[1])
    losses = [h["train_loss"] for h in ft.history_]
    assert len(losses) == 40 and ft.n_skipped_steps_ == 0
    assert np.mean(losses[-5:]) < np.mean(losses[:5]) - 0.1
    before = tabvd.load_network(tiny_file, task)
    frozen = {k for k, p in before.named_parameters() if not p.requires_grad}
    after = ft.model_.state_dict()
    assert not same_weights(ft.model_, before)
    assert frozen and all(torch.equal(after[k], before.state_dict()[k]) for k in frozen)


@pytest.mark.parametrize("task", TASKS)
def test_validation_keeps_the_best_weights(tiny_file, task):
    """A run ends with the weights of its best epoch: the same run cut after that epoch ends with the same ones."""
    X, y = learnable(task)
    settings = dict(learning_rate=5e-3, lr_schedule=None, patience=3, validation_fraction=0.25, min_delta=0.0)
    ft = wrapper(task, tiny_file, epochs=12, **settings).fit(X, y)
    metrics = [h["metric"] for h in ft.history_]
    assert ft.best_metric_ == min(metrics) and metrics.index(min(metrics)) == ft.best_epoch_ > 0
    cut = wrapper(task, tiny_file, epochs=ft.best_epoch_, **settings).fit(X, y)
    assert same_weights(ft.model_, cut.model_)


@pytest.mark.parametrize("task", TASKS)
def test_a_harmful_learning_rate_returns_the_pretrained_weights(tiny_file, task, tmp_path):
    X, y = learnable(task)
    # weights that fit the table first: a random network is bad enough for any update to help
    path = tmp_path / "pretrained.safetensors"
    wrapper(task, tiny_file, epochs=40, learning_rate=5e-3, validation_fraction=None).fit(X, y).save(path)
    settings = dict(epochs=20, learning_rate=10.0, patience=2, lr_schedule=None)
    ft = wrapper(task, path, **settings).fit(X, y)
    assert ft.best_epoch_ == 0 and len(ft.history_) == 3  # epoch 0 and `patience` epochs
    assert same_weights(ft.model_, tabvd.load_network(path, task))
    last = wrapper(task, path, early_stopping=False, **{**settings, "epochs": 4}).fit(X, y)
    assert len(last.history_) == 5 and not same_weights(last.model_, ft.model_)


@pytest.mark.parametrize("task", TASKS)
def test_saved_files_predict_the_same(tiny_file, task, tmp_path):
    X, y = learnable(task)
    ft = wrapper(task, tiny_file, recipe="sdm", num_estimators=3, epochs=2, min_delta=0.0)
    ft.fit(X, y, cat_idx=[1], output_dir=tmp_path / "out")
    config = ft.save(tmp_path / "tuned.safetensors")
    assert (config["name"], config["tasks"], config["precision"]) == ("tiny-finetuned", [task], "fp32")
    assert ft.save(tmp_path / "named.safetensors", name="mine")["name"] == "mine"
    with pytest.raises(FileExistsError):
        ft.save(tmp_path / "tuned.safetensors")
    loaded = ESTIMATORS[task].from_pretrained(tmp_path / "tuned.safetensors", device="cpu", recipe="sdm",
                                              num_estimators=3)
    loaded.fit(X, y, cat_idx=[1])
    np.testing.assert_array_equal(output(loaded, X[:20]), output(ft, X[:20]))
    np.testing.assert_array_equal(loaded.predict(X[:20]), ft.predict(X[:20]))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["best.safetensors", "last.safetensors"]
    best = tabvd.load_network(tmp_path / "out" / "best.safetensors", task)
    assert same_weights(best, ft.model_)  # early stopping restores the weights of best.safetensors


@pytest.mark.parametrize("task", TASKS)
def test_without_validation_the_last_weights_are_kept(tiny_file, task, tmp_path):
    X, y = learnable(task)
    seen = []
    ft = wrapper(task, tiny_file, validation_fraction=0, callback=seen.append).fit(X, y, output_dir=tmp_path)
    assert [h["epoch"] for h in ft.history_] == [1, 2, 3] and seen == ft.history_
    assert all(h["metric"] is None and h["best_metric"] is None for h in ft.history_)
    assert ft.best_metric_ is None and ft.best_epoch_ is None
    assert [p.name for p in tmp_path.iterdir()] == ["last.safetensors"]
    assert same_weights(tabvd.load_network(tmp_path / "last.safetensors", task), ft.model_)
    assert ft.estimator_.n_context_ == len(X)


@pytest.mark.parametrize("architecture", sorted(TINY_NETWORKS))
@pytest.mark.parametrize("task", TASKS)
def test_every_architecture(task, architecture, tmp_path):
    write_tiny(tmp_path / "tiny.safetensors", architecture=architecture)
    X, y = learnable(task)
    ft = wrapper(task, tmp_path / "tiny.safetensors", early_stopping=False).fit(X, y, cat_idx=[1])
    assert ft.save(tmp_path / "tuned.safetensors")["architecture"] == architecture
    assert ft.n_skipped_steps_ == 0 and np.isfinite(output(ft, X)).all()
    assert not same_weights(ft.model_, tabvd.load_network(tmp_path / "tiny.safetensors", task))


@pytest.mark.parametrize("task", TASKS)
def test_the_training_loss_falls_through_the_recipe(tiny_file, task):
    X, y = learnable(task)
    ft = wrapper(task, tiny_file, recipe="sdm", num_estimators=4, epochs=30, learning_rate=5e-3,
                 validation_fraction=None, lr_schedule=None)
    ft.fit(X, y, cat_idx=[1])
    losses = [h["train_loss"] for h in ft.history_]
    assert len(losses) == 30 and ft.n_skipped_steps_ == 0
    assert np.mean(losses[-5:]) < np.mean(losses[:5]) - 0.1
    assert not same_weights(ft.model_, tabvd.load_network(tiny_file, task))


def step_table(task: str, n: int = 60):
    """(X, targets) of one training table: class ids 0..2 or float targets."""
    X, y = learnable(task, n=n)
    return X, (np.unique(y, return_inverse=True)[1] if task == "classification" else y)


@pytest.mark.parametrize("task", TASKS)
def test_a_recipe_step_is_the_mean_of_its_members(tiny_file, task):
    """The loss and the gradient of one step against an independent computation: each member on its own
    preprocessed table, classification targets recoded through the member's own context labels."""
    X, y = step_table(task)
    ft = wrapper(task, tiny_file, recipe="sdm", num_estimators=3, num_estimators_finetune=10, grad_clip=None)
    ft._device = torch.device("cpu")
    model = tabvd.load_network(tiny_file, task)
    parameters = [q for q in model.parameters() if q.requires_grad]
    rng = np.random.default_rng(1)
    reference = copy.deepcopy(rng)
    loss = ft._step(model, torch.optim.SGD(parameters, lr=0.0), parameters, X, y, [1], None, False, rng)
    grads = [None if q.grad is None else q.grad.clone() for q in parameters]  # parameters of the other task: None

    queries = min(max(1, round(ft.query_fraction * len(X))), len(X) - 1)
    context, query = ft._split(y, queries, reference)
    y_context, y_query = ft._step_targets(y[context], y[query])
    members = SdmMembers(3, ft.seed, "cpu", task).fit(X[context], y_context, [1])
    x_query = members.transform(X[query])
    assert sorted(reference.choice(3, 3, replace=False).tolist()) == [0, 1, 2]  # 10 members capped at the 3
    model.zero_grad(set_to_none=True)
    total, wrong, shifted = 0.0, 0.0, 0
    for k in range(3):
        x, mask = member_inputs(members.x_context[k], x_query[k], members.masks[k])
        if task == "classification":
            y_ctx = members.y_context[k]
            coding = dict(zip(y_context.tolist(), y_ctx.tolist()))  # the member's code of each chunk class id
            assert len(set(coding.values())) == len(coding)
            shifted += any(c != code for c, code in coding.items())
            target = torch.tensor([coding[c] for c in y_query.tolist()])
        else:
            y_ctx, target = torch.from_numpy(y_context), torch.from_numpy(y_query)
        logits = model((x, y_ctx[None]), context_size=len(context), cat_mask=mask, standardized=True,
                       output="logits")[0]
        if task == "classification":
            absent = torch.ones(logits.shape[-1], dtype=torch.bool)
            absent[y_ctx] = False
            logits = logits.masked_fill(absent, torch.finfo(torch.float32).min)
            member = F.cross_entropy(logits, target)
            wrong += float(F.cross_entropy(logits.detach(), torch.from_numpy(y_query))) / 3
        else:
            member = F.cross_entropy(logits, model.bin_targets(y_ctx[None], target[None])[0])
        total = total + member / 3
    total.backward()
    assert loss == pytest.approx(float(total.detach()), rel=1e-5)
    assert any(g is not None for g in grads)
    for g, q in zip(grads, parameters, strict=True):
        assert (g is None) == (q.grad is None)
        if g is not None:
            torch.testing.assert_close(g, q.grad, rtol=1e-4, atol=1e-6)
    if task == "classification":  # query targets left in the chunk's class ids: a loss far outside the tolerance
        assert shifted == 2 and abs(wrong - loss) > 1e-4 * loss


@pytest.mark.parametrize("task", TASKS)
def test_the_tabvd_recipe_end_to_end(tiny_file, task):
    X, y = learnable(task)
    settings = dict(recipe="tabvd", num_estimators=3, recipe_options=FLIP)
    ft = wrapper(task, tiny_file, epochs=2, min_delta=0.0, **settings).fit(X, y, cat_idx=[1])
    assert ft.n_skipped_steps_ == 0 and all(math.isfinite(h["metric"]) for h in ft.history_)
    assert (ft.estimator_.recipe, ft.estimator_.num_estimators, ft.estimator_.recipe_options) == ("tabvd", 3, FLIP)
    plain = ESTIMATORS[task](ft.model_, device="cpu", query_chunk="auto", query_pad=256, **settings)
    np.testing.assert_array_equal(output(ft, X), output(plain.fit(X, y, cat_idx=[1]), X))
    # one member: the training and the predictions of recipe None
    one, none = (wrapper(task, tiny_file, validation_fraction=None, **kw).fit(X, y, cat_idx=[1])
                 for kw in (dict(recipe="tabvd", num_estimators=1), {}))
    assert same_weights(one.model_, none.model_) and np.array_equal(output(one, X), output(none, X))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("drawn", [0, 1, 2], ids=["clean", "flipped", "perturbed"])
def test_a_step_on_one_member_of_the_tabvd_recipe(tiny_file, task, drawn):
    """The loss and the gradient of a step that draws member 0 (the raw pass), 1 (flipped targets) or 2 (perturbed, not
    flipped) of recipe "tabvd" against an independent computation."""
    X, y = step_table(task)
    ft = wrapper(task, tiny_file, recipe="tabvd", num_estimators=3, num_estimators_finetune=1, recipe_options=FLIP,
                 grad_clip=None)
    ft._device = torch.device("cpu")
    queries = min(max(1, round(ft.query_fraction * len(X))), len(X) - 1)
    for seed in range(100):  # a generator whose step draws that member
        rng = np.random.default_rng(seed)
        reference = copy.deepcopy(rng)
        context, query = ft._split(y, queries, reference)
        if reference.choice(3, 1, replace=False).tolist() == [drawn]:
            break
    else:
        raise AssertionError("no generator draws the member")
    model = tabvd.load_network(tiny_file, task)
    parameters = [q for q in model.parameters() if q.requires_grad]
    loss = ft._step(model, torch.optim.SGD(parameters, lr=0.0), parameters, X, y, [1], None, False, rng)
    grads = [None if q.grad is None else q.grad.clone() for q in parameters]
    model.zero_grad(set_to_none=True)

    y_ctx, y_query = (torch.from_numpy(t) for t in ft._step_targets(y[context], y[query]))
    if drawn == 0:
        x = torch.from_numpy(X[np.concatenate([context, query])])[None]
        mask, standardized = torch.tensor([[False, True, False, False]]), False
    else:
        members = make_members("tabvd", 3, ft.seed, "cpu", task).fit(X[context], y_ctx.numpy(), [1])
        x, mask = member_inputs(members.x_context[drawn], members.transform(X[query])[drawn], members.masks[drawn])
        standardized = True
        if task == "classification":
            coding = dict(zip(y_ctx.tolist(), members.y_context[drawn].tolist()))
            y_ctx, y_query = (torch.tensor([coding[c] for c in t.tolist()]) for t in (y_ctx, y_query))
        elif drawn == 1:
            y_ctx, y_query = -y_ctx, -y_query
    logits = model((x, y_ctx[None]), context_size=len(context), cat_mask=mask, standardized=standardized,
                   output="logits")[0]
    if task == "classification":
        absent = torch.ones(logits.shape[-1], dtype=torch.bool)
        absent[y_ctx] = False
        expected = F.cross_entropy(logits.masked_fill(absent, torch.finfo(torch.float32).min), y_query)
    else:
        expected = F.cross_entropy(logits, model.bin_targets(y_ctx[None], y_query[None])[0])
    expected.backward()
    assert loss == pytest.approx(float(expected.detach()), rel=1e-5)
    assert any(g is not None and g.abs().max() > 1e-3 for g in grads)
    for g, q in zip(grads, parameters, strict=True):
        assert (g is None) == (q.grad is None)
        if g is not None:
            torch.testing.assert_close(g, q.grad, rtol=1e-4, atol=1e-6)


def test_num_estimators_finetune_draws_members(tiny_file, monkeypatch):
    """Each step draws min(num_estimators_finetune, M) distinct members of the M of the final estimator."""
    X, y = learnable("classification")
    for drawn, expected in ((1, 1), (2, 2), (5, 3)):
        ft = wrapper("classification", tiny_file, recipe="sdm", num_estimators=3, num_estimators_finetune=drawn,
                     epochs=2, max_rows_per_step=60, validation_fraction=None)
        seen, targets = [], ft._member_targets

        def recorded(members, k, y_context, y_query):
            assert members.num_members == 3
            seen.append(k)
            return targets(members, k, y_context, y_query)

        ft._member_targets = recorded
        ft.fit(X, y)
        steps = [seen[i:i + expected] for i in range(0, len(seen), expected)]
        assert len(steps) == 4 and all(sorted(set(s)) == s for s in steps)
        if drawn == 1:
            assert len({s[0] for s in steps}) > 1  # the draw changes between steps


@pytest.mark.parametrize("task", TASKS)
def test_without_a_recipe_the_steps_see_the_raw_features(tiny_file, task, monkeypatch):
    """recipe None: no member is fitted, and the step's loss is that of one forward pass on the raw features."""
    def refused(*args, **kwargs):
        raise AssertionError("members made without a recipe")

    monkeypatch.setattr(base, "make_members", refused)
    X, y = step_table(task)
    ft = wrapper(task, tiny_file, num_estimators_finetune=3)
    ft._device = torch.device("cpu")
    model = tabvd.load_network(tiny_file, task)
    parameters = [q for q in model.parameters() if q.requires_grad]
    cat_mask = torch.tensor([[False, True, False, False]])
    rng = np.random.default_rng(1)
    reference = copy.deepcopy(rng)
    loss = ft._step(model, torch.optim.SGD(parameters, lr=0.0), parameters, X, y, [1], cat_mask, False, rng)
    queries = min(max(1, round(ft.query_fraction * len(X))), len(X) - 1)
    context, query = ft._split(y, queries, reference)
    y_context, y_query = (torch.from_numpy(t)[None] for t in ft._step_targets(y[context], y[query]))
    x = torch.from_numpy(X[np.concatenate([context, query])])[None]
    with torch.no_grad():
        logits = model((x, y_context), context_size=len(context), cat_mask=cat_mask, output="logits")
    assert loss == float(ft._loss(model, logits, y_context, y_query))
    assert wrapper(task, tiny_file, epochs=2).fit(*learnable(task), cat_idx=[1]).n_skipped_steps_ == 0


def test_a_fixed_seed_repeats_a_recipe_run(tiny_file):
    X, y = learnable("regression")
    settings = dict(recipe="sdm", num_estimators=3, max_rows_per_step=50, early_stopping=False,
                    validation_fraction=None)
    a, b = (wrapper("regression", tiny_file, seed=3, **settings).fit(X, y, cat_idx=[1]) for _ in range(2))
    c = wrapper("regression", tiny_file, seed=4, **settings).fit(X, y, cat_idx=[1])
    assert same_weights(a.model_, b.model_) and not same_weights(a.model_, c.model_)
    assert [h["train_loss"] for h in a.history_] == [h["train_loss"] for h in b.history_]


@pytest.mark.parametrize("task", TASKS)
def test_a_table_too_small_for_the_validation_split(tiny_file, task):
    X, _ = learnable(task, n=3)
    y = np.array([0, 0, 1]) if task == "classification" else np.array([1.0, 2.0, 4.0])
    with pytest.raises(ValueError, match="validation_fraction=None, or explicit X_val and y_val"):
        wrapper(task, tiny_file).fit(X, y)
    assert wrapper(task, tiny_file, validation_fraction=None, epochs=1).fit(X, y).history_[-1]["step"] == 1


def test_a_fixed_seed_repeats_the_run(tiny_file):
    X, y = learnable("classification")
    settings = dict(max_rows_per_step=50, early_stopping=False)
    a, b = (wrapper("classification", tiny_file, seed=3, **settings).fit(X, y) for _ in range(2))
    c = wrapper("classification", tiny_file, seed=4, **settings).fit(X, y)
    assert same_weights(a.model_, b.model_) and not same_weights(a.model_, c.model_)
    assert a.history_[-1]["step"] == 3 * 3  # 108 training rows in chunks of at most 50


def test_gradient_checkpointing_changes_no_weight(tiny_file):
    X, y = learnable("regression")
    a, b = (wrapper("regression", tiny_file, validation_fraction=None, gradient_checkpointing=flag).fit(X, y)
            for flag in (True, False))
    for p, q in zip(a.model_.state_dict().values(), b.model_.state_dict().values(), strict=True):
        torch.testing.assert_close(p, q)


def test_explicit_validation_rows(tiny_file, caplog):
    X, y = learnable("classification")
    ft = wrapper("classification", tiny_file, epochs=4, validate_every=3)
    with caplog.at_level(logging.INFO, logger="tabvd.finetuning"):
        ft.fit(X[:80], y[:80], X_val=X[80:], y_val=y[80:])
    assert [h["metric"] is not None for h in ft.history_] == [True, False, False, True, True]
    assert sum("validation metric" in r.message for r in caplog.records) == 3  # one line per validation
    assert ft.estimator_.n_context_ == 80
    assert list(ft.classes_) == ["high", "low", "mid"] and set(ft.predict(X)) <= set(ft.classes_)
    # the reported metric is the log loss of a plain estimator with the pretrained weights
    plain = tabvd.TabVDClassifier.from_pretrained(tiny_file, device="cpu", recipe=None).fit(X[:80], y[:80])
    proba = plain.predict_proba(X[80:])[np.arange(40), np.searchsorted(plain.classes_, y[80:])]
    assert ft.history_[0]["metric"] == pytest.approx(-np.log(proba.astype(np.float64)).mean())
    with pytest.raises(ValueError, match="not in y"):
        ft.fit(X[:80], y[:80], X_val=X[80:82], y_val=["low", "other"])
    assert not hasattr(ft, "estimator_")  # a failed fit leaves an unfitted object


@pytest.mark.parametrize("fraction", [0.1, None])
def test_time_limit_stops(tiny_file, fraction):
    X, y = learnable("regression")
    start = time.monotonic()
    ft = wrapper("regression", tiny_file, epochs=100_000, time_limit=0.5, validation_fraction=fraction, patience=10**6)
    ft.fit(X, y)
    assert time.monotonic() - start < 10
    assert 1 <= ft.history_[-1]["epoch"] < 100_000 and np.isfinite(ft.predict(X[:5])).all()


@pytest.mark.parametrize("fraction", [0.1, None])
def test_time_that_runs_out_between_epochs_ends_the_run(tiny_file, fraction):
    """The limit is passed in the callback of epoch 1 (as in a slow validation): no epoch without steps follows, with
    a second validation of the same weights."""
    X, y = learnable("regression")
    ft = wrapper("regression", tiny_file, time_limit=60.0, validation_fraction=fraction)
    now = time.monotonic

    def late(record):
        if record["epoch"] == 1:
            monkeypatch.setattr(time, "monotonic", lambda: now() + 100.0)

    ft.callback = late
    with pytest.MonkeyPatch.context() as monkeypatch:
        ft.fit(X, y)
    assert [h["epoch"] for h in ft.history_] == ([0, 1] if fraction else [1])


def test_the_record_before_training_has_no_training_numbers(tiny_file):
    X, y = learnable("regression")
    first, second = wrapper("regression", tiny_file, epochs=1).fit(X, y).history_
    assert first["train_loss"] is None and first["learning_rate"] is None and first["step"] == 0
    assert second["learning_rate"] == 1e-3


def test_rare_classes_and_small_chunks(tiny_file):
    """Classes of one row, chunks that miss classes, chunks of one class: every query class is in its context, and
    chunks without a signal are skipped and counted."""
    X, _ = learnable("classification", n=60)
    y = np.zeros(60, dtype=int)
    y[:6], y[6], y[7] = 5, 7, 9
    ft = wrapper("classification", tiny_file, epochs=4, max_rows_per_step=5, validation_fraction=0.2)
    steps = []
    encode = ft._step_targets

    def recorded(y_context, y_query):
        assert np.isin(y_query, y_context).all()
        steps.append(encode(y_context, y_query))
        return steps[-1]

    ft._step_targets = recorded
    ft.fit(X, y)
    assert ft.predict_proba(X).shape == (60, 4)
    skipped = sum(s is None for s in steps)
    assert 0 < skipped < len(steps) and ft.n_skipped_steps_ >= skipped
    for ids, query in (s for s in steps if s is not None):
        assert set(ids) == set(range(ids.max() + 1)) and set(query) <= set(ids)


def test_a_constant_context_is_skipped(tiny_file):
    X, _ = learnable("regression", n=40)
    y = np.full(40, 0.1)
    y[0] = 3.0
    ft = wrapper("regression", tiny_file, max_rows_per_step=8, validation_fraction=None).fit(X, y)
    assert ft.n_skipped_steps_ >= 3 * 4 and np.isfinite(ft.predict(X)).all()


def test_a_gradient_that_is_not_finite_skips_the_step(tiny_file, monkeypatch):
    X, y = learnable("regression")
    ft = wrapper("regression", tiny_file, validation_fraction=None)
    loss = ft._loss
    monkeypatch.setattr(ft, "_loss", lambda *args: loss(*args) * math.nan)
    ft.fit(X, y)
    assert ft.n_skipped_steps_ == 3 and [h["train_loss"] for h in ft.history_] == [None] * 3
    assert same_weights(ft.model_, tabvd.load_network(tiny_file, "regression"))


def test_the_schedule():
    cosine = [lr_factor(s, 100, "warmup_cosine") for s in range(100)]
    assert cosine[0] == 0.1 and cosine[9] == cosine[10] == 1.0 and cosine[-1] < 1e-3
    assert all(a >= b for a, b in zip(cosine[10:], cosine[11:]))
    assert [lr_factor(s, 20, "warmup_constant") for s in range(4)] == [0.5, 1.0, 1.0, 1.0]
    assert lr_factor(0, 1, "warmup_cosine") == lr_factor(0, 100, None) == 1.0


@pytest.mark.parametrize("bad", [
    dict(epochs=0), dict(epochs=1.5), dict(time_limit=0), dict(learning_rate=0.0), dict(learning_rate=math.nan),
    dict(weight_decay=-1), dict(validation_fraction=1.0), dict(max_rows_per_step=1), dict(query_fraction=0),
    dict(query_fraction=1), dict(patience=0), dict(min_delta=-1), dict(validate_every=0), dict(grad_clip=0),
    dict(lr_schedule="linear"), dict(amp="yes"), dict(recipe="other"), dict(recipe="sdm", num_estimators=0),
    dict(recipe="sdm", num_estimators_validation=0),
    dict(num_estimators_finetune=0), dict(num_estimators_finetune=1.5), dict(num_estimators_finetune=True),
    dict(recipe="sdm", recipe_options=FLIP), dict(recipe="tabvd", recipe_options={"flip": "none"}),
    dict(max_context=0), dict(seed="a"), dict(callback=3)],
    ids=lambda d: "-".join(f"{k}={v}" for k, v in d.items()))
def test_bad_settings(tiny_file, bad):
    X, y = learnable("regression", n=20)
    with pytest.raises(ValueError, match=list(bad)[-1]):
        wrapper("regression", tiny_file, **bad).fit(X, y)


def test_bad_inputs(tiny_file, tmp_path):
    X, y = learnable("regression", n=20)
    reg, clf = wrapper("regression", tiny_file), wrapper("classification", tiny_file)
    with pytest.raises(ValueError, match="one target per row"):
        reg.fit(X, y[:-1])
    with pytest.raises(ValueError, match="finite"):
        reg.fit(X, np.where(np.arange(20) == 3, np.nan, y))
    with pytest.raises(ValueError, match="cat_idx"):
        reg.fit(X, y, cat_idx=[4])
    with pytest.raises(ValueError, match="together"):
        reg.fit(X, y, X_val=X)
    with pytest.raises(ValueError, match="X_val"):
        reg.fit(X, y, X_val=X[:, :2], y_val=y)
    with pytest.raises(ValueError, match="not all equal"):
        reg.fit(X, np.ones(20))
    with pytest.raises(ValueError, match="9 classes"):
        clf.fit(X, np.arange(20) % 9)
    with pytest.raises(ValueError, match="at least two classes"):
        clf.fit(X, np.zeros(20, dtype=int))
    with pytest.raises(ValueError, match="max_context"):
        wrapper("classification", tiny_file, max_context=2, validation_fraction=None).fit(X, np.arange(20) % 3)
    write_tiny(tmp_path / "reg.safetensors", tasks=["regression"])
    with pytest.raises(ValueError, match="does not serve"):
        wrapper("classification", tmp_path / "reg.safetensors").fit(X, np.arange(20) % 3)


def test_unfitted_use_raises(tiny_file, tmp_path):
    X = np.zeros((2, 3), dtype=np.float32)
    clf, reg = wrapper("classification", tiny_file), wrapper("regression", tiny_file)
    for call in (lambda: clf.predict(X), lambda: clf.predict_proba(X), lambda: clf.save(tmp_path / "w.safetensors"),
                 lambda: reg.predict(X), lambda: reg.predict_quantiles(X), lambda: reg.quantile_mean(X),
                 lambda: reg.standardize([1.0])):
        with pytest.raises(RuntimeError, match="not fitted"):
            call()


def test_the_regressor_delegates(tiny_file):
    X, y = learnable("regression")
    reg = wrapper("regression", tiny_file, epochs=1).fit(X, y).to("cpu")
    np.testing.assert_array_equal(reg.quantile_mean(reg.predict_quantiles(X)), reg.predict(X))
    np.testing.assert_allclose(reg.standardize(y), (y - y.mean()) / y.std())


def test_save_network_overwrites_when_asked(tiny_file, tmp_path):
    model, path = tabvd.load_network(tiny_file, "regression"), tmp_path / "w.safetensors"
    settings = dict(tasks=["regression"], precision="fp32")
    tabvd.save_network(path, model, name="one", **settings)
    with pytest.raises(FileExistsError):
        tabvd.save_network(path, model, name="two", **settings)
    assert tabvd.load_config(path)["name"] == "one"
    tabvd.save_network(path, model, name="two", overwrite=True, **settings)
    assert tabvd.load_config(path)["name"] == "two" and same_weights(tabvd.load_network(path, "regression"), model)
    assert [p.name for p in tmp_path.iterdir()] == ["w.safetensors"]  # no temporary file is left


def test_importing_tabvd_does_not_import_finetuning():
    script = "import sys, tabvd; print(any(m.startswith('tabvd.finetuning') for m in sys.modules))"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.skipif(not WEIGHTS, reason="set TABVD_WEIGHTS to a released weights file")
@pytest.mark.parametrize("task", TASKS)
def test_one_epoch_of_a_released_model(task):
    X, y = learnable(task, n=360)
    ft = WRAPPERS[task](WEIGHTS, device="cpu", epochs=1, num_estimators=2, num_estimators_validation=1)
    ft.fit(X[:300], y[:300], cat_idx=[1])
    assert ft.n_skipped_steps_ == 0 and all(math.isfinite(h["metric"]) for h in ft.history_)
    assert math.isfinite(ft.history_[-1]["train_loss"])
    assert np.isfinite(output(ft, X[300:])).all()
    if task == "regression":
        assert np.isfinite(ft.predict(X[300:])).all()


def test_a_table_above_the_size_limits_is_refused_before_training(tiny_file, monkeypatch):
    """The estimator of the fine-tuned network is fitted on every row after the training; a table it would refuse
    is refused before the first step."""
    import tabvd.estimator

    X, y = learnable("classification", n=40)
    monkeypatch.setattr(tabvd.estimator, "MAX_CONTEXT_ROWS", 30)
    steps = []
    clf = wrapper("classification", tiny_file, callback=steps.append)
    with pytest.raises(ValueError, match="at most 30 context rows"):
        clf.fit(X, y)
    assert not steps and not hasattr(clf, "estimator_")
    wrapper("classification", tiny_file, max_context=30, epochs=1).fit(X, y)
