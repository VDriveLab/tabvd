"""The estimators end to end on a tiny network of every architecture with random weights: single pass and recipes,
both tasks."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
import torch
from tiny import TINY, network_calls, table, write_tiny

import tabvd

OPTIONS = dict(target_flip="alternate", class_combine="probabilities", quantile_combine="pool")
MODES = [dict(recipe=None), dict(recipe="sdm", num_estimators=3), dict(recipe="tabvd", num_estimators=3),
         dict(recipe="tabvd", num_estimators=3, recipe_options=OPTIONS)]
MODE_IDS = ["single", "sdm3", "tabvd3", "tabvd3-options"]


def estimator(path, task, **kw):
    cls = tabvd.TabVDClassifier if task == "classification" else tabvd.TabVDRegressor
    return cls(tabvd.load_network(path, task), device="cpu", **kw)


def outputs(est, task, X):
    if task == "classification":
        return [est.predict_proba(X), est.predict(X)]
    return [est.predict(X), est.predict_quantiles(X)]


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_classifier_end_to_end(arch_file, mode):
    X, y, Xq, cat_idx = table("classification")
    clf = estimator(arch_file, "classification", **mode).fit(X, y, cat_idx)
    assert list(clf.classes_) == ["class-0", "class-1", "class-2"]
    proba = clf.predict_proba(Xq)
    assert proba.shape == (len(Xq), 3) and proba.dtype == np.float32
    assert np.allclose(proba.sum(1), 1.0, atol=1e-5) and (proba >= 0).all()
    assert set(clf.predict(Xq)) <= set(clf.classes_)
    assert clf.predict_proba(Xq[:0]).shape == (0, 3)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_regressor_end_to_end(arch_file, mode):
    X, y, Xq, cat_idx = table("regression")
    reg = estimator(arch_file, "regression", **mode).fit(X, y, cat_idx)
    mean = reg.predict(Xq)
    q = reg.predict_quantiles(Xq)
    assert mean.shape == (len(Xq),) and mean.dtype == np.float64 and np.isfinite(mean).all()
    assert q.shape == (len(Xq), TINY["num_quantiles"]) and q.dtype == np.float32
    assert np.array_equal(reg.quantile_mean(q), mean)
    assert np.allclose(reg.standardize(y).mean(), 0.0, atol=1e-9)
    assert y.min() - 1e-3 <= mean.min() and mean.max() <= y.max() + 1e-3  # a read-out of the context targets


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_pickle_round_trip(arch_file, task, mode):
    X, y, Xq, cat_idx = table(task)
    est = estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    before = outputs(est, task, Xq)
    clone = pickle.loads(pickle.dumps(est))
    for a, b in zip(before, outputs(clone, task, Xq)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_to_device_before_and_after_fit(arch_file, task, mode):
    X, y, Xq, cat_idx = table(task)
    ref = outputs(estimator(arch_file, task, **mode).fit(X, y, cat_idx), task, Xq)
    early = estimator(arch_file, task, **mode).to("cpu")
    assert early.to(torch.device("cpu")) is early and early.device == torch.device("cpu")
    for a, b in zip(ref, outputs(early.fit(X, y, cat_idx), task, Xq)):
        assert np.array_equal(a, b)
    late = estimator(arch_file, task, **mode).fit(X, y, cat_idx).to("cpu")
    for a, b in zip(ref, outputs(late, task, Xq)):
        assert np.array_equal(a, b)


def _tensors(obj, seen=None):
    """Every tensor reachable from obj through attributes, dicts and sequences."""
    seen = set() if seen is None else seen
    if id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool, type(None), np.ndarray, torch.device,
                                           torch.dtype)):
        return []
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return [obj]
    items = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, (list, tuple, set)) else \
        list(getattr(obj, "__dict__", {}).values())
    return [t for item in items for t in _tensors(item, seen)]


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("recipe", ["sdm", "tabvd"])
def test_to_moves_every_fitted_tensor(arch_file, task, recipe):
    """to() reaches every tensor of the fitted estimator, the statistics of the recipe's members included (checked by
    moving to the meta device, which every tensor reports)."""
    X, y, _, cat_idx = table(task)
    est = estimator(arch_file, task, recipe=recipe, num_estimators=2).fit(X, y, cat_idx)
    est.to("meta")
    found = _tensors(est)
    assert found and all(t.is_meta for t in found)


@pytest.mark.parametrize("mode", MODES[1:], ids=MODE_IDS[1:])
@pytest.mark.parametrize("member", [0, 2])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_a_member_that_is_not_finite_gives_a_warning(arch_file, task, member, mode):
    """The output step may hide such a member (a trimmed mean drops it); outputs that are not used do not count."""
    X, y, Xq, cat_idx = table(task)
    est = estimator(arch_file, task, query_pad=16, **mode).fit(X, y, cat_idx)

    def spoil(row, column, value):
        def change(call, output):  # call k of a prediction is member k, as Xq is one chunk
            if call == member:
                output = output.clone()
                output[row, column] = value
                return output
        return network_calls(est.model, change)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with network_calls(est.model):  # watched like the spoiled runs: the members in the same passes
            reference = outputs(est, task, Xq)
        # a padding row (25 rows are padded to 32), and a class that the context does not hold
        for row, column in ((30, 0), (0, 5))[: 2 if task == "classification" else 1]:
            with spoil(row, column, float("nan")):
                assert np.array_equal(outputs(est, task, Xq)[0], reference[0])
    for value in (float("nan"), float("inf")):
        with spoil(24, 1, value) as calls, \
                pytest.warns(RuntimeWarning, match=f"member {member} of recipe '{est.recipe}'") as caught:
            est.predict(Xq)
        assert len(calls) == 3 and len(caught) == 1
        assert caught[0].filename == __file__  # the line that called predict, not one of torch or the package


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("max_context", [None, 40])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_huge_targets_give_no_warning(arch_file, mode, max_context):
    """Targets beyond float32 are standardized in float64 before anything reads them."""
    X, y, Xq, cat_idx = table("regression")
    plain, huge = (estimator(arch_file, "regression", max_context=max_context, **mode).fit(X, target, cat_idx)
                   for target in (y, y * 2.0**133))  # a power of two (1e40): the same standardized targets
    assert huge.y_scale_ > 1e39
    assert np.array_equal(huge.predict_quantiles(Xq), plain.predict_quantiles(Xq))
    assert np.array_equal(huge.predict(Xq), plain.predict(Xq) * 2.0**133)


def test_as_many_classes_as_outputs(tmp_path):
    """One fit up to the network's outputs; more classes: test_ecoc.py."""
    path = tmp_path / "c32.safetensors"
    write_tiny(path, num_classes=32)
    X = np.random.default_rng(0).normal(size=(80, 3)).astype(np.float32)
    clf = estimator(path, "classification")
    clf.fit(X[:64], np.arange(64) % 32)
    assert clf.predict_proba(X).shape == (80, 32) and clf.subproblems_ is None


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_predictions_do_not_depend_on_the_other_query_rows(arch_file, task, mode):
    """A query row's prediction is the same alone, in another order, in chunks or among other rows (CPU, float32),
    up to float32 rounding: the matrix products run on other shapes, so the bits may differ, by an amount that also
    depends on the number of threads."""
    X, y, Xq, cat_idx = table(task, n_query=40)
    est = estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    full = outputs(est, task, Xq)[0]
    order = np.random.default_rng(1).permutation(len(Xq))
    shuffled = outputs(est, task, Xq[order])[0]
    single = np.concatenate([outputs(est, task, Xq[i:i + 1])[0] for i in range(5)])
    est.query_chunk = 7
    chunked = outputs(est, task, Xq)[0]
    for part, reference in ((shuffled, full[order]), (single, full[:5]), (chunked, full)):
        assert np.allclose(part, reference, rtol=1e-5, atol=1e-5)


def test_task_checks(arch_file):
    with pytest.raises(ValueError, match="needs a regression model"):
        tabvd.TabVDRegressor(tabvd.load_network(arch_file, "classification"), device="cpu")
    with pytest.raises(ValueError, match="needs a classification model"):
        tabvd.TabVDClassifier(tabvd.load_network(arch_file, "regression"), device="cpu")
    with pytest.raises(ValueError, match="needs recipe 'sdm'"):
        estimator(arch_file, "classification", num_estimators=4)
    with pytest.raises(ValueError, match="unknown inference recipe"):
        estimator(arch_file, "classification", recipe="other")
    with pytest.raises(ValueError, match='"kumo" is now called "sdm"'):  # the name before 0.3.0
        estimator(arch_file, "classification", recipe="kumo")


def test_context_cap(arch_file):
    X, y, Xq, cat_idx = table("classification", n=90)
    for mode in MODES:
        clf = estimator(arch_file, "classification", max_context=40, **mode).fit(X, y, cat_idx)
        if clf.recipe is None:
            assert len(clf.X_context_) == 40 and set(clf.y_context_) == {0.0, 1.0, 2.0}
        else:  # the members hold the context; the estimator keeps no second copy
            assert clf.X_context_ is None and all(len(c) == 40 for c in clf.ensemble_.x_context)
        assert clf.predict_proba(Xq).shape == (len(Xq), 3)
    X, y, Xq, cat_idx = table("regression", n=90)
    reg = estimator(arch_file, "regression", max_context=40, recipe="sdm", num_estimators=2).fit(X, y, cat_idx)
    assert reg.X_context_ is None and all(len(c) == 40 for c in reg.ensemble_.x_context)


def test_from_pretrained(tmp_path):
    path = tmp_path / "bf16.safetensors"
    write_tiny(path, precision="bf16")
    clf = tabvd.TabVDClassifier.from_pretrained(path, device="cpu")
    assert (clf.recipe, clf.num_estimators, clf.max_context, clf.amp) == ("tabvd", 8, "auto", True)
    assert (clf.query_chunk, clf.query_pad) == ("auto", 256)
    assert clf.model.task == "classification"
    reg = tabvd.TabVDRegressor.from_pretrained(path, device="cpu", recipe=None, num_estimators=None, amp=False)
    assert (reg.recipe, reg.num_estimators, reg.amp) == (None, 1, False)
    X, y, Xq, cat_idx = table("regression")
    assert reg.fit(X, y, cat_idx).predict(Xq).shape == (len(Xq),)
    fp32 = tmp_path / "fp32.safetensors"
    write_tiny(fp32, precision="fp32")
    assert tabvd.TabVDClassifier.from_pretrained(fp32, device="cpu").amp is False


def test_constructor_defaults_are_a_single_pass(arch_file):
    clf = tabvd.TabVDClassifier(tabvd.load_network(arch_file, "classification"))
    assert (clf.recipe, clf.num_estimators, clf.max_context, clf.query_chunk, clf.query_pad, clf.seed, clf.amp) == \
        (None, 1, None, 2048, None, 0, True)


def test_input_checks(arch_file):
    X, y, Xq, cat_idx = table("classification", n=60)
    clf = estimator(arch_file, "classification")
    with pytest.raises(RuntimeError, match="not fitted"):
        clf.predict_proba(Xq)
    bad = np.arange(len(X), dtype=np.float64) % 3
    bad[0] = np.nan
    with pytest.raises(ValueError, match="NaN labels"):
        clf.fit(X, bad)
    with pytest.raises(ValueError, match="one label per row"):
        clf.fit(X, y[:-1])
    with pytest.raises(ValueError, match="one sortable type"):
        clf.fit(X, np.array([None, "a", 1] * 20, dtype=object))
    for wrong in (X[:, 0], X[:0], X[:, :0]):
        with pytest.raises(ValueError, match="X must be \\(rows, features\\)"):
            clf.fit(wrong, y[: len(wrong)])
    clf.fit(X, y, cat_idx)
    with pytest.raises(ValueError, match="like the fitted context"):
        clf.predict_proba(Xq[:, :-1])
    reg = estimator(arch_file, "regression")
    with pytest.raises(ValueError, match="one finite target per row"):
        reg.fit(X, np.full(len(X), np.inf))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cat_idx_checks(arch_file, task):
    """Indices only: a boolean mask would be read as the columns 0 and 1."""
    X, y, Xq, _ = table(task)
    est = estimator(arch_file, task)
    for wrong, match in (([False, True, False, False, False], "boolean mask"), (np.array([True] * 5), "boolean mask"),
                         ([1.0], "integer column indices"), ([-1], "must lie in"), ([5], "must lie in")):
        with pytest.raises(ValueError, match=match):
            est.fit(X, y, wrong)
    assert est.fit(X, y, np.array([1, 3])).cat_mask_.tolist() == [[False, True, False, True, False]]
    assert est.fit(X, y, [3, 1, 1]).cat_mask_.tolist() == [[False, True, False, True, False]]
    assert est.fit(X, y, 1).cat_mask_.tolist() == [[False, True, False, False, False]]
    assert est.fit(X, y, []).cat_mask_.tolist() == [[False] * 5]
    assert est.fit(X, y).cat_mask_ is None


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_predictions_depend_on_the_inputs(arch_file, task, mode):
    """Other query features, other context labels and another categorical column each change the predictions."""
    X, y, Xq, cat_idx = table(task)
    est = estimator(arch_file, task, **mode)
    reference = outputs(est.fit(X, y, cat_idx), task, Xq)[-1 if task == "regression" else 0]

    def differs(est, Xq):
        other = outputs(est, task, Xq)[-1 if task == "regression" else 0]
        return float(np.abs(other - reference).max()) > 1e-4

    assert differs(est, Xq[::-1])
    assert differs(est.fit(X, y[::-1].copy(), cat_idx), Xq)
    assert differs(est.fit(X, y, [0]), Xq)
    assert float(np.abs(reference[0] - reference[1]).max()) > 1e-4


def test_settings_checks(arch_file):
    X, y, Xq, cat_idx = table("classification")
    for name, value in (("query_chunk", 0), ("query_chunk", None), ("query_chunk", "all"), ("max_context", 0),
                        ("max_context", -5), ("max_context", "all"), ("query_pad", 0), ("query_pad", 2.5),
                        ("query_pad", "auto")):
        clf = estimator(arch_file, "classification")
        setattr(clf, name, value)
        with pytest.raises(ValueError, match=f"{name} must be"):
            clf.fit(X, y, cat_idx)
    clf = estimator(arch_file, "classification").fit(X, y, cat_idx)
    clf.query_chunk = 0
    with pytest.raises(ValueError, match="query_chunk must be"):
        clf.predict_proba(Xq)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_context_cap_below_the_number_of_classes_is_refused(arch_file, mode):
    X, y, _, cat_idx = table("classification", n=90)
    with pytest.raises(ValueError, match="max_context \\(2\\) is below the number of classes \\(3\\)"):
        estimator(arch_file, "classification", max_context=2, **mode).fit(X, y, cat_idx)
    clf = estimator(arch_file, "classification", max_context=3, **mode).fit(X, y, cat_idx)
    assert list(clf.classes_) == ["class-0", "class-1", "class-2"]


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_query_chunk_auto(arch_file, task, mode, monkeypatch):
    """ "auto" runs as many query rows per forward pass as the context has rows (at least the floor), and predicts
    what a fixed chunk size predicts, up to rounding."""
    from tabvd import estimator as shared

    X, y, Xq, cat_idx = table(task, n=30, n_query=100)
    fixed = estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    auto = estimator(arch_file, task, query_chunk="auto", max_context=20, **mode).fit(X, y, cat_idx)
    assert (fixed.n_context_, auto.n_context_) == (30, 20)
    assert [m for _, m in auto._chunks(Xq, auto._query_rows())] == [100]  # under the floor of 2048 rows: one pass
    monkeypatch.setattr(shared, "AUTO_QUERY_CHUNK_FLOOR", 8)
    assert [m for _, m in auto._chunks(Xq, auto._query_rows())] == [20] * 5
    auto.max_context = None
    auto.fit(X, y, cat_idx)
    assert [m for _, m in auto._chunks(Xq, auto._query_rows())] == [30, 30, 30, 10]
    np.testing.assert_allclose(outputs(auto, task, Xq)[0], outputs(fixed, task, Xq)[0], rtol=1e-4, atol=1e-5)


def test_from_pretrained_single_pass(arch_file):
    clf = tabvd.TabVDClassifier.from_pretrained(arch_file, device="cpu", recipe=None)
    assert (clf.recipe, clf.num_estimators) == (None, 1)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES)
def test_query_pad(arch_file, task, mode):
    """Padded forward passes give the unpadded predictions (up to rounding) and the number of rows asked for."""
    X, y, Xq, cat_idx = table(task, n=60, n_query=25)
    plain = estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    padded = estimator(arch_file, task, query_pad=16, **mode).fit(X, y, cat_idx)
    predict = "predict_proba" if task == "classification" else "predict"
    a, b = getattr(plain, predict)(Xq), getattr(padded, predict)(Xq)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
    # the same padded size: one row alone and inside the batch
    alone = np.concatenate([getattr(padded, predict)(Xq[i : i + 1]) for i in range(3)])
    np.testing.assert_allclose(alone, b[:3], rtol=1e-4, atol=1e-5)
    assert tabvd.TabVDClassifier.from_pretrained(arch_file, device="cpu").query_pad == 256


# --- fit_mode and the context cache ---

def close(a, b) -> bool:
    return all(np.allclose(p, q, atol=2e-4, rtol=1e-4) if p.dtype.kind == "f" else np.array_equal(p, q)
               for p, q in zip(a, b, strict=True))


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_fit_with_cache_gives_the_same_predictions(cached_file, task, mode):
    """With "fit_with_cache" fit builds one cache per member and a prediction only reads them."""
    X, y, Xq, cat_idx = table(task)
    plain = estimator(cached_file, task, **mode).fit(X, y, cat_idx)
    cached = estimator(cached_file, task, fit_mode="fit_with_cache", **mode).fit(X, y, cat_idx)
    members = 1 if mode["recipe"] is None else mode["num_estimators"]
    assert plain.caches_ is None and plain.cache_nbytes() == 0
    assert sorted(k for group, _ in cached.caches_ for k in group) == list(range(members))
    assert sum(cache.tables for _, cache in cached.caches_) == members and cached.cache_nbytes() > 0
    reference = outputs(plain, task, Xq)
    assert plain.caches_ is None  # without the mode nothing is kept between calls
    built = cached.caches_

    def refuse(*args, **kw):
        raise AssertionError("a cached prediction does not encode the context")

    cached.model.encode = refuse
    try:
        assert close(outputs(cached, task, Xq), reference)
        assert close(outputs(cached, task, Xq[:3]), [out[:3] for out in reference])
    finally:
        del cached.model.encode
    assert cached.caches_ is built


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_the_caches_follow_the_estimator(cached_file, task):
    """A new fit, to() and a pickle drop the caches; the next prediction, or the fit itself, builds them again."""
    X, y, Xq, cat_idx = table(task)
    X2, y2, _, _ = table(task, seed=1)
    settings = dict(recipe="tabvd", num_estimators=2, fit_mode="fit_with_cache")
    est = estimator(cached_file, task, **settings).fit(X, y, cat_idx)
    first = outputs(est, task, Xq)
    est.fit(X2, y2, cat_idx)
    second = outputs(est, task, Xq)
    assert not close(second, first)
    assert close(second, outputs(estimator(cached_file, task, **settings).fit(X2, y2, cat_idx), task, Xq))
    assert est.to("cpu").caches_ is None
    assert close(outputs(est, task, Xq), second) and est.cache_nbytes() > 0
    clone = pickle.loads(pickle.dumps(est))
    assert clone.caches_ is None and est.cache_nbytes() > 0
    assert close(outputs(clone, task, Xq), second) and clone.cache_nbytes() == est.cache_nbytes()
    est.fit_mode = "fit_preprocessors"  # read at the next call: the caches are no longer used, and dropped by a fit
    assert close(outputs(est, task, Xq), second)
    assert est.fit(X, y, cat_idx).caches_ is None and close(outputs(est, task, Xq), first)


@pytest.mark.parametrize("fit_mode", ["fit_preprocessors", "fit_with_cache"])
@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES[:2], ids=MODE_IDS[:2])
def test_chunks_and_blocks_give_the_predictions_of_one_pass(cached_file, task, mode, fit_mode, monkeypatch):
    """The query rows in chunks of one block (the first chunk's cache serves the others), and in several blocks."""
    X, y, Xq, cat_idx = table(task)
    whole = outputs(estimator(cached_file, task, query_chunk=64, **mode).fit(X, y, cat_idx), task, Xq)
    est = estimator(cached_file, task, query_chunk=10, fit_mode=fit_mode, **mode).fit(X, y, cat_idx)
    assert close(outputs(est, task, Xq), whole)
    monkeypatch.setattr(tabvd.estimator, "BLOCK_ROWS", 10)
    assert est._block_rows(10) == 10 and close(outputs(est, task, Xq), whole)
    monkeypatch.setattr(tabvd.estimator, "BLOCK_ROWS", 25)
    assert est._block_rows(10) == 20 and close(outputs(est, task, Xq), whole)


def test_fit_mode_is_checked(tiny_file, cached_file):
    X, y, Xq, cat_idx = table("classification")
    with pytest.raises(ValueError, match="fit_mode must be one of"):
        estimator(cached_file, "classification", fit_mode="cache").fit(X, y, cat_idx)
    with pytest.raises(ValueError, match="needs a network with a context cache"):
        estimator(tiny_file, "classification", fit_mode="fit_with_cache").fit(X, y, cat_idx)
    clf = tabvd.TabVDClassifier.from_pretrained(cached_file, device="cpu", fit_mode="fit_with_cache")
    assert clf.fit_mode == "fit_with_cache"
    assert sum(cache.tables for _, cache in clf.fit(X, y, cat_idx).caches_) == clf.num_estimators


@pytest.mark.parametrize("fit_mode", ["fit_preprocessors", "fit_with_cache"])
@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", MODES[1:], ids=MODE_IDS[1:])
def test_members_in_one_pass_predict_as_one_by_one(cached_file, task, mode, fit_mode, monkeypatch):
    """Members with tables of one shape share a network pass; the predictions are those of a pass per member."""
    X, y, Xq, cat_idx = table(task)
    assert estimator(cached_file, task, **mode).fit(X, y, cat_idx)._groups([], 0) == []
    monkeypatch.setattr(tabvd.estimator, "PASS_DEVICES", ("cuda", "cpu"))  # the tests run on the CPU
    est = estimator(cached_file, task, fit_mode=fit_mode, **mode).fit(X, y, cat_idx)
    contexts = est._contexts()
    groups = est._groups(contexts, len(Xq))
    assert sorted(k for group in groups for k in group) == list(range(3)) and len(groups) < 3
    assert all(len({(tuple(contexts[k][0].shape), contexts[k][3]) for k in group}) == 1 for group in groups)
    together = outputs(est, task, Xq)
    monkeypatch.setattr(tabvd.estimator, "PASS_DEVICES", ("cuda",))
    assert est._groups(contexts, len(Xq)) == [[0], [1], [2]]
    alone = estimator(cached_file, task, fit_mode=fit_mode, **mode).fit(X, y, cat_idx)
    assert close(outputs(alone, task, Xq), together)
