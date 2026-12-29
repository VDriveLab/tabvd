"""The memory estimate, the limits on the context, and what the estimators do when the device memory is short: the
automatic context cap, the smaller query chunks and the retry after an out-of-memory error. The device memory is
simulated: the tests run on the CPU."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from test_estimators import MODE_IDS, MODES, estimator, outputs
from tiny import TASKS, table

import tabvd
from tabvd import estimator as shared
from tabvd import memory

GIB = memory.GIB


def short_memory(monkeypatch, free: int) -> None:
    """Make every device look like a CUDA device with `free` bytes left."""
    monkeypatch.setattr(memory, "free_bytes", lambda device: free)


# --- the estimate ---

def test_the_estimate_follows_the_measured_passes():
    """Some of the measured shapes (L40S, bfloat16 unless said; MiB): (the peak allocated memory of a pass, the least
    cap on the device memory under which it ran or None, the most that did not suffice or None). The estimate is
    OVERHEAD times a formula that is at most 2% below the allocated peak, and it is at or above what a pass ran in."""
    measured = [((10_000, 2_048, 100), dict(), 3_048, 1.7, 1.5), ((100_000, 2_048, 30), dict(), 8_261, 1.5, 1.35),
                ((30_000, 30_000, 30), dict(), 4_748, 1.35, 1.25), ((60_000, 60_000, 5), dict(), 2_276, 1.35, 1.25),
                ((100_000, 100_000, 5), dict(task="regression"), 7_723, 1.15, 1.05),
                ((2_000, 2_048, 300), dict(), 2_993, 1.5, 1.35), ((150_000, 2_048, 5), dict(), 2_936, None, None),
                ((60_000, 2_048, 30), dict(amp=False), 9_541, None, None)]
    for shape, settings, allocated, ran_in, not_in in measured:
        estimate = memory.pass_bytes(*shape, **settings) / 2**20
        assert 0.98 * memory.OVERHEAD <= estimate / allocated <= 1.5 * memory.OVERHEAD, (shape, estimate / allocated)
        if ran_in is not None:
            assert estimate >= 0.99 * ran_in * allocated and estimate > not_in * allocated, (shape, estimate)
    # tables in one pass: the cells and rows of each, the constant once
    one, three = memory.pass_bytes(1_000, 2_048, 20), memory.pass_bytes(1_000, 2_048, 20, members=3)
    assert 2 * one < three < 3 * one


def test_members_that_share_a_pass_count():
    """A small table's processed members share network passes on a GPU (tabvd.estimator.PASS_CELLS), with kept
    caches by the cells of the context alone, so the largest pass holds several of them."""
    assert memory.SHARED_PASS_CELLS == shared.PASS_CELLS == 2**18
    assert memory.shared_members(1_000, 2_048, 20, 7, cached=False) == 4
    assert memory.shared_members(1_000, 2_048, 20, 7, cached=True) == 7
    assert memory.shared_members(50_000, 2_048, 20, 7, cached=False) == 1
    settings = dict(task="classification", amp=True)
    alone = memory.pass_bytes(1_000, 2_048, 20)
    assert memory.prediction_bytes(1_000, 2_048, 20, recipe=None, members=1, cached=False, **settings) == alone
    for recipe, members in (("tabvd", 8), ("sdm", 8)):
        shared_pass = memory.prediction_bytes(1_000, 2_048, 20, recipe=recipe, members=members, cached=False,
                                              **settings)
        assert shared_pass == memory.pass_bytes(1_000, 2_048, 20, members=4) > 3 * alone
        cached = memory.prediction_bytes(1_000, 2_048, 20, recipe=recipe, members=members, cached=True, **settings)
        assert cached == memory.pass_bytes(1_000, 2_048, 20, members=7 if recipe == "tabvd" else 8)
    # a large table: one member per pass, and a processed member has at most 500 columns
    assert memory.prediction_bytes(50_000, 2_048, 800, recipe="tabvd", members=8, cached=False, **settings) == \
        memory.pass_bytes(50_000, 2_048, 800)
    assert memory.prediction_bytes(50_000, 2_048, 800, recipe="sdm", members=8, cached=False, **settings) == \
        memory.pass_bytes(50_000, 2_048, 500)
    assert memory.prediction_bytes(1_000, 2_048, 20, recipe="tabvd", members=1, cached=False, **settings) == alone


def test_estimate_memory():
    base = tabvd.estimate_memory(10_000, 50)
    assert 3 * GIB < base < 6 * GIB
    assert base == tabvd.estimate_memory(10_000, 50, 10_000)  # query rows None: as many as the context, at least 2,048
    assert tabvd.estimate_memory(1_000, 50) == tabvd.estimate_memory(1_000, 50, 2_048)
    for more in (dict(context_rows=20_000), dict(features=100), dict(query_rows=20_000), dict(amp=False),
                 dict(task="regression"), dict(fit_mode="fit_with_cache"), dict(num_estimators=16)):
        settings = {**dict(context_rows=10_000, features=50), **more}
        assert tabvd.estimate_memory(**settings) > base, more
    assert tabvd.estimate_memory(10_000, 50, recipe=None) < base  # one stored table, not 8
    assert tabvd.estimate_memory(10_000, 50, recipe="none") == tabvd.estimate_memory(10_000, 50, recipe=None)
    # a processed member keeps at most 500 columns: recipe "sdm" has no wider pass, "tabvd" has member 0's
    assert tabvd.estimate_memory(1_000, 2_000, recipe="sdm") < tabvd.estimate_memory(1_000, 2_000, recipe="tabvd")
    for wrong in (dict(context_rows=0), dict(features=0), dict(query_rows=0), dict(task="ranking"),
                  dict(recipe="other"), dict(fit_mode="fit_with_caches"), dict(recipe=None, num_estimators=4)):
        with pytest.raises(ValueError):
            tabvd.estimate_memory(**{**dict(context_rows=100, features=5), **wrong})
    # the sub-problems of a classifier with many classes: their tables and caches, one pass at a time
    settings = dict(task="classification", recipe="tabvd", members=8, amp=True)
    one = memory.needed_bytes(5_000, 2_048, 2_000, cached=False, **settings)
    extra = memory.needed_bytes(5_000, 2_048, 2_000, cached=False, copies=8, **settings) - one
    assert extra == 7 * memory.stored_bytes(5_000, 2_000, 8, "tabvd")
    caches, stored = memory.cache_bytes(5_000, 2_000, 8), memory.stored_bytes(5_000, 2_000, 8, "tabvd")
    kept = memory.needed_bytes(5_000, 2_048, 2_000, cached=True, copies=8, **settings)
    assert 8 * (caches + stored) < kept <= memory.CACHE_OVERHEAD * 8 * caches + one + 8 * stored


def test_kept_caches_count_while_they_are_built_and_in_a_prediction():
    """Measured (L40S, bfloat16, recipe members x context rows x columns; MiB): the peak allocated memory of fit and
    predict with kept caches, and the factor of it that the device had to offer. The estimate is above what the run
    needed, by less than 80%."""
    measured = [(8, 10_000, 10, 3_054, 1.05), (8, 25_000, 10, 7_273, 1.05), (8, 10_000, 50, 4_503, 1.25),
                (8, 4_000, 200, 4_972, 1.25), (8, 50_000, 5, 13_999, 1.15), (1, 100_000, 10, 4_633, 1.15),
                (8, 1_000, 20, 1_278, 1.35), (8, 60_000, 20, 18_351, 1.15)]
    for members, rows, columns, peak, factor in measured:
        need = memory.needed_bytes(rows, 2_048, columns, task="classification", amp=True, cached=True,
                                   recipe=None if members == 1 else "tabvd", members=members) / 2**20
        assert 1.1 <= need / (peak * factor) <= 1.8, (members, rows, columns, need / (peak * factor))
    # building: all caches and one pass over the context; a prediction: all caches and its largest pass
    settings = dict(task="classification", recipe=None, members=1, amp=True)
    caches, stored = memory.cache_bytes(50_000, 1, 1), memory.stored_bytes(50_000, 1, 1, None)
    built = int(memory.CACHE_OVERHEAD * (caches + memory.pass_allocated(50_000, 0, 1)))
    assert abs(memory.needed_bytes(50_000, 256, 1, cached=True, **settings) - (built + stored)) <= 2  # rounding
    many = caches + memory.pass_bytes(50_000, 50_000, 1) + stored
    assert memory.needed_bytes(50_000, 50_000, 1, cached=True, **settings) == many > built
    assert memory.pass_bytes(1_000, 256, 5) == int(memory.OVERHEAD * memory.pass_allocated(1_000, 256, 5))


def test_largest_context_and_chunk():
    settings = dict(task="classification", recipe="tabvd", members=8, amp=True, cached=False)
    need = memory.needed_bytes(50_000, 2_048, 20, **settings)
    assert memory.largest_context(50_000, 20, need, **settings) == 50_000
    half = memory.largest_context(50_000, 20, need // 2, **settings)
    assert 20_000 < half < 30_000 and memory.needed_bytes(half, 2_048, 20, **settings) <= need // 2
    assert memory.needed_bytes(half + 2, 2_048, 20, **settings) > need // 2  # and no row more would fit
    assert memory.largest_context(50_000, 20, 0, **settings) == memory.MIN_CONTEXT_ROWS
    assert memory.largest_context(50_000, 20, -5, **settings) == memory.MIN_CONTEXT_ROWS
    assert memory.largest_context(100, 20, 0, **settings) == 100

    single = dict(task="classification", recipe=None, members=1, amp=True, cached=False)
    full = memory.pass_bytes(10_000, 10_240, 20)  # 10,000 query rows are padded to 10,240 in the pass
    assert memory.largest_chunk(10_000, 20, 10_000, full, **single) == 10_000
    assert memory.largest_chunk(10_000, 20, 10_000, full - 1, **single) == 9_984
    less = memory.largest_chunk(10_000, 20, 10_000, int(0.8 * full), **single)
    assert memory.MIN_QUERY_ROWS < less < 10_000 and less % memory.MIN_QUERY_ROWS == 0  # a multiple of the padding
    assert memory.pass_bytes(10_000, less, 20) <= 0.8 * full < memory.pass_bytes(10_000, less + 256, 20)
    assert memory.largest_chunk(10_000, 20, 10_000, 0, **single) == memory.MIN_QUERY_ROWS
    assert memory.largest_chunk(10_000, 20, 100, 0, **single) == 100


def test_free_bytes_is_none_off_cuda():
    assert memory.free_bytes(torch.device("cpu")) is None


# --- the limits on the context ---

@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_a_context_above_the_limits_is_refused(arch_file, task, mode, monkeypatch):
    X, y, Xq, cat_idx = table(task, n=60)
    assert (shared.MAX_CONTEXT_ROWS, shared.MAX_CONTEXT_CELLS) == (1_000_000, 10_000_000)
    monkeypatch.setattr(shared, "MAX_CONTEXT_ROWS", 50)
    with pytest.raises(ValueError, match="60 rows of 5 columns .* at most 50 context rows .* max_context to at most "
                                         "50, or to \"auto\","):
        estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    with pytest.raises(ValueError, match="at most 50 context rows"):
        estimator(arch_file, task, max_context=55, **mode).fit(X, y, cat_idx)
    est = estimator(arch_file, task, max_context=50, **mode).fit(X, y, cat_idx)
    assert (est.n_context_, est.n_rows_in_, est.context_cap_) == (50, 60, 50)
    assert estimator(arch_file, task, **mode).fit(X[:50], y[:50], cat_idx).context_cap_ is None

    monkeypatch.setattr(shared, "MAX_CONTEXT_ROWS", 1_000_000)
    monkeypatch.setattr(shared, "MAX_CONTEXT_CELLS", 200)
    with pytest.raises(ValueError, match="\\(300 cells\\).* 200 context cells.* max_context to at most 40"):
        estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    assert estimator(arch_file, task, max_context=40, **mode).fit(X, y, cat_idx).n_context_ == 40
    monkeypatch.setattr(shared, "MAX_CONTEXT_CELLS", 4)
    for max_context in (None, "auto"):
        with pytest.raises(ValueError, match="more columns than a single context row may hold"):
            estimator(arch_file, task, max_context=max_context, **mode).fit(X, y, cat_idx)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_auto_context_takes_a_table_above_the_limits(arch_file, task, mode, monkeypatch):
    """max_context="auto" keeps as many rows as the limits allow, as the subsample of that integer cap."""
    X, y, Xq, cat_idx = table(task, n=60)
    for limits, most, said in (((50, 10_000_000), 50, "60 rows of 5 columns \\(300 cells\\).* at most 50 context rows"),
                               ((1_000_000, 200), 40, "at most 1,000,000 context rows and 200 context cells")):
        monkeypatch.setattr(shared, "MAX_CONTEXT_ROWS", limits[0])
        monkeypatch.setattr(shared, "MAX_CONTEXT_CELLS", limits[1])
        with pytest.warns(RuntimeWarning, match=f"{said}.* random subsample of {most} rows "
                                                "\\(max_context=\"auto\"\\)") as caught:
            auto = estimator(arch_file, task, max_context="auto", **mode).fit(X, y, cat_idx)
        assert len(caught) == 1 and caught[0].filename == __file__ and "None" not in str(caught[0].message)
        assert (auto.n_context_, auto.n_rows_in_, auto.context_cap_, auto.memory_limited_) == (most, 60, most, False)
        fixed = estimator(arch_file, task, max_context=most, **mode).fit(X, y, cat_idx)
        for a, b in zip(outputs(auto, task, Xq), outputs(fixed, task, Xq)):
            assert np.array_equal(a, b)
        with warnings.catch_warnings():  # a table within the limits: every row, and no warning
            warnings.simplefilter("error")
            within = estimator(arch_file, task, max_context="auto", **mode).fit(X[:most], y[:most], cat_idx)
        assert (within.n_context_, within.context_cap_) == (most, None)


def test_auto_context_above_the_limits_with_short_memory(arch_file, monkeypatch):
    """Above the limits and short of memory: the rows that fit, of those the limits allow, and one warning."""
    X, y, _, cat_idx = table("classification", n=400)
    monkeypatch.setattr(shared, "MAX_CONTEXT_ROWS", 350)
    settings = dict(task="classification", recipe=None, members=1, amp=False, cached=False, share=False)
    short_memory(monkeypatch, int(memory.needed_bytes(300, 2_048, 5, **settings) / memory.BUDGET) + 1)
    with pytest.warns(RuntimeWarning, match="a context of 350 rows \\(the most this version of tabvd takes of the "
                                            "table's 400\\) of 5 columns is estimated to need .* random subsample "
                                            "of 300 rows") as caught:
        clf = estimator(arch_file, "classification", max_context="auto").fit(X, y, cat_idx)
    assert len(caught) == 1 and "None" not in str(caught[0].message)
    assert (clf.n_context_, clf.context_cap_, clf.memory_limited_) == (300, 300, True)


# --- max_context="auto" ---

@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_auto_context_keeps_every_row_with_memory_to_spare(arch_file, task, mode, monkeypatch):
    X, y, Xq, cat_idx = table(task, n=400)
    fixed = estimator(arch_file, task, **mode).fit(X, y, cat_idx)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        on_cpu = estimator(arch_file, task, max_context="auto", **mode).fit(X, y, cat_idx)  # no device memory to ask
        short_memory(monkeypatch, 40 * GIB)
        auto = estimator(arch_file, task, max_context="auto", **mode).fit(X, y, cat_idx)
    for est in (on_cpu, auto):
        assert (est.n_context_, est.context_cap_, est.memory_limited_) == (400, None, False)
        for a, b in zip(outputs(est, task, Xq), outputs(fixed, task, Xq)):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_auto_context_subsamples_when_memory_is_short(arch_file, task, mode, monkeypatch):
    X, y, Xq, cat_idx = table(task, n=400)
    members = dict(recipe=mode["recipe"], members=mode.get("num_estimators", 1))
    settings = dict(task=task, amp=False, cached=False, share=False, **members)
    free = int(memory.needed_bytes(300, 2_048, 5, **settings) / memory.BUDGET) + 1
    assert memory.needed_bytes(400, 2_048, 5, **settings) > memory.BUDGET * free
    short_memory(monkeypatch, free)
    with pytest.warns(RuntimeWarning, match="all 400 rows of 5 columns is estimated to need .* random subsample of "
                                            "(\\d+) rows \\(max_context=\"auto\"\\)") as caught:
        auto = estimator(arch_file, task, max_context="auto", **mode).fit(X, y, cat_idx)
    assert len(caught) == 1 and caught[0].filename == __file__
    assert auto.n_context_ == 300 == auto.context_cap_
    assert (auto.n_rows_in_, auto.memory_limited_) == (400, True)
    fixed = estimator(arch_file, task, max_context=auto.n_context_, **mode).fit(X, y, cat_idx)
    assert fixed.memory_limited_ is False  # the caller's own cap
    for a, b in zip(outputs(auto, task, Xq), outputs(fixed, task, Xq)):  # the subsample of that integer cap
        assert np.array_equal(a, b)
    short_memory(monkeypatch, 40 * GIB)  # a later fit with memory to spare: every row again
    assert auto.fit(X, y, cat_idx).n_context_ == 400 and auto.memory_limited_ is False


def test_auto_context_keeps_a_row_per_class_and_counts_the_caches(arch_file, monkeypatch):
    X, y, _, cat_idx = table("classification", n=400)
    short_memory(monkeypatch, 1)
    with pytest.warns(RuntimeWarning, match="random subsample of 256 rows"):
        clf = estimator(arch_file, "classification", max_context="auto").fit(X, y, cat_idx)
    assert clf.n_context_ == memory.MIN_CONTEXT_ROWS and len(clf.classes_) == 3
    if not hasattr(clf.model, "encode"):
        return  # this architecture has no context cache
    settings = dict(task="classification", recipe=None, members=1, amp=False)
    free = int(memory.needed_bytes(300, 2_048, 5, cached=False, **settings) / memory.BUDGET) + 1
    short_memory(monkeypatch, free)
    with pytest.warns(RuntimeWarning, match="random subsample"):
        cached = estimator(arch_file, "classification", max_context="auto", fit_mode="fit_with_cache")
        cached.fit(X, y, cat_idx)
    assert memory.MIN_CONTEXT_ROWS <= cached.n_context_ < 300  # the caches take a part of the memory


def test_auto_context_with_more_classes_than_outputs(arch_file, monkeypatch):
    """All sub-problems share one cap, estimated for all of them."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4)).astype(np.float32)
    y = np.arange(600) % 20  # 20 classes on a network of 8 outputs
    settings = dict(task="classification", recipe="tabvd", amp=False, cached=False)
    one = estimator(arch_file, "classification", recipe="tabvd", num_estimators=2).fit(X, y)
    copies = len(one.subproblems_)
    assert copies > 1 and one.n_context_ == 600
    free = int(memory.needed_bytes(500, 2_048, 4, members=2, copies=copies, **settings) / memory.BUDGET) + 1
    short_memory(monkeypatch, free)
    with pytest.warns(RuntimeWarning, match="random subsample") as caught:
        clf = estimator(arch_file, "classification", recipe="tabvd", num_estimators=2, max_context="auto").fit(X, y)
    assert len(caught) == 1
    assert clf.n_context_ == 500 and clf.memory_limited_
    assert {sub.n_context_ for sub in clf.subproblems_} == {clf.n_context_}
    assert clf.predict_proba(X[:7]).shape == (7, 20)


# --- query_chunk="auto" ---

@pytest.mark.parametrize("task", TASKS)
def test_auto_chunk_shrinks_when_memory_is_short(arch_file, task, monkeypatch):
    X, y, Xq, cat_idx = table(task, n=3_000, n_query=40)
    est = estimator(arch_file, task, query_chunk="auto").fit(X, y, cat_idx)
    assert est._query_rows() == 3_000
    short_memory(monkeypatch, 40 * GIB)
    assert est._query_rows() == 3_000
    short_memory(monkeypatch, int(memory.pass_bytes(3_000, 1_024, 5, task=task, amp=False) / memory.BUDGET) + 1)
    assert est._query_rows() == 1_024
    short_memory(monkeypatch, 1)
    assert est._query_rows() == memory.MIN_QUERY_ROWS
    est.query_chunk = 512  # the caller's own number is not changed
    assert est._query_rows() == 512


def fail_above(monkeypatch, est, most: int) -> list[int]:
    """Make every pass of more than `most` query rows fail as a device out of memory does; the query rows of the
    passes that were tried are appended to the list returned."""
    tried, passes = [], est._passes

    def limited(X, chunk_rows):
        tried.append(chunk_rows)
        if chunk_rows > most:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB.")
        yield from passes(X, chunk_rows)

    monkeypatch.setattr(est, "_passes", limited)
    return tried


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_out_of_memory_halves_the_auto_chunk(arch_file, task, mode, monkeypatch):
    X, y, Xq, cat_idx = table(task, n=40, n_query=700)
    monkeypatch.setattr(shared, "AUTO_QUERY_CHUNK_FLOOR", 2_048)
    reference = outputs(estimator(arch_file, task, query_chunk=512, query_pad=256, **mode).fit(X, y, cat_idx), task, Xq)
    est = estimator(arch_file, task, query_chunk="auto", query_pad=256, **mode).fit(X, y, cat_idx)
    tried = fail_above(monkeypatch, est, 512)
    with pytest.warns(RuntimeWarning, match="ran out of memory on cpu \\(CUDA out of memory\\); running it again "
                                            "with (1,024|512) query rows"):
        first = est.predict_proba(Xq) if task == "classification" else est.predict_quantiles(Xq)
    assert tried == [2_048, 1_024, 512]
    assert np.array_equal(first, reference[0] if task == "classification" else reference[1])


@pytest.mark.parametrize("task", TASKS)
def test_out_of_memory_is_raised_with_advice(arch_file, task, monkeypatch):
    X, y, Xq, cat_idx = table(task, n=40, n_query=30)
    est = estimator(arch_file, task, query_chunk=2_048).fit(X, y, cat_idx)  # a fixed chunk is not changed
    tried = fail_above(monkeypatch, est, 0)
    with pytest.raises(torch.OutOfMemoryError, match="a network pass does not fit in the memory of cpu for a context "
                                                     "of 40 rows of 5 columns.*max_context.*estimate_memory"):
        est.predict(Xq)
    assert tried == [2_048]
    est.query_chunk = "auto"
    tried.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(torch.OutOfMemoryError, match="a network pass does not fit"):
            est.predict(Xq)
    assert tried == [2_048, 1_024, 512, 256]  # down to MIN_QUERY_ROWS, then the error


def test_out_of_memory_in_the_caches_is_raised_with_advice(arch_file, monkeypatch):
    X, y, _, cat_idx = table("classification")
    clf = estimator(arch_file, "classification", fit_mode="fit_with_cache")
    if not hasattr(clf.model, "encode"):
        pytest.skip("this architecture has no context cache")

    def no_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(clf.model, "encode", no_memory)
    with pytest.raises(torch.OutOfMemoryError, match="the context caches of fit_mode \"fit_with_cache\" do not fit"):
        clf.fit(X, y, cat_idx)
    assert clf.caches_ is None


# --- a fit that fails, and the caches of an earlier fit ---

@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_a_fit_that_fails_leaves_the_estimator_as_it_was(arch_file, task, mode):
    X, y, Xq, cat_idx = table(task)
    est = estimator(arch_file, task, **mode)
    for bad in (dict(y=y[:-1]), dict(X=X[:, :3], y=y[:-1])):
        with pytest.raises(ValueError):
            est.fit(**{**dict(X=X, y=y, cat_idx=cat_idx), **bad})
        assert not hasattr(est, "inputs_") and not hasattr(est, "n_features_in_")
        with pytest.raises(RuntimeError, match="not fitted"):
            est.predict(Xq)
    before = outputs(est.fit(X, y, cat_idx), task, Xq)
    state = set(est.__dict__)
    wide = np.concatenate([X, X[:, :2]], axis=1)
    for bad in (dict(X=wide, y=y[:-1]), dict(X=wide, y=y, cat_idx=[99]), dict(X=X[:, :3], y=y[:-1], cat_idx=None)):
        with pytest.raises(ValueError):
            est.fit(**{**dict(X=X, y=y, cat_idx=cat_idx), **bad})
        assert set(est.__dict__) == state and est.n_features_in_ == X.shape[1] and est.n_rows_in_ == len(X)
        after = outputs(est, task, Xq)
        assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def test_a_failed_fit_keeps_the_fitted_subproblems(arch_file):
    X, y, Xq, cat_idx = table("classification", n=120, n_classes=40)
    clf = estimator(arch_file, "classification", recipe=None)
    if clf.model.num_outputs >= 40:
        pytest.skip("this network has an output per class")
    before = clf.fit(X, y, cat_idx).predict_proba(Xq)
    subproblems = clf.subproblems_
    with pytest.raises(ValueError):
        clf.fit(X, y[:-1], cat_idx)
    assert clf.subproblems_ is subproblems and np.array_equal(clf.predict_proba(Xq), before)


def test_a_refit_frees_the_caches_before_it_measures_the_memory(arch_file, monkeypatch):
    """The caches of an earlier fit, the sub-problems' too, are dropped before the automatic cap reads the free
    memory: they would count as memory in use and cut the new context for nothing."""
    X, y, _, cat_idx = table("classification", n=120, n_classes=40)
    clf = estimator(arch_file, "classification", recipe=None, max_context="auto", fit_mode="fit_with_cache")
    if not hasattr(clf.model, "encode") or clf.model.num_outputs >= 40:
        pytest.skip("needs a context cache and more classes than outputs")
    clf.fit(X, y, cat_idx)
    assert all(sub.caches_ is not None for sub in clf.subproblems_)
    earlier, held = clf.subproblems_, []

    def free(device):
        held.append([sub.caches_ for sub in earlier])
        return 1_000 * GIB

    monkeypatch.setattr(memory, "free_bytes", free)
    clf.fit(X, y, cat_idx)
    assert held and all(cache is None for caches in held for cache in caches)
    assert clf.n_context_ == 120 and not clf.memory_limited_


def test_missing_caches_are_built_before_the_chunk_retry(arch_file, monkeypatch):
    """Caches that a prediction has to build (after to(), say) and that do not fit raise at once: the retry with
    fewer query rows is for passes."""
    X, y, Xq, cat_idx = table("classification")
    clf = estimator(arch_file, "classification", fit_mode="fit_with_cache", query_chunk="auto")
    if not hasattr(clf.model, "encode"):
        pytest.skip("this architecture has no context cache")
    clf.fit(X, y, cat_idx).to("cpu")
    assert clf.caches_ is None

    def no_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(clf.model, "encode", no_memory)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "running it again with fewer query rows"
        with pytest.raises(torch.OutOfMemoryError, match="the context caches of fit_mode \"fit_with_cache\" do not"):
            clf.predict(Xq)


# --- members that share kept caches ---

def test_shared_query_rows():
    rows = memory.shared_query_rows
    assert rows(2_048, 20, 1) == 2_048 and rows(100_000, 500, 1) == 100_000
    assert rows(2_048, 20, 7) == 2_048  # 286,720 cells: within SHARED_QUERY_CELLS
    assert rows(2_048, 500, 5) == 256  # at most the cells of one member's chunk (409 rows), in multiples of 256
    assert rows(8_192, 500, 2) == 4_096 and rows(8_192, 500, 5) == 1_536
    assert rows(300, 500, 7) == 256 and rows(100, 5_000, 7) == 100  # at least 256, at most the chunk
    settings = dict(task="classification", recipe="sdm", members=8, amp=True, cached=True)
    assert memory.shared_members(100, 2_048, 500, 8, cached=True) == 5
    assert memory.prediction_bytes(100, 2_048, 500, **settings) == memory.pass_bytes(100, 256, 500, members=5)
    assert memory.prediction_bytes(100, 2_048, 500, share=False, **settings) == memory.pass_bytes(100, 2_048, 500)
    # the automatic context cap does not count shared passes: the bisection needs more rows to need more memory
    needs = [memory.needed_bytes(n, 2_048, 500, share=False, **settings) for n in (64, 128, 256, 512, 1_024)]
    assert needs == sorted(needs)


@pytest.mark.parametrize("task", TASKS)
def test_members_sharing_caches_take_the_query_rows_in_parts(cached_file, task, monkeypatch):
    X, y, Xq, cat_idx = table(task, n_query=40)
    mode = dict(recipe="sdm", num_estimators=3, fit_mode="fit_with_cache", query_pad=None)
    alone = outputs(estimator(cached_file, task, **mode).fit(X, y, cat_idx), task, Xq)
    monkeypatch.setattr(shared, "PASS_DEVICES", ("cuda", "cpu"))  # the tests run on the CPU
    est = estimator(cached_file, task, **mode).fit(X, y, cat_idx)
    assert max(len(group) for group, _ in est.caches_) > 1
    sizes, query = [], est.model.query

    def counted(cache, x_query):
        sizes.append(tuple(x_query.shape[:2]))
        return query(cache, x_query)

    monkeypatch.setattr(est.model, "query", counted)
    whole = outputs(est, task, Xq)
    assert all(rows == 40 for _, rows in sizes)
    monkeypatch.setattr(memory, "shared_query_rows", lambda rows, columns, members: rows if members == 1 else 16)
    sizes.clear()
    parts = outputs(est, task, Xq)
    assert {rows for members, rows in sizes if members > 1} == {16, 8}
    for a, b, c in zip(alone, whole, parts, strict=True):
        if a.dtype.kind == "f":
            assert np.allclose(a, b, atol=2e-4, rtol=1e-4) and np.allclose(b, c, atol=2e-4, rtol=1e-4)
        else:
            assert np.array_equal(a, b) and np.array_equal(b, c)
