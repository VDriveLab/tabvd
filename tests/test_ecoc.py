"""More classes than the network has outputs (tabvd.ecoc): the code book, the merge, and the classifier on them."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch
from tiny import TINY, network_calls, table, write_tiny
from torch import nn

import tabvd
from tabvd.ecoc import code_book, merge_probabilities, num_subproblems

SIZES = [(33, 32), (100, 32), (248, 32), (249, 32), (1000, 32), (9, 8), (12, 2), (3, 2)]  # (classes, outputs)
M = TINY["num_classes"]  # 8: the outputs of the tiny networks
K = 12
T = num_subproblems(K, M)
MODES = [dict(recipe=None), dict(recipe="sdm", num_estimators=2), dict(recipe="tabvd", num_estimators=3)]
MODE_IDS = ["single", "sdm2", "tabvd3"]


def classifier(path, **settings):
    return tabvd.TabVDClassifier(tabvd.load_network(path, "classification"), device="cpu", **settings)


def book_of(num_classes, max_classes, seed=0):
    return code_book(num_classes, max_classes, np.random.default_rng(seed))


def sub_answers(book, max_classes, proba):
    """The probabilities of every sub-problem's labels under the class probabilities proba (R, K)."""
    return [np.stack([proba[:, codes == j].sum(1) for j in range(max_classes)], axis=1) for codes in book]


# --- the code book ---

@pytest.mark.parametrize("num_classes, size", [(2, 1), (32, 1), (33, 8), (248, 8), (249, 9), (500, 17), (1000, 33),
                                               (1024, 34), (1025, 34)])
def test_the_number_of_subproblems(num_classes, size):
    assert num_subproblems(num_classes, 32) == size


@pytest.mark.parametrize("num_classes, max_classes", SIZES)
def test_code_book(num_classes, max_classes):
    book = book_of(num_classes, max_classes)
    rest = max_classes - 1
    assert book.shape == (num_subproblems(num_classes, max_classes), num_classes)
    for codes in book:  # every label is used; all but the rest by one class
        counts = np.bincount(codes)
        assert len(counts) == max_classes and (counts[:rest] == 1).all()
        assert counts[rest] == num_classes - rest
    own = (book != rest).sum(axis=0)
    assert own.min() >= 1 and own.max() - own.min() <= 1
    assert len(np.unique(book, axis=1).T) == num_classes  # every two classes differ in some sub-problem


def test_the_code_book_depends_on_the_generator_only():
    assert np.array_equal(book_of(40, 32), book_of(40, 32))
    assert not np.array_equal(book_of(40, 32), book_of(40, 32, seed=1))


def test_refused_sizes():
    with pytest.raises(ValueError, match="32 classes need no code book"):
        book_of(32, 32)
    with pytest.raises(ValueError, match="max_classes must be at least 2"):
        book_of(5, 1)


# --- the merge ---

@pytest.mark.parametrize("num_classes, max_classes", SIZES)
def test_merge(num_classes, max_classes):
    """Sub-problems answered with one distribution give it back; answered with certainty, the right class."""
    book = book_of(num_classes, max_classes)
    proba = np.random.default_rng(1).dirichlet(np.ones(num_classes), size=20)
    merged = merge_probabilities(book, iter(sub_answers(book, max_classes, proba)))
    assert merged.shape == (20, num_classes) and merged.dtype == np.float32
    np.testing.assert_allclose(merged, proba, rtol=1e-5, atol=1e-7)
    perfect = np.eye(num_classes, dtype=np.float32)
    merged = merge_probabilities(book, sub_answers(book, max_classes, perfect))
    np.testing.assert_allclose(merged, perfect, atol=1e-6)


def test_merge_of_answers_that_disagree():
    """The mean log-probability over the sub-problems where a class has its own label, then a softmax."""
    book = book_of(11, 4)
    answers = np.random.default_rng(0).dirichlet(np.ones(4), size=(len(book), 6))
    scores = np.array([[np.mean([np.log(answers[t, r, book[t, c]]) for t in range(len(book)) if book[t, c] != 3])
                        for c in range(11)] for r in range(6)])
    expected = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    merged = merge_probabilities(book, answers)
    np.testing.assert_allclose(merged, expected, rtol=1e-5)
    np.testing.assert_allclose(merged.sum(axis=1), 1.0, atol=1e-6)


def test_merge_edge_cases():
    book = book_of(11, 4)
    contradiction = np.zeros((len(book), 2, 4), dtype=np.float32)
    contradiction[:, :, 3] = 1.0  # every sub-problem is certain of the rest: no class is preferred
    np.testing.assert_allclose(merge_probabilities(book, contradiction), 1 / 11, rtol=1e-6)
    contradiction[2, 0] = np.nan
    merged = merge_probabilities(book, contradiction)
    assert np.isnan(merged[0]).all() and np.isfinite(merged[1]).all()
    assert merge_probabilities(book, contradiction[:, :0]).shape == (0, 11)
    with pytest.raises(ValueError):
        merge_probabilities(book, contradiction[1:])


def test_merge_is_the_softmax_of_sdms_scores():
    ecoc = pytest.importorskip("sdm.models.base.ecoc").ECOC(max_classes=8)
    logits = 5 * torch.randn(num_subproblems(40, 8), 6, 8, generator=torch.Generator().manual_seed(0))
    seen = []

    def model(x, y):  # the labels of a context with one row per class are the code book
        seen.append(y)
        return logits

    scores = ecoc(model, torch.zeros(46, 2), torch.arange(40), num_classes=40)
    merged = merge_probabilities(seen[0].numpy(), torch.softmax(logits, -1).numpy())
    np.testing.assert_allclose(merged, torch.softmax(scores, -1).numpy(), rtol=1e-4, atol=1e-7)


# --- the classifier ---

class NearestLabels(nn.Module):
    """Class logits from the context: 40 for the label of the context row nearest to the query row, else 0."""
    task, num_outputs = "classification", 32

    def forward(self, src, context_size, *, cat_mask=None, standardized=False, output=None):
        x, y = src
        nearest = torch.cdist(x[0, context_size:], x[0, :context_size]).argmin(dim=1)
        return 40.0 * nn.functional.one_hot(y[0, nearest].long(), 32).float()[None]


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("num_classes", [33, 50, 300])
def test_the_right_class_is_found(num_classes, mode):
    """A stand-in network that answers from the context rows' features, strings as labels."""
    rng = np.random.default_rng(0)
    centers = rng.normal(scale=10, size=(num_classes, 4))
    label = rng.permutation(np.arange(3 * num_classes) % num_classes)
    names = np.array([f"c{i:03d}" for i in range(num_classes)])
    X = centers[label] + rng.normal(scale=0.01, size=(len(label), 4))
    clf = tabvd.TabVDClassifier(NearestLabels(), device="cpu", **mode).fit(X, names[label])
    assert np.array_equal(clf.classes_, names) and clf.code_book_.shape == (len(clf.subproblems_), num_classes)
    proba = clf.predict_proba(centers)
    assert proba.shape == (num_classes, num_classes) and proba.dtype == np.float32
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(clf.predict(centers), names)


@pytest.mark.parametrize("recipe", [None, "sdm", "tabvd"])
def test_more_than_32_classes(tmp_path, recipe):
    path = tmp_path / "c32.safetensors"
    write_tiny(path, num_classes=32, architecture="tabvd_v1_0")
    X, y, Xq, cat_idx = table("classification", n=120, n_classes=40)
    clf = classifier(path, recipe=recipe, num_estimators=None if recipe is None else 2).fit(X, y, cat_idx)
    proba = clf.predict_proba(Xq)
    assert clf.classes_.tolist() == sorted(set(y)) and len(clf.subproblems_) == 8
    assert proba.shape == (len(Xq), 40) and (proba >= 0).all() and np.allclose(proba.sum(1), 1.0, atol=1e-5)
    assert np.array_equal(clf.predict(Xq), clf.classes_[proba.argmax(1)])


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("max_context", [None, 40])
def test_the_subproblems_are_ordinary_fits(arch_file, mode, max_context):
    """The prediction is the merge of T classifiers fitted on the sub-problems' labels, each at the cost of one."""
    X, y, Xq, cat_idx = table("classification", n_classes=K)
    settings = dict(max_context=max_context, query_chunk=10, seed=3, **mode)
    clf = classifier(arch_file, **settings).fit(X, y, cat_idx)
    assert clf.n_context_ == (max_context or len(X)) and clf.predict_proba(Xq[:0]).shape == (0, K)
    codes = clf.code_book_[:, np.unique(y, return_inverse=True)[1]]
    alone = [classifier(arch_file, **settings).fit(X, labels, cat_idx) for labels in codes]
    with network_calls(alone[0].model) as one:
        alone[0].predict_proba(Xq)
    with network_calls(clf.model) as all_:
        proba = clf.predict_proba(Xq)
    assert len(codes) == T and len(all_) == T * len(one)
    np.testing.assert_array_equal(proba, merge_probabilities(clf.code_book_, [c.predict_proba(Xq) for c in alone]))
    assert np.array_equal(proba, classifier(arch_file, **settings).fit(X, y, cat_idx).predict_proba(Xq))
    assert all(sub.model is clf.model for sub in clf.subproblems_)


def test_context_rows_above_the_cap(tiny_file):
    """Recipe "tabvd" draws and corrects by the labels of the sub-problem; a class with its own label keeps a row."""
    rng = np.random.default_rng(0)
    y = rng.permutation(np.concatenate([np.arange(K), rng.integers(0, 3, size=300)]))  # nine classes of one row
    X = rng.normal(size=(len(y), 3))
    clf = classifier(tiny_file, recipe="tabvd", num_estimators=2, max_context=30).fit(X, y)
    for codes, sub in zip(clf.code_book_, clf.subproblems_, strict=True):
        labels, members = codes[y], sub.ensemble_
        for rows, shift in zip(members.rows, members.prior_shift.numpy(), strict=True):
            drawn = np.bincount(labels[rows], minlength=M)
            assert len(rows) == 30 and drawn.min() >= 1
            np.testing.assert_allclose(shift, np.log(np.bincount(labels) / len(y) / (drawn / 30)), atol=1e-5)
    clf.max_context = K - 1
    with pytest.raises(ValueError, match="max_context \\(11\\) is below the number of classes \\(12\\)"):
        clf.fit(X, y)




@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_the_state_of_the_subproblems(cached_file, mode):
    """The context caches, a pickle, to(), and the settings that may change between calls."""
    X, y, Xq, cat_idx = table("classification", n_classes=K)
    plain = classifier(cached_file, **mode).fit(X, y, cat_idx)
    expected = plain.predict_proba(Xq)
    assert plain.cache_nbytes() == 0
    clf = classifier(cached_file, fit_mode="fit_with_cache", **mode).fit(X, y, cat_idx)
    held = clf.cache_nbytes()
    assert held == sum(sub.cache_nbytes() for sub in clf.subproblems_) > 0

    def refuse(*args, **kw):
        raise AssertionError("a cached prediction does not encode the context")

    clf.model.encode = refuse
    try:
        np.testing.assert_allclose(clf.predict_proba(Xq), expected, atol=2e-4, rtol=1e-3)
    finally:
        del clf.model.encode
    clone = pickle.loads(pickle.dumps(clf))
    assert clone.cache_nbytes() == 0 and all(sub.model is clone.model for sub in clone.subproblems_)
    np.testing.assert_allclose(clone.predict_proba(Xq), expected, atol=2e-4, rtol=1e-3)
    assert clone.cache_nbytes() == held and clone.to("cpu").cache_nbytes() == 0
    clone.fit_mode, clone.query_chunk = "fit_preprocessors", 7
    np.testing.assert_allclose(clone.predict_proba(Xq), expected, atol=2e-4, rtol=1e-3)
    assert clone.cache_nbytes() == 0 and {sub.query_chunk for sub in clone.subproblems_} == {7}
    clone.query_chunk = 0
    with pytest.raises(ValueError, match="query_chunk must be"):
        clone.predict_proba(Xq)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_a_new_fit_replaces_the_subproblems(tiny_file, mode):
    many, few = table("classification", n_classes=K), table("classification", n_classes=3)
    Xq = few[2]
    fresh = [classifier(tiny_file, **mode).fit(X, y, cat).predict_proba(Xq) for X, y, _, cat in (many, few)]
    clf = classifier(tiny_file, **mode)
    for (X, y, _, cat), expected, split in ((many, fresh[0], True), (few, fresh[1], False), (many, fresh[0], True)):
        clf.fit(X, y, cat)
        assert (clf.subproblems_ is not None) == (clf.code_book_ is not None) == split
        assert np.array_equal(clf.predict_proba(Xq), expected)
