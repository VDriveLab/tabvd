"""More classes than the network has outputs: error-correcting output codes (https://arxiv.org/abs/cs/9501101).

Copyright (c) 2026 VDrive Lab. Licensed under the Apache License, Version 2.0.

A network of M class outputs (32 for the released models) answers a table of K > M classes in T sub-problems. A
sub-problem is the same table with other labels: M - 1 classes keep a label of their own (0..M-2, in random order), and
all others share the label M - 1, "the rest". The code book (code_book) holds the label of every class in every
sub-problem; merge_probabilities puts the T answers together: the score of a class is the mean of its log-probability
over the sub-problems in which it has its own label, and the probabilities are the softmax of the scores. Sub-problems
that all answer with one distribution over the K classes (the rest with the sum of its classes) give that distribution
back.

    T = max(ceil(K / (M - 1)), 4 * d),  d the smallest integer with M^d >= K

so for M = 32 it is 8 up to K = 248 and ceil(K / 31) above (17 for 500 classes, 33 for 1,000). Every class has its own
label in at least one sub-problem, hence every two classes differ in one, and the numbers of sub-problems in which the
classes have their own label differ by at most one.

tabvd.classifier.TabVDClassifier fits and predicts the sub-problems and calls this module; nothing here runs a network.

Based on, with modifications: structured-data-models (https://github.com/NVIDIA/structured-data-models, v0.4.0),
sdm/models/base/ecoc.py: the number of sub-problems, the drawing of the code book and the scores. Copyright (c) 2026,
NVIDIA CORPORATION & AFFILIATES. All rights reserved. Licensed under the Apache License, Version 2.0. It follows the
many-class classifier of TabPFN Extensions (https://github.com/PriorLabs/tabpfn-extensions). Copyright 2025 Prior Labs
GmbH. Licensed under the Apache License, Version 2.0.

Modifications: numpy instead of torch, so the draws are others; the merge takes one sub-problem's probabilities at a
time instead of the logits of a batch, bounds them from below and returns probabilities; no context cache, no ensemble
members (every sub-problem is a complete fit with the members of its recipe, and all members share the code book).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

DRAWS, SEARCH_CLASSES = 50, 200  # the code books compared, and the most classes for it (the search is quadratic in K)
PROBABILITY_FLOOR = float(np.finfo(np.float32).tiny)  # below it (1.2e-38) a probability counts as this one: no log(0)


def num_subproblems(num_classes: int, max_classes: int) -> int:
    """T, the sub-problems for num_classes classes on a network of max_classes outputs (1 when they fit)."""
    if num_classes <= max_classes:
        return 1
    if max_classes < 2:
        raise ValueError(f"max_classes must be at least 2 to split a table into sub-problems, got {max_classes}")
    digits = 1
    while max_classes**digits < num_classes:
        digits += 1
    return max(-(-num_classes // (max_classes - 1)), 4 * digits)


def code_book(num_classes: int, max_classes: int, rng: np.random.Generator) -> np.ndarray:
    """(T, num_classes) int64: the label 0..max_classes-1 of every class in every sub-problem, max_classes - 1 being the
    label of the rest; num_classes is above max_classes, and every sub-problem uses every label. A sub-problem gives own
    labels to the classes that had one least often so far, ties broken at random. Up to SEARCH_CLASSES classes the best
    of DRAWS books is taken: the largest number of sub-problems that tell the closest two classes apart, then the
    largest sum of it over all pairs."""
    if num_classes <= max_classes:
        raise ValueError(f"{num_classes} classes need no code book on a network of {max_classes} outputs")
    size, rest = num_subproblems(num_classes, max_classes), max_classes - 1
    draws = DRAWS if num_classes <= SEARCH_CLASSES else 1
    books = np.full((draws, size, num_classes), rest, dtype=np.int64)
    coverage = np.zeros((draws, num_classes))
    for t in range(size):
        own = np.argsort(coverage + 0.1 * rng.random((draws, num_classes)), axis=1)[:, :rest]
        labels = rng.permuted(np.tile(np.arange(rest), (draws, 1)), axis=1)
        np.put_along_axis(books[:, t], own, labels, axis=1)
        coverage += books[:, t] != rest
    if draws == 1:
        return books[0]
    distance = sum((codes[:, :, None] != codes[:, None, :]).astype(np.int64) for codes in books.swapaxes(0, 1))
    pairs = distance[:, *np.triu_indices(num_classes, k=1)]
    return books[np.lexsort((pairs.sum(axis=1), pairs.min(axis=1)))[-1]]


def merge_probabilities(book: np.ndarray, probabilities: Iterable[np.ndarray]) -> np.ndarray:
    """The answers of the T sub-problems of a code_book, (R, max_classes) probabilities each, in the order of the book
    -> (R, K) float32 probabilities of the K classes. They are read one at a time, so an iterator holds one in memory.
    A row that is NaN in a sub-problem is NaN in the result."""
    scores, count = 0.0, np.zeros(book.shape[1])
    for codes, proba in zip(book, probabilities, strict=True):
        own = codes != proba.shape[1] - 1
        # the columns of the rest are computed too and set to 0: they are not evidence about any one class
        scores = scores + np.where(own, np.log(np.maximum(proba[:, codes].astype(np.float64), PROBABILITY_FLOOR)), 0.0)
        count += own
    scores = scores / count
    out = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (out / out.sum(axis=1, keepdims=True)).astype(np.float32)
