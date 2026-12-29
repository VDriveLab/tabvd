# Limits

## Table sizes

| | Trained on | Accepted | Above it |
|---|---|---|---|
| Context rows | up to 10,240 | 1,000,000 | `max_context="auto"` draws a subsample; otherwise `fit` raises a `ValueError` |
| Columns | up to 100 | any number, within the cells | a processed member keeps 500 (below) |
| Context cells (rows times columns) | | 10,000,000 | `max_context="auto"` draws a subsample; otherwise `fit` raises a `ValueError` |
| Query rows | | any number | predicted in chunks |
| Classes | 32 per network pass | any number | above 32: sub-problems (below) |

- The current revision of `tabvd-small-v1.0` is the end of its second training stage, on synthetic tables of up to
  10,240 rows and 100 columns. Larger tables run, but they are outside what the model saw in training. The third
  stage, on up to 60,000 rows, will be a new revision of the weights.
- The limits of 1,000,000 context rows and 10,000,000 context cells belong to this version of the package, not to the
  network, and may change. They count the context after `max_context` and the columns after
  [the encoding](usage.md#text-categories-and-dates), so a table of any size can be passed to `fit`. With
  `max_context="auto"` (the default of `from_pretrained`) a table above them gets a context of as many rows as they
  allow, 1,000,000 or 10,000,000 divided by the columns: a random subsample, drawn as `max_context=n` draws it, with a
  `RuntimeWarning`; [the memory of the device](#memory) may lower the rows further. With `max_context=None`, or an
  integer that leaves the context above the limits, `fit` raises a `ValueError` that names the largest integer.
- More than 32 classes: with K classes the classifier fits T sub-problems on the same rows (error-correcting output
  codes, `tabvd.ecoc`). In each, 31 classes keep a label of their own and the others share one; the probabilities of
  the sub-problems are merged into K class probabilities. T is 8 for 33 to 248 classes and `ceil(K / 31)` above (17
  for 500 classes), and `fit`, `predict` and the memory of the fitted tables and caches cost T times as much. At or
  below 32 classes nothing changes. `clf.code_book_` and `clf.subproblems_` hold the split.

## Memory

Memory grows with the context rows, the query rows per network pass and the columns. `tabvd.estimate_memory` gives
the device memory a table needs, in bytes:

```python
tabvd.estimate_memory(context_rows=50_000, features=40) / 2**30      # about 17 (GiB), under bfloat16
tabvd.estimate_memory(50_000, 40, query_rows=2_048) / 2**30          # about 9, with fewer query rows per pass
```

It is a fit to measurements on one GPU type (an NVIDIA L40S; 116 runs, tables of up to 150,000
rows and 300 columns). The memory a pass allocates at its peak is about 2.5 KB per cell (context plus query rows,
times columns) under bfloat16 and 4.9 KB in float32, plus about 9 KB per row. A device has to offer more than that,
because freed memory cannot all be reused at once: under a cap on the device memory a pass ran in 1.15 to 1.7 times
its allocated peak, and the estimate is 1.7 times it. So it is usually above what a prediction needs, by up to a
half, and without a cap torch may reserve more than it (up to 2.4 times the allocated peak was seen). It does not
include the weights. With `fit_mode="fit_with_cache"` the caches count as well: building them takes the caches
and about one pass over the context, and ran in up to 1.25 times that. On a CUDA device the estimators use the
estimate as follows; on the CPU none of it applies.

- `max_context="auto"` (the default of `from_pretrained`): `fit` keeps every row (of a table above
  [the limits](#table-sizes): the rows they allow) when a pass with them fits in 90% of the free device memory.
  Otherwise the context is a random subsample of as many rows as fit, drawn as `max_context=n` draws it, and a
  `RuntimeWarning` gives the numbers; `est.memory_limited_` is `True` then, and `est.n_context_` the rows in use.
  `max_context=None` keeps every row whatever the estimate says.
- `query_chunk="auto"`: a prediction takes fewer query rows per pass when a pass of as many as the context has does
  not fit, down to 256.
- A pass that still runs out of memory is run again with half the query rows (`query_chunk="auto"` only; a
  `RuntimeWarning` says so). When 256 query rows do not fit either, the error is raised with the settings to change:
  a smaller `max_context`, fewer `num_estimators`, or `fit_mode="fit_preprocessors"`.

## Other limits

- A processed member keeps at most 500 columns (the first 500 after its column shuffle): every member of recipe
  `"sdm"`, and every member of recipe `"tabvd"` but member 0. Member 0 of `"tabvd"` and a single pass take every
  column. With recipe `"sdm"`, `fit` gives a `RuntimeWarning` when the members together cannot hold every column.
- Without `fit_mode="fit_with_cache"` every call of `predict` encodes the context again, so many small calls on a
  large context are slow; with it, the caches of all members must fit on the device next to a prediction.
- Predictions of a query row do not depend on the other query rows or on `query_chunk`, up to floating-point
  rounding: none in float32 on the tables we compared, and under bfloat16 a few rows in a thousand had a class
  probability that moved by more than 0.01 (at most 0.05) between chunk sizes.
- With a recipe, the same seed gives slightly different predictions on a GPU than on the CPU (see
  [Reproducibility](inference-recipes.md#reproducibility)).
- A `RuntimeWarning` names a member whose network output is not finite: the combined prediction is not reliable then.
- Regression does not extrapolate: the predictive distribution is read out of bins of the context targets, so
  every predicted quantile, and with it the mean, lies between the smallest and the largest target in the
  context. A table whose test targets leave the range of its training targets (a trend, for example) is predicted
  at the edge of that range.
