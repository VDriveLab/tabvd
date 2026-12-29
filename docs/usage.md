# Using the estimators

Inputs, outputs and settings of `TabVDClassifier` and `TabVDRegressor`. The [README](../README.md) has the
installation and a quick start; the other guides are listed [there](../README.md#documentation).

## Inputs and outputs

- `X` is a `(rows, features)` table: a numpy array, a pandas DataFrame, or anything `numpy` converts to an array
  (the package does not need pandas). `NaN`, `None`, `pandas.NA` and `NaT` mark a missing value; infinite cells are
  treated as missing. The features need no scaling: the recipe or the model standardizes them.
- Categorical columns held as numbers go in as non-negative integer codes; name them with
  `fit(X, y, cat_idx=[2, 5])`, by position or, for a DataFrame, by column name.
- Columns that are not numbers are encoded in `fit`, and `predict` encodes its table the same way (see
  [Text, categories and dates](#text-categories-and-dates)).
- Classification: `y` holds labels of one sortable type (strings or integers). `clf.classes_` lists them in the
  order of the columns of `predict_proba`.
- Regression: `y` holds finite numbers. `predict` returns the mean of the predictive distribution;
  `predict_quantiles` returns 999 quantiles (levels 0.001 to 0.999) on the standardized scale of `y`.
- `fit` keeps the training rows as the context (with a recipe it also fits each member's preprocessing); no
  weights change. `est.to("cuda")` moves an estimator, the network and everything fitted, to another device. A
  fitted estimator can be pickled; the pickle holds the whole network (about the size of its weights file), and as
  with any pickle, only load one you trust.

## Settings

Settings of `from_pretrained` and of the constructors (also attributes of an estimator):

| Setting | `from_pretrained` | Constructor | Meaning |
|---|---|---|---|
| `device` | CUDA when available | the same | where the network runs |
| `recipe` | `"tabvd"`, [the default recipe](inference-recipes.md) | `None` | `"tabvd"` or `"sdm"`: an ensemble; `None`: one forward pass on the raw features |
| `num_estimators` | 8 | 8 with a recipe | members of the ensemble |
| `recipe_options` | `None` | `None` | options of recipe `"tabvd"`, a dict; `None`: [their defaults](inference-recipes.md#options-of-recipe-tabvd) |
| `max_context` | `"auto"` | `None` | cap on the context rows (a random subsample, stratified for classification). `None`: every row; `"auto"`: every row unless the table is above [the size limits](limits.md#table-sizes) or the GPU memory is short, see [Memory](limits.md#memory) |
| `fit_mode` | `"fit_preprocessors"` | the same | `"fit_with_cache"`: `fit` also encodes the context in the network and keeps it, see [Speed and the context cache](#speed-and-the-context-cache) |
| `query_chunk` | `"auto"` | 2048 | query rows per network pass; `"auto"`: as many as the context has rows, at least 2048, fewer when the GPU memory is short |
| `query_pad` | 256 | `None` | pad the query rows of a forward pass to a multiple of this many rows |
| `seed` | 0 | 0 | seeds the ensemble's draws and the subsample of a capped context |
| `amp` | `"auto"` | `True` | bfloat16 autocast on CUDA (`"auto"`: when the weights file asks for it); float32 on the CPU |

With `max_context=n` the context is a random subsample of n rows, stratified for classification; with a recipe each
member draws its own (see [Context cap](inference-recipes.md#context-cap)). After `fit`, `est.n_rows_in_` is the
number of rows passed, `est.n_context_` the context rows in use and `est.context_cap_` the cap that applied (`None`:
every row is in the context).

The query rows are predicted in chunks. `query_chunk="auto"` (the default of `from_pretrained`) takes as many query
rows per pass as the context has rows, at least 2048, so a pass holds at most about twice the memory the context alone
needs (fewer when the GPU memory is short, see [Memory](limits.md#memory)); a fixed number bounds the memory of a pass instead.
`query_pad=256` (the default of `from_pretrained`) pads the query rows of every pass to a multiple of 256 rows, so
calls whose row counts round up to the same multiple of 256 run the same shapes and a row gets the same prediction
alone or in a batch; `None` runs exactly the rows given.

## Text, categories and dates

A table with columns that are not numbers is encoded by `tabvd.inputs.InputEncoder`; a table of numbers passes
through unchanged. The type of a column is decided in `fit`:

| Column | Becomes |
|---|---|
| numbers, booleans | the values; a column named in `cat_idx` is read as category codes (non-negative whole numbers) |
| text, pandas `category`, a text or date column named in `cat_idx` | one categorical column of codes; a value that `fit` did not see is missing in `predict` |
| dates: a datetime dtype, date objects, or ISO texts (`2024-03-01`, `2024-03-01 14:30`) | numeric columns: days since 1970-01-01 (the time as a fraction), year, month, day of the month, weekday, and the hour when a time is not midnight |
| durations (timedelta) | the duration in days |
| text that reads as numbers (`"3.5"`) | the numbers; name the column in `cat_idx` when it holds identifiers |
| free text: long, mostly distinct values with spaces | refused with a `ValueError` that names the column; encode it yourself (an embedding, say) or drop it |

```python
clf.fit(frame, y, cat_idx=["zip_code"])     # a DataFrame with text, category, date and number columns
clf.predict(other_frame)                    # the same columns, by name and order
clf.inputs_.feature_names_out_              # the columns the network sees, e.g. "signup__year", "signup__weekday"
```

Category values are matched by their text, and a whole number by its digits: `1`, `1.0` and `"1"` are one value, so
a column that pandas turned into floats for one missing cell still matches. When no value of a category column was
seen in `fit`, `predict` says so in a `RuntimeWarning`. A column of numbers named in `cat_idx` keeps its values: they
are the codes, and a value `fit` did not see stays what it is; turn such a column into text
(`frame["zip_code"].astype(str)`) to have it encoded. A categorical column whose values are mostly distinct looks
like an identifier: `fit` names such columns in a `RuntimeWarning`, since a value not seen in `fit` carries no
information. `est.n_features_in_` counts the columns of the
table and `est.n_features_` those after the encoding. The fine-tuning wrappers take the same tables.

## Predicted distribution

A regressor predicts a distribution of the target for every row, given by its quantiles; `predict` returns the mean of
that distribution. `tabvd.visualization` draws it with matplotlib, which the extra `plot` adds to an installed package:

```bash
pip install "tabvd[plot]"
```

With `reg` and the data of the [Quick start](../README.md#quick-start):

```python
from tabvd.visualization import plot_predicted_density_map, plot_predicted_distribution

# one panel per row: the density, the central 80% interval, the mean, the median and the observed target
axes = plot_predicted_distribution(reg, X_test[:3], y_true=y_value[200:203])
axes[0].figure.savefig("distribution.png")

# many rows side by side: feature 0 swept over a range, the other features held at 0
values = np.linspace(-2, 2, 50)
X_sweep = np.zeros((50, 5), dtype=np.float32)
X_sweep[:, 0] = values
ax = plot_predicted_density_map(reg, X_sweep, x=values)
ax.figure.savefig("density_map.png")
```

For plots of your own, `predicted_density(quantiles, grid, bandwidth)` returns the density as a numpy array and does not
need matplotlib. The density is smoothed for display, and the predicted distribution ends at the range of the context
targets. Both plots are shown in the notebook
[`examples/notebooks/predicted_distribution.ipynb`](../examples/notebooks/predicted_distribution.ipynb).

## Speed and the context cache

What a query row reads from the context does not depend on the query row, so the network encodes the context once
and predicts any number of rows against the result (the context cache). `fit_mode` says when that happens:

- `"fit_preprocessors"` (default): `fit` stores the context and fits the recipe's preprocessing. Every call of
  `predict` encodes the context, once per member, and drops the cache when it returns. Nothing stays on the device
  between calls.
- `"fit_with_cache"`: `fit` also encodes the context and keeps the cache of every member, so a later `predict` costs
  its query rows only. Use it when one fitted estimator answers many calls. The cache takes device memory in
  proportion to the context: under bfloat16 about 33 KB per context row, 0.75 MB per feature column and 130 bytes per
  cell (context rows times columns), per member: 3.4 GB for 100,000 rows of 10 columns, 0.55 GB for 2,000 rows of 500
  columns; in float32 the first two parts double. `est.cache_nbytes()` gives the bytes in use. The caches are rebuilt
  after `to()` and after a change of `amp`, and a pickle does not hold them.

```python
clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0", fit_mode="fit_with_cache")
clf.fit(X_train, y_train)     # encodes the context
clf.predict_proba(X_a)        # query rows only
clf.predict_proba(X_b)
```

Both modes give the same predictions up to floating-point rounding. On a GPU the members of an ensemble share network
passes when the table is small (see [Run time and memory](inference-recipes.md#run-time-and-memory)).

Under `amp` the network runs in bfloat16 on CUDA, the final read-out over the context rows included; its
probabilities are renormalized in float32. Against a float32 run the predictions differ in the third decimal place
(mean absolute difference of a class probability about 0.002 to 0.008 on tables of 1,000 to 50,000 rows); set
`amp=False` for float32 throughout, at a higher cost in memory and run time.

## Lower-level functions

```python
config = tabvd.load_config(path)                      # name, architecture, network sizes, tasks, precision
net = tabvd.load_network(path, "classification")      # the eval-mode torch module of one task
clf = tabvd.TabVDClassifier(net, device="cuda")       # single forward pass, no context cap
tabvd.save_network("copy.safetensors", net, name=config["name"], tasks=["classification"],
                   precision=config["precision"])     # a weights file of a network; overwrites nothing by default
```
