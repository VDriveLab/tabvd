# Inference recipes

A recipe says how often the network sees a table, in which views, and how the outputs are combined. This document
describes the recipes of the TabVD estimators in detail; [usage.md](usage.md) covers the inputs and the settings, and
[limits.md](limits.md) the limits. The same description at the level of the code is in the docstrings of `src/tabvd/recipe.py` and
`src/tabvd/preprocessing.py`.

- [The three recipes](#the-three-recipes)
- [Recipe "tabvd"](#recipe-tabvd)
- [Recipe "sdm"](#recipe-sdm)
- [Processed members](#processed-members)
- [Combining the members](#combining-the-members)
- [Options of recipe "tabvd"](#options-of-recipe-tabvd)
- [Context cap](#context-cap)
- [Run time and memory](#run-time-and-memory)
- [Reproducibility](#reproducibility)

## The three recipes

| `recipe` | What a prediction is | Members |
|---|---|---|
| `"tabvd"` | an ensemble: one member sees the table as it is, the others see processed views of it | 8 by default |
| `"sdm"` | an ensemble in which every member sees a processed view of the table | 8 by default |
| `None` | a single forward pass on the raw features | 1 |

The recipe of `from_pretrained` and of the fine-tuning wrappers is `tabvd.recipe.DEFAULT_RECIPE`, today `"tabvd"`. The
constructors `TabVDClassifier(net)` and `TabVDRegressor(net)` default to `None`.

```python
clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0")                            # recipe "tabvd", 8 members
clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0", num_estimators=4)          # recipe "tabvd", 4 members
clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0", recipe="sdm")
clf = tabvd.TabVDClassifier.from_pretrained("tabvd-small-v1.0", recipe=None)               # one forward pass
```

`num_estimators` sets the number of members of both ensembles; without a recipe, a value other than 1 raises a
`ValueError`.

## Recipe "tabvd"

The default. Member 0 sees the table as it is, with far outliers clipped. The other members are views processed as the
members of `"sdm"` are (see [Processed members](#processed-members)), with random draws of their own. In regression
every other member sees the negated targets, and above a context cap each member's rows are drawn with the small
classes over-represented (`target_flip` and `context_rows` under [Options](#options-of-recipe-tabvd)).

With 8 members:

| Member | View of the features | Regression targets |
|---|---|---|
| 0 | raw, far outliers clipped | as they are |
| 1 | processed, power transform | negated |
| 2 | processed, robust scaling | as they are |
| 3 | processed, rank to normal | negated |
| 4 | processed, no transform | as they are |
| 5 | processed, power transform | negated |
| 6 | processed, robust scaling | as they are |
| 7 | processed, rank to normal | negated |

Why member 0 clips: the network standardizes a raw column by its mean and standard deviation. A few extreme cells
(a ratio with a denominator near zero, say) inflate the standard deviation, and all other rows of the column are
squeezed into a range too narrow to tell apart; on such tables an unprocessed pass was up to twice as far off as a
processed member. So member 0 clips the finite cells of every numerical column to its median plus and minus 20
robust standard deviations (the interquartile range divided by 1.349), computed on member 0's context rows.
Columns without spread in their middle half, categorical columns and missing cells are left alone, and a table
without such cells is not changed at all.

## Recipe "sdm"

TabVD's own implementation of the default inference recipe of
[structured-data-models](https://github.com/NVIDIA/structured-data-models) v0.4.0 (sdm; the recipe of its Kumo
Tabular model). Every member sees the table after its own preprocessing; member k takes the transform k modulo 4 of
none, power, robust scaling and rank to normal.

The preprocessing agrees with structured-data-models (0.4.0 and a 0.3.1 development build) bit for bit on the CPU, on
every table tried that structured-data-models itself can process (with PyTorch's default dtype, float32). The
agreement was not checked on a GPU.

The target step of structured-data-models' recipe is not used: in both ensembles every member's regression targets are
the ones the estimator standardized (negated for the flipped members of `"tabvd"`).

## Processed members

A processed member applies these steps to the features. The statistics come from the member's context rows and are
applied to context and query rows alike.

1. Categorical columns become codes. A categorical column with more than 50 categories adds a column of category counts
   (on a log scale).
2. Constant columns are dropped.
3. Every column is standardized: its mean is subtracted and it is divided by its standard deviation.
4. One of four per-column transforms, the same one for the whole member: none, power (Yeo-Johnson), robust scaling
   (median and interquartile range), or rank to normal.
5. Outliers are clipped.
6. Numerical columns get random sign flips, each with probability 1/2.
7. The columns are shuffled, and the first 500 are kept.

For classification the class codes are also shifted cyclically, by an offset drawn for each member.

Because of step 7 a processed member keeps at most 500 columns. This applies to every member of recipe `"sdm"` and to
every member of recipe `"tabvd"` but member 0. Member 0 of `"tabvd"` and a single pass take every column. With recipe
`"sdm"`, `fit` gives a `RuntimeWarning` when the members together cannot hold every column.

## Combining the members

- Classification: the members' class logits are put in one class order and averaged, and a softmax gives the
  probabilities.
- Regression: each member's quantiles are sorted, and a trimmed mean over the members is taken per quantile. It leaves
  out the lowest and the highest fifth of the members, rounded down: of 8 members the lowest and the highest, of fewer
  than 5 members none.

Both recipes combine in this way by default; recipe `"tabvd"` has an alternative for each task (`class_combine` and
`quantile_combine` below).

## Options of recipe "tabvd"

`recipe_options` changes recipe `"tabvd"`, for example `recipe_options={"quantile_combine": "pool"}`:

| Option | Task | Default | Values |
|---|---|---|---|
| `outliers` | both | `"clip"` | `"clip"`: member 0 clips far outliers as described above; `"keep"`: member 0 is the single pass on the raw features |
| `context_rows` | classification, above `max_context` | `"sqrt"` | how each member's context rows are drawn, see [Context cap](#context-cap): `"sqrt"`, `"balanced"` or `"proportional"` |
| `target_flip` | regression | `"alternate"` | `"alternate"`: members 1, 3, 5, ... see the negated targets, and their quantiles are mapped back before they are combined; `"none"`: every member sees the targets as they are, as in `"sdm"` |
| `class_combine` | classification | `"logits"` | `"logits"`: the mean of the members' logits, then a softmax, as in `"sdm"`; `"probabilities"`: a softmax per member, then the mean |
| `quantile_combine` | regression | `"trimmed_mean"` | `"trimmed_mean"`: per quantile the trimmed mean over the members, as in `"sdm"`; `"pool"`: the quantiles of the equal-weight mixture of the members' distributions |

An option of the other task has no effect. Options given with any other recipe raise a `ValueError`.

## Context cap

`max_context=n` caps the context at n rows. Without a recipe the context is one random subsample, stratified for
classification. With a recipe each member draws its own, so the ensemble as a whole can use more than n rows of the
table.

Recipe `"sdm"` stratifies every member's rows for classification. Recipe `"tabvd"` draws them by its `context_rows`
option:

- `"sqrt"` (default): the classes in proportion to the square roots of their sizes.
- `"balanced"`: the same number of rows per class.
- `"proportional"`: the class shares of the table, as in `"sdm"` and a single pass.

With `"sqrt"` and `"balanced"` a class with fewer rows than its share is taken whole, so a rare class keeps far more of
its rows than its share of the table. Each member's logits are then corrected for the class shares of its rows before
the members are combined. This applies to member 0 as well, so above the cap member 0 is not the single pass of
`recipe=None`. The option has no effect when every row is in the context, or in regression.

## Run time and memory

On all but small tables the members run one after the other, so the peak memory of a pass is that of a single pass,
and with 8 members the run time is about 8 times as long.

On a GPU the members of an ensemble whose processed tables have one shape share a network pass, as many as fit in
about a quarter of a million table cells (context plus query rows, times columns) per pass: small tables, where a
pass costs its fixed overhead and not its arithmetic. Larger tables run member by member. A shared pass gives the
predictions of separate passes up to floating-point rounding and costs memory in proportion to the members in it.
On the CPU every member has its own pass.

With the caches of [`fit_mode="fit_with_cache"`](usage.md#speed-and-the-context-cache) the members are grouped by
the cells of their contexts alone, and a group takes the query rows a part at a time when together they would hold more
than about a million cells and more than one member's pass. The cache is kept per member, so its memory grows with
`num_estimators`.

## Reproducibility

The ensemble's random choices are drawn in `fit` with a generator on the estimator's device, seeded with `seed`. The
same seed therefore gives other processed members, and slightly different predictions, on a GPU than on the CPU. To
keep the members, fit on one device and move the fitted estimator with `to()`.
