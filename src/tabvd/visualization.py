"""Plots of the distribution a TabVD regressor predicts, and the density they draw.

    from tabvd.visualization import plot_predicted_distribution, plot_predicted_density_map

    plot_predicted_distribution(reg, X_test[:3], y_true=y_test[:3])   # one panel per row: the density of its target
    plot_predicted_density_map(reg, X_sweep, x=values)                # many rows side by side, e.g. along a feature

A regressor predicts a whole distribution per row: predict_quantiles gives its quantiles, and predict only their
mean. predicted_density turns quantiles into a density on a grid of target values; the two plot functions call the
regressor (a fitted TabVDRegressor or FinetunedTabVDRegressor), convert its quantiles to the target's scale and
draw that density with matplotlib (pip install "tabvd[plot]"), which is imported when a plot function is called.

What is drawn. The quantiles at levels p_1 < .. < p_Q (0.001 .. 0.999 for Q = 999), joined by straight lines, are
the cumulative distribution F between the first and the last quantile; F is flat outside them, so the mass below
the first and above the last quantile (0.001 each for Q = 999) is not drawn and a density integrates to
p_Q - p_1. Equal neighbouring quantiles are a jump of F, a point mass. The network's own distribution has a bar per
bin, 100 bins cut at order statistics of the context targets (a bin of tied targets is a point mass), and a recipe
averages the quantiles of several such distributions. The bars are very uneven in width and height, so the drawn
density is F smoothed by a triangular kernel of half-width `bandwidth`:

    density(x) = (G(x + h) - 2 G(x) + G(x - h)) / h^2,   G the integral of F,   h = bandwidth

This is exact for the piecewise-linear F (no sampling, no histogram), keeps the mass, and spreads a point mass
over [value - h, value + h]. The smoothing is for display only: no prediction uses it. F itself knows the network's
distribution only at the Q levels, so a bandwidth far below the plots' defaults shows the spacing of the quantiles
rather than the network's bars. A predicted quantile never leaves the range of the context targets (the network's
read-out), so a drawn density reaches at most h beyond that range: what is drawn outside it (below 0 for a target
that is never negative) comes from the smoothing, not from the model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Colours: a blue for the density (curve, washes, the ramp of the map) and an orange for what is laid over it.
# Lines of statistics and all text take matplotlib's own text colour, so the plots follow the caller's style.
BLUE = "#257de0"
ORANGE = "#f47230"
BLUE_RAMP = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
STATISTICS = ("mean", "median")
MAX_PANELS = 12  # the most rows plot_predicted_distribution draws: one panel per row
# The smallest bandwidth predicted_density takes, as a fraction of the range of a row's quantiles. The second difference
# of G cancels: its rounding error, relative to the peak, is about 1e-16 / fraction^2, so 1e-4 here.
MIN_BANDWIDTH = 1e-6


# --- the density of a set of quantiles ---


def quantile_levels(num_quantiles: int) -> np.ndarray:
    """(Q,) float64: the levels of the Q columns of predict_quantiles, (i + 1) / (Q + 1)."""
    return np.arange(1, num_quantiles + 1, dtype=np.float64) / (num_quantiles + 1)


def _integrated_cdf(q: np.ndarray, levels: np.ndarray, x: np.ndarray) -> np.ndarray:
    """G(x), the integral from -inf to x of F - p_1, for the sorted quantiles q (Q,) at `levels`: 0 up to q_1,
    quadratic between neighbouring quantiles, linear above q_Q. F is right-continuous: at tied quantiles it has
    the level of the last of them."""
    height = levels - levels[0]  # F - p_1 at the quantiles
    step = np.diff(q)
    knots = np.concatenate([[0.0], np.cumsum(step * (height[:-1] + height[1:]) / 2)])  # G at the quantiles
    slope = np.divide(np.diff(levels), step, out=np.zeros_like(step), where=step > 0)
    slope = np.append(slope, 0.0)  # F is flat above the last quantile
    k = np.searchsorted(q, x, side="right") - 1  # the last quantile <= x; -1 below the first
    inside = k >= 0
    k = np.where(inside, k, 0)
    d = x - q[k]
    return np.where(inside, knots[k] + d * height[k] + 0.5 * d * d * slope[k], 0.0)


def predicted_density(quantiles, grid, bandwidth) -> np.ndarray:
    """The density of predicted quantiles on a grid of target values.

    quantiles  (rows, Q) or (Q,): quantiles as predict_quantiles orders them (column i at level (i + 1) / (Q + 1)),
               on any scale; they are sorted per row first, as predict does. On the target's scale they are
               reg.predict_quantiles(X) * reg.y_scale_ + reg.y_mean_.
    grid       (G,): the values to evaluate at, on the scale of `quantiles`.
    bandwidth  the half-width h > 0 of the triangular smoothing kernel, on the same scale: one number, or one per
               row. A feature of the distribution narrower than h is spread over about 2 h. A bandwidth below 1e-6
               of the range of a row's quantiles is refused: rounding would show in the density.

    Returns (rows, G) or (G,) float64, per unit of the scale of `quantiles`: the module docstring's density. Over
    a grid that covers [first quantile - h, last quantile + h] a row integrates to p_Q - p_1 (0.998 for Q = 999).
    """
    q = np.asarray(quantiles, dtype=np.float64)
    single = q.ndim == 1
    q = np.sort(np.atleast_2d(q), axis=-1)
    if q.ndim != 2 or q.shape[1] < 2:
        raise ValueError(f"quantiles must be (rows, Q) or (Q,) with Q >= 2, got shape {np.shape(quantiles)}")
    if not np.isfinite(q).all():
        bad = np.flatnonzero(~np.isfinite(q).all(axis=1)).tolist()
        raise ValueError(f"quantiles must be finite; rows {bad} are not")
    x = np.asarray(grid, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"grid must be one-dimensional, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("grid must be finite")
    h = np.asarray(bandwidth, dtype=np.float64)
    if h.ndim > 1 or (h.ndim == 1 and len(h) != len(q)) or not (np.isfinite(h).all() and (h > 0).all()):
        raise ValueError(f"bandwidth must be a positive number, or one per row ({len(q)}), got {bandwidth!r}")
    h = np.broadcast_to(h, (len(q),))
    fine = np.flatnonzero(q[:, -1] - q[:, 0] > h / MIN_BANDWIDTH).tolist()
    if fine:
        raise ValueError(f"bandwidth {bandwidth!r} is below {MIN_BANDWIDTH:g} of the range of the quantiles of rows "
                         f"{fine}, too small to compute their density")
    levels = quantile_levels(q.shape[1])
    out = np.empty((len(q), len(x)))
    for r, (row, width) in enumerate(zip(q, h, strict=True)):
        # measured from the first quantile in units of h: a large offset or a tiny scale costs no precision
        t = (x - row[0]) / width
        g = _integrated_cdf((row - row[0]) / width, levels, np.concatenate([t - 1, t, t + 1])).reshape(3, -1)
        out[r] = (g[0] - 2 * g[1] + g[2]) / width
    np.maximum(out, 0.0, out=out)  # G is convex; this removes the rounding below zero
    return out[0] if single else out


# --- what the plots share ---


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - exercised only without matplotlib
        raise ImportError('the plots of tabvd.visualization need matplotlib: pip install "tabvd[plot]"') from error
    return plt


def _target_quantiles(regressor, X) -> np.ndarray:
    """(rows, Q) float64: the regressor's predicted quantiles of X, sorted, on the target's scale. One call of
    predict_quantiles. A FinetunedTabVDRegressor holds its fitted TabVDRegressor in estimator_."""
    fitted = getattr(regressor, "estimator_", regressor)
    if not hasattr(fitted, "predict_quantiles"):
        raise TypeError(f"expected a fitted TabVDRegressor or FinetunedTabVDRegressor, got "
                        f"{type(regressor).__name__}")
    quantiles = np.sort(np.asarray(fitted.predict_quantiles(X), dtype=np.float64), axis=-1)
    if not np.isfinite(quantiles).all():
        bad = np.flatnonzero(~np.isfinite(quantiles).all(axis=1)).tolist()
        raise ValueError(f"the predicted quantiles of rows {bad} are not finite")
    return quantiles * fitted.y_scale_ + fitted.y_mean_


def _at_levels(quantiles: np.ndarray, levels) -> np.ndarray:
    """(rows, len(levels)): the quantiles at `levels`, linear between the predicted ones; a level outside
    [p_1, p_Q] gives the first or the last predicted quantile."""
    p = quantile_levels(quantiles.shape[1])
    return np.stack([np.interp(levels, p, row) for row in quantiles])


def _statistic(name: str, quantiles: np.ndarray) -> np.ndarray:
    """(rows,): "mean" (the mean of the quantiles, what predict returns) or "median" (the quantile at 0.5)."""
    return quantiles.mean(axis=1) if name == "mean" else _at_levels(quantiles, [0.5])[:, 0]


def _computable(width, quantiles: np.ndarray) -> np.ndarray:
    """(rows,): the bandwidths `width`, raised where predicted_density would refuse them (twice its limit)."""
    return np.maximum(width, 2 * MIN_BANDWIDTH * (quantiles[:, -1] - quantiles[:, 0]))


def _check_options(statistics: Sequence[str], coverage: float, smooth: float, bandwidth) -> tuple[str, ...]:
    statistics = (statistics,) if isinstance(statistics, str) else tuple(statistics)
    unknown = [name for name in statistics if name not in STATISTICS]
    if unknown:
        raise ValueError(f"unknown statistics {unknown}; choose from {list(STATISTICS)}")
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], got {coverage!r}")
    if bandwidth is None and not 0 < smooth < np.inf:
        raise ValueError(f"smooth must be positive and finite, got {smooth!r}")
    if bandwidth is not None and not (np.isscalar(bandwidth) and np.isfinite(bandwidth) and bandwidth > 0):
        raise ValueError(f"bandwidth must be None or a positive number, got {bandwidth!r}")
    return statistics


def _number(value: float, span: float) -> str:
    """The value rounded to between 1/1000 and 1/10000 of span, the width of the distribution it belongs to: a target
    near 1e6 that varies by 1 keeps its decimals, and a rounding error around 0 is written 0."""
    decimals = 3 - int(np.floor(np.log10(span)))
    value = round(float(value), decimals)
    if value == 0:
        return "0"
    return f"{value:.{max(6, int(np.floor(np.log10(abs(value)))) + 1 + decimals)}g}"


def _style(ax) -> None:
    """Open frame, a faint horizontal grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.6, alpha=0.3)
    ax.set_axisbelow(True)


# --- the plots ---


def plot_predicted_distribution(regressor, X, y_true=None, *, interval: float | None = 0.8,
                                statistics: Sequence[str] = STATISTICS, smooth: float = 0.04,
                                bandwidth: float | None = None, coverage: float = 0.99, sharex: bool = True,
                                titles: Sequence[str] | None = None, axes=None, color: str = BLUE) -> np.ndarray:
    """The predicted distribution of the target, one panel per row of X.

    Each panel: the density of the row's target (predicted_density), the central `interval` shaded (nothing to see
    where it has no width: a row predicted as one value), a vertical line per statistic, and the observed target
    when y_true is given. All rows come from one call of regressor.predict_quantiles.

    regressor   a fitted TabVDRegressor or FinetunedTabVDRegressor
    X           (rows, features) or one row (features,); at most 12 rows
    y_true      None, or the observed target of every row (rows,), on the target's scale: drawn as an orange line
    interval    the mass of the shaded central interval (0.8: between the quantiles at 0.1 and 0.9), at most the
                mass between the first and the last predicted quantile (0.998 for 999 quantiles); None: none
    statistics  any of "mean" (what predict returns) and "median"
    smooth      the half-width of the smoothing kernel as a fraction of the row's drawn range (see coverage)
    bandwidth   the half-width on the target's scale, the same for every row; overrides smooth. Never below 2e-6 of
                the range of the row's quantiles
    coverage    the horizontal range holds this central mass of every row (0.99: from the quantile at 0.005 to
                the one at 0.995), and y_true; 1: every predicted quantile
    sharex      True: the panels share one horizontal range, so rows compare by position and width. False: a range
                per row; Axes passed in `axes` must then not share theirs
    titles      one title per row (default: "Row i" when there are several rows)
    axes        the matplotlib Axes to draw on, one per row (one Axes for one row); default: a new figure, the
                panels stacked with their legends beside them
    color       the colour of the density

    Returns the Axes, a numpy array (rows,); the figure is axes[0].figure.
    """
    statistics = _check_options(statistics, coverage, smooth, bandwidth)
    if interval is not None and not 0 < interval < 1:
        raise ValueError(f"interval must be None or in (0, 1), got {interval!r}")
    if np.ndim(X) == 1:
        X = np.asarray(X)[None]
    shape = np.shape(X)  # X itself goes to the regressor, which checks its columns (a DataFrame's by name)
    rows = shape[0] if shape else 0
    if len(shape) != 2 or not 1 <= rows <= MAX_PANELS:
        raise ValueError(f"X must hold 1 to {MAX_PANELS} rows (one panel per row), got shape {shape}; for many "
                         "rows use plot_predicted_density_map")
    if y_true is not None:
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
        if len(y_true) != rows or not np.isfinite(y_true).all():
            raise ValueError(f"y_true must hold one finite target per row ({rows}), got {y_true}")
    if titles is not None and len(titles) != rows:
        raise ValueError(f"titles must hold one title per row ({rows}), got {len(titles)}")
    plt = _pyplot()

    quantiles = _target_quantiles(regressor, X)
    held = 1 - 2 / (quantiles.shape[1] + 1)  # p_Q - p_1
    if interval is not None and interval > held + 1e-9:
        raise ValueError(f"interval must be at most {held:.4g}, the mass between the first and the last of the "
                         f"{quantiles.shape[1]} predicted quantiles, got {interval!r}")
    tail = (1 - coverage) / 2
    low, high = _at_levels(quantiles, [tail, 1 - tail]).T
    scale = abs(float(getattr(regressor, "estimator_", regressor).y_scale_))
    span = np.where(high > low, high - low, scale)  # a row predicted as one value: the scale of the target
    width = _computable(float(bandwidth) if bandwidth is not None else smooth * span, quantiles)
    left, right = low - width, high + width
    if y_true is not None:
        margin = 0.04 * span
        left, right = np.minimum(left, y_true - margin), np.maximum(right, y_true + margin)
    if sharex:
        left, right = np.full(rows, left.min()), np.full(rows, right.max())

    new_figure = axes is None
    if new_figure:
        _, axes = plt.subplots(rows, 1, figsize=(9.0, 1.0 + 2.2 * rows), sharex=sharex, layout="constrained")
    axes = np.atleast_1d(np.asarray(axes, dtype=object)).reshape(-1)
    if len(axes) != rows:
        raise ValueError(f"axes must hold one Axes per row ({rows}), got {len(axes)}")

    text = plt.rcParams["text.color"]
    for r, ax in enumerate(axes):
        # an even grid, and the points where the density bends: a density far narrower than the horizontal range (a
        # wide row beside it, a distant y_true) would fall between the points of the even grid alone
        bends = np.concatenate([quantiles[r] - width[r], quantiles[r], quantiles[r] + width[r]])
        grid = np.union1d(np.linspace(left[r], right[r], 600), bends[(bends >= left[r]) & (bends <= right[r])])
        density = predicted_density(quantiles[r], grid, width[r])
        ax.fill_between(grid, density, color=color, alpha=0.12, linewidth=0)
        handles = [ax.plot(grid, density, color=color, linewidth=2, label="predicted density")[0]]
        if interval is not None:
            lo, hi = _at_levels(quantiles[r : r + 1], [(1 - interval) / 2, (1 + interval) / 2])[0]
            inside = (grid >= lo) & (grid <= hi)
            handles.append(ax.fill_between(grid, density, where=inside, color=color, alpha=0.3, linewidth=0,
                                           label=f"{100 * interval:.4g}% interval: {_number(lo, span[r])} to "
                                                 f"{_number(hi, span[r])}"))
        for name in statistics:
            value = float(_statistic(name, quantiles[r : r + 1])[0])
            handles.append(ax.axvline(value, color=text, linewidth=1.5, linestyle="-" if name == "mean" else "--",
                                      label=f"{name}: {_number(value, span[r])}"))
        if y_true is not None:
            handles.append(ax.axvline(y_true[r], color=ORANGE, linewidth=2,
                                      label=f"observed: {_number(y_true[r], span[r])}"))
        ax.set_xlim(left[r], right[r])
        ax.set_ylim(0, float(density.max()) * 1.12 or 1.0)
        ax.set_ylabel("Probability density")
        if titles is not None or rows > 1:
            ax.set_title(titles[r] if titles is not None else f"Row {r}", loc="left", fontsize="medium")
        _style(ax)
        if new_figure:  # beside the panel, where it covers no part of a density
            ax.legend(handles=handles, frameon=False, fontsize="small", loc="upper left", bbox_to_anchor=(1.0, 1.0))
        else:
            ax.legend(handles=handles, frameon=False, fontsize="small", loc="best")
    for ax in axes[-1:] if new_figure and sharex else axes:
        ax.set_xlabel("Target")
    return axes


def plot_predicted_density_map(regressor, X, x=None, *, statistics: Sequence[str] = ("mean",),
                               smooth: float = 0.015, bandwidth: float | None = None, coverage: float = 0.99,
                               resolution: int = 240, vmax: float | None = None, cmap=None, colorbar: bool = True,
                               ax=None):
    """The predicted distributions of many rows side by side: a map whose columns are the rows of X and whose
    colour is the density of the target (predicted_density), with a line per statistic over it.

    Made for rows in a meaningful order: one feature swept over a range with the others held fixed, a table with
    one feature, or rows sorted by time. All rows come from one call of regressor.predict_quantiles.

    regressor   a fitted TabVDRegressor or FinetunedTabVDRegressor
    X           (rows, features), at least 2 rows
    x           the horizontal position of every row (rows,), distinct values (e.g. the swept feature); the rows
                are drawn in increasing order of x. None: the row index
    statistics  any of "mean" (what predict returns) and "median", drawn as lines along the rows
    smooth      the half-width of the smoothing kernel as a fraction of the vertical range
    bandwidth   the half-width on the target's scale; overrides smooth. Never below one cell of the map
    coverage    the vertical range holds this central mass of every row (0.99: every row's quantiles at 0.005 and
                0.995); 1: every predicted quantile
    resolution  the number of cells along the target's axis
    vmax        the density at which the colour scale ends (denser cells take the darkest colour). None: the
                99.5th percentile of the cells that hold density, so that a few very sharp rows do not wash out
                the others
    cmap        a matplotlib colormap; default: white to dark blue
    colorbar    draw the scale of the colours
    ax          the matplotlib Axes to draw on; default: a new figure

    Returns the Axes. Draw observations over it with ax.scatter(...).
    """
    statistics = _check_options(statistics, coverage, smooth, bandwidth)
    shape = np.shape(X)  # X itself goes to the regressor, which checks its columns (a DataFrame's by name)
    if len(shape) != 2 or shape[0] < 2:
        raise ValueError(f"X must be (rows, features) with at least 2 rows, got shape {shape}; for one row use "
                         "plot_predicted_distribution")
    rows = shape[0]
    position = np.arange(rows, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64).reshape(-1)
    if len(position) != rows or not np.isfinite(position).all() or len(np.unique(position)) != rows:
        raise ValueError(f"x must hold one finite, distinct position per row ({rows})")
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)) or resolution < 2:
        raise ValueError(f"resolution must be an integer >= 2, got {resolution!r}")
    if vmax is not None and not vmax > 0:
        raise ValueError(f"vmax must be None or positive, got {vmax!r}")
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    order = np.argsort(position, kind="stable")
    position = position[order]
    quantiles = _target_quantiles(regressor, X)[order]
    tail = (1 - coverage) / 2
    low, high = _at_levels(quantiles, [tail, 1 - tail]).T
    bottom, top = float(low.min()), float(high.max())
    if top <= bottom:  # every row predicted as one and the same value
        scale = abs(float(getattr(regressor, "estimator_", regressor).y_scale_))
        bottom, top = bottom - scale / 2, top + scale / 2
    pad = 0.03 * (top - bottom)
    bottom, top = bottom - pad, top + pad
    edges = np.linspace(bottom, top, resolution + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    cell = edges[1] - edges[0]
    width = _computable(max(float(bandwidth) if bandwidth is not None else smooth * (top - bottom), cell), quantiles)
    density = predicted_density(quantiles, centres, width)  # (rows, resolution)

    # the columns: each row's cell reaches half way to its neighbours
    middle = (position[:-1] + position[1:]) / 2
    columns = np.concatenate([[position[0] - (middle[0] - position[0])], middle,
                              [position[-1] + (position[-1] - middle[-1])]])
    if vmax is None:
        filled = density[density > 0]
        vmax = float(np.percentile(filled, 99.5)) if filled.size else 1.0
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list("tabvd_blue", BLUE_RAMP)
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
    mesh = ax.pcolormesh(columns, edges, density.T, cmap=cmap, vmin=0.0, vmax=vmax, shading="flat", rasterized=True)
    handles = []
    for name in statistics:
        handles.append(ax.plot(position, _statistic(name, quantiles), color=ORANGE, linewidth=2,
                               linestyle="-" if name == "mean" else "--", label=name)[0])
    ax.set_xlim(columns[0], columns[-1])
    ax.set_ylim(bottom, top)
    ax.set_xlabel("Row" if x is None else "x")
    if x is None:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Target")
    ax.spines[["top", "right"]].set_visible(False)
    if handles:  # on the style's own background, where its text colour is readable whatever the map's colours are
        ax.legend(handles=handles, frameon=True, facecolor=plt.rcParams["axes.facecolor"], edgecolor="none",
                  framealpha=0.85, fontsize="small", loc="best")
    if colorbar:
        bar = ax.figure.colorbar(mesh, ax=ax, pad=0.02, extend="max" if density.max() > vmax else "neither")
        bar.set_label("Probability density")
        bar.outline.set_visible(False)
    return ax
