"""The density of predicted quantiles against closed forms and a brute-force reference, and the two plots on tiny
networks and on stand-in regressors with known quantiles."""

from __future__ import annotations

from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pytest
from tiny import table

import tabvd
from tabvd import visualization as viz
from tabvd.visualization import plot_predicted_density_map, plot_predicted_distribution, predicted_density

# --- predicted_density ---


def brute_force_density(quantiles, grid, h, points=4000):
    """The smoothed density by its definition, sum over the mass of the quantiles of mass * kernel(x - position):
    each pair of neighbouring quantiles holds 1 / (Q + 1), here spread over `points` equal midpoints between the two
    (all at one place for a tie). It uses neither the CDF nor its integral."""
    q = np.sort(np.asarray(quantiles, dtype=np.float64))
    fraction = (np.arange(points) + 0.5) / points
    out = np.zeros(len(grid))
    for a, b in zip(q[:-1], q[1:]):
        distance = np.abs(np.asarray(grid)[:, None] - (a + (b - a) * fraction))
        out += np.maximum(1 - distance / h, 0).mean(axis=1) / h / (len(q) + 1)
    return out


def integral(y, x):
    """The trapezoid rule along the last axis (numpy names it trapz before 2.0 and trapezoid after)."""
    return ((y[..., 1:] + y[..., :-1]) / 2 * np.diff(x)).sum(axis=-1)


def triangle(x, centre, h):
    return np.maximum(1 - np.abs(x - centre) / h, 0) / h


def test_density_of_uniform_quantiles():
    # The quantile at level p of U(2, 6) is 2 + 4 p, so F has slope 1/4 from q_1 to q_Q, and a kernel that lies
    # inside [q_1, q_Q] averages a constant. At q_1 half of the kernel lies inside: 1/8. Beyond q_1 - h: 0.
    q = 2 + 4 * viz.quantile_levels(99)
    h = 0.3
    inside = np.linspace(q[0] + h, q[-1] - h, 101)
    np.testing.assert_allclose(predicted_density(q, inside, h), 0.25, rtol=1e-10)
    np.testing.assert_allclose(predicted_density(q, [q[0], q[-1]], h), 0.125, rtol=1e-10)
    np.testing.assert_allclose(predicted_density(q, [q[0] - h, q[-1] + h, -9.0, 99.0], h), 0.0, atol=1e-12)


def test_density_of_normal_quantiles():
    # The triangular kernel has variance h^2 / 6, so smoothing moves the pdf by about h^2 / 12 * |pdf''|, at most
    # 0.05^2 / 12 * 0.4 = 8e-5; the rest of the tolerance is for the straight lines between 999 quantiles.
    normal = NormalDist()
    q = [normal.inv_cdf(p) for p in viz.quantile_levels(999)]
    grid = np.linspace(-2.5, 2.5, 201)
    np.testing.assert_allclose(predicted_density(q, grid, 0.05), [normal.pdf(x) for x in grid], atol=5e-4)


@pytest.mark.parametrize("num_quantiles", [2, 9, 999])
def test_density_integrates_to_the_mass_between_the_outer_quantiles(num_quantiles):
    q = np.random.default_rng(0).normal(size=(3, num_quantiles))
    grid = np.linspace(q.min() - 0.2, q.max() + 0.2, 20001)
    mass = integral(predicted_density(q, grid, 0.2), grid)
    np.testing.assert_allclose(mass, (num_quantiles - 1) / (num_quantiles + 1), rtol=1e-4)  # p_Q - p_1


def test_density_of_equal_quantiles_is_the_kernel():
    # F jumps from p_1 to p_Q at 3: a point mass of p_Q - p_1 = 8/10 there.
    grid = np.linspace(2, 4, 81)
    np.testing.assert_allclose(predicted_density(np.full(9, 3.0), grid, 0.5), 0.8 * triangle(grid, 3.0, 0.5),
                               atol=1e-12)


def test_density_of_ties_and_distinct_quantiles():
    # Q = 4, neighbours hold 1/5 each: [0, 1] uniform, a point mass at 1, [1, 3] uniform. With h = 0.5: at 0.5 the
    # kernel lies in [0, 1] (0.2); at 1 half of it on each side plus the atom's peak 0.2 / h (0.1 + 0.05 + 0.4);
    # at 2 it lies in [1, 3] (0.1).
    np.testing.assert_allclose(predicted_density([0.0, 1.0, 1.0, 3.0], [0.5, 1.0, 2.0], 0.5), [0.2, 0.55, 0.1],
                               rtol=1e-12)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("h", [0.07, 0.6])
def test_density_equals_brute_force(seed, h):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=12)
    if seed % 2:  # ties: about four distinct values
        q = np.round(q)
    grid = np.linspace(q.min() - 1, q.max() + 1, 151)
    np.testing.assert_allclose(predicted_density(q, grid, h), brute_force_density(q, grid, h), atol=1e-5)


def test_density_shapes_order_and_precision():
    rng = np.random.default_rng(1)
    q, grid = rng.normal(size=(4, 9)), np.linspace(-3, 3, 50)
    rows = predicted_density(q, grid, 0.2)
    assert rows.shape == (4, 50) and rows.dtype == np.float64
    one = predicted_density(q[2], grid, 0.2)
    assert one.shape == (50,)
    np.testing.assert_array_equal(one, rows[2])
    given = q.copy()
    np.testing.assert_array_equal(predicted_density(given, grid, 0.2), predicted_density(np.sort(q), grid, 0.2))
    np.testing.assert_array_equal(given, q)  # the caller's array is not sorted in place
    single = q.astype(np.float32)
    assert predicted_density(single, grid.astype(np.float32), np.float32(0.2)).dtype == np.float64
    np.testing.assert_allclose(predicted_density(single, grid, 0.2), rows, atol=1e-5)


def test_density_is_affine_equivariant():
    q, grid = np.random.default_rng(2).normal(size=(3, 19)), np.linspace(-3, 3, 70)
    a, b, h = 40.0, -7.0, 0.3
    np.testing.assert_allclose(predicted_density(a * q + b, a * grid + b, a * h), predicted_density(q, grid, h) / a,
                               atol=1e-12)


def test_density_takes_a_bandwidth_per_row():
    q, grid, h = np.random.default_rng(3).normal(size=(3, 9)), np.linspace(-3, 3, 40), [0.1, 0.5, 2.0]
    rows = predicted_density(q, grid, h)
    for r in range(3):
        np.testing.assert_array_equal(rows[r], predicted_density(q[r], grid, h[r]))


def test_density_of_large_targets():
    # An offset costs only what adding it to the quantiles and the grid rounds away: subtracting it again is exact, so
    # `near` holds the same rounded numbers.
    q = np.random.default_rng(4).normal(size=99)
    grid = np.linspace(-4, 4, 8001)
    for offset, scale in ((1e8, 1.0), (1e8, 1e-3), (1e12, 1.0), (1.7e9, 1e-6)):
        far_q, far_grid, h = offset + scale * q, offset + scale * grid, 0.05 * scale
        far = predicted_density(far_q, far_grid, h)
        near = predicted_density(far_q - offset, far_grid - offset, h)
        assert (far >= 0).all()
        np.testing.assert_allclose(far * scale, near * scale, atol=1e-9)
    np.testing.assert_allclose(integral(predicted_density(q + 1e8, grid + 1e8, 0.05), grid), 0.98, atol=1e-4)


def test_density_at_small_bandwidths():
    # Q = 3 at the levels 1/4, 1/2, 3/4: 1/4 over [0, 0.25] is the density 1, 1/4 over [0.25, 1] is 1/3.
    for h in (1e-3, 1e-5, 1e-6):
        density = predicted_density([0.0, 0.25, 1.0], [0.1, 0.5, 0.9], h)
        np.testing.assert_allclose(density, [1, 1 / 3, 1 / 3], atol=1e-3)
    for h in (9e-7, 1e-9):  # rounding would show: refused, for the rows it concerns
        with pytest.raises(ValueError, match=r"below 1e-06 of the range of the quantiles of rows \[1\]"):
            predicted_density([[0.0, 0.0, 0.0], [0.0, 0.25, 1.0]], [0.1], h)
    # the limit is relative: a tiny scale with a bandwidth to match is computed
    np.testing.assert_allclose(predicted_density([0.0, 1e-170], [0.5e-170], 1e-171), 1e170 / 3)


@pytest.mark.parametrize("quantiles, grid, bandwidth, match", [
    ([0.0, np.nan, 1.0], [0.0], 0.1, "quantiles must be finite"),
    ([[0.0, 1.0], [0.0, np.inf]], [0.0], 0.1, r"rows \[1\] are not"),
    ([0.0], [0.0], 0.1, "Q >= 2"),
    (0.0, [0.0], 0.1, "Q >= 2"),
    (np.zeros((2, 3, 4)), [0.0], 0.1, "quantiles must be"),
    ([0.0, 1.0], [[0.0]], 0.1, "grid must be one-dimensional"),
    ([0.0, 1.0], 0.0, 0.1, "grid must be one-dimensional"),
    ([0.0, 1.0], [0.0, np.nan], 0.1, "grid must be finite"),
    ([0.0, 1.0], [np.inf], 0.1, "grid must be finite"),
    *[([0.0, 1.0], [0.0], h, "bandwidth must be") for h in (0.0, -1.0, np.nan, np.inf, [0.1, 0.1], [[0.1]])],
    ([[0.0, 1.0]] * 2, [0.0], [0.1, 0.0], "bandwidth must be"),
])
def test_density_input_checks(quantiles, grid, bandwidth, match):
    with pytest.raises(ValueError, match=match):
        predicted_density(quantiles, grid, bandwidth)


# --- the plots ---

Z = np.linspace(-1, 1, 9)  # the quantiles of a stand-in row at the levels 0.1 .. 0.9


@pytest.fixture
def plt():
    """pyplot on the Agg backend; the test must leave matplotlib's settings as they are."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    before = dict(matplotlib.rcParams)
    yield pyplot
    pyplot.close("all")
    assert dict(matplotlib.rcParams) == before


@pytest.fixture(scope="module")
def fitted(arch_file):
    """(a fitted single-pass regressor of a tiny network, query rows)."""
    X, y, Xq, cat_idx = table("regression")
    reg = tabvd.TabVDRegressor(tabvd.load_network(arch_file, "regression"), device="cpu", recipe=None)
    return reg.fit(X, y, cat_idx), Xq


def stand_in(quantiles, scale=1.0, mean=0.0):
    """A regressor that predicts row i of `quantiles` for a query row whose first feature is i."""
    q = np.asarray(quantiles, dtype=np.float32)
    return SimpleNamespace(predict_quantiles=lambda X: q[X[:, 0].astype(int)], y_scale_=scale, y_mean_=mean)


def index_rows(n):
    return np.arange(n, dtype=np.float32)[:, None]


def labels(ax):
    legend = ax.get_legend()
    return [] if legend is None else [t.get_text() for t in legend.get_texts()]


def names(ax):
    return [label.split(":")[0] for label in labels(ax)]


def line(ax, name):
    """The (x, y) data of the line whose label starts with name."""
    found = [li for li in ax.lines if li.get_label().split(":")[0] == name]
    assert len(found) == 1
    return tuple(np.asarray(v, dtype=np.float64) for v in found[0].get_data())


def drawn_mass(ax):
    x, y = line(ax, "predicted density")
    return integral(y, x)


def test_distribution_of_a_fitted_regressor(plt, fitted):
    reg, Xq = fitted
    X, y_true = Xq[:3], np.array([-50.0, 10.0, 90.0])  # two of them far outside the prediction
    axes = plot_predicted_distribution(reg, X, y_true)
    assert isinstance(axes, np.ndarray) and axes.shape == (3,)
    assert all(isinstance(ax, plt.Axes) for ax in axes) and len(axes[0].figure.axes) == 3
    quantiles = np.sort(reg.predict_quantiles(X).astype(np.float64)) * reg.y_scale_ + reg.y_mean_
    for r, ax in enumerate(axes):
        assert names(ax) == ["predicted density", "80% interval", "mean", "median", "observed"]
        # the network has 9 quantiles: the 80% interval lies between the first and the last, the median is the fifth
        lo, hi = quantiles[r, [0, -1]]
        ends = [float(v) for v in labels(ax)[1].removeprefix("80% interval: ").split(" to ")]
        np.testing.assert_allclose(ends, [lo, hi], atol=(hi - lo) / 1000)
        np.testing.assert_allclose(line(ax, "mean")[0], reg.predict(X)[r], rtol=1e-6)
        np.testing.assert_allclose(line(ax, "median")[0], quantiles[r, 4], rtol=1e-12)
        np.testing.assert_array_equal(line(ax, "observed")[0], y_true[r])
        left, right = ax.get_xlim()
        assert left < y_true[r] < right and left < lo <= hi < right
        assert ax.get_title(loc="left") == f"Row {r}" and ax.get_ylabel() == "Probability density"
        np.testing.assert_allclose(drawn_mass(ax), 0.8, rtol=0.02)  # p_Q - p_1 of 9 quantiles
    assert len({ax.get_xlim() for ax in axes}) == 1
    assert [ax.get_xlabel() for ax in axes] == ["", "", "Target"]


def test_distribution_of_one_row(plt, fitted):
    reg, Xq = fitted
    flat = plot_predicted_distribution(reg, Xq[0], y_true=11.0)
    table_row = plot_predicted_distribution(reg, Xq[:1], y_true=[11.0])
    assert flat.shape == table_row.shape == (1,)
    assert flat[0].get_title(loc="left") == "" and labels(flat[0]) == labels(table_row[0])
    np.testing.assert_array_equal(line(flat[0], "predicted density"), line(table_row[0], "predicted density"))


def test_plots_of_a_finetuned_regressor(plt, tiny_file):
    from tabvd.finetuning import FinetunedTabVDRegressor

    X, y, Xq, cat_idx = table("regression")
    ft = FinetunedTabVDRegressor(tiny_file, device="cpu", recipe=None, epochs=1, validation_fraction=None)
    ft.fit(X, y, cat_idx)
    ax = plot_predicted_distribution(ft, Xq[:2])[1]
    np.testing.assert_allclose(line(ax, "mean")[0], ft.predict(Xq[:2])[1], rtol=1e-6)
    ax = plot_predicted_density_map(ft, Xq[:4])
    np.testing.assert_allclose(line(ax, "mean")[1], ft.predict(Xq[:4]), rtol=1e-6)


@pytest.mark.parametrize("options, expected", [
    (dict(interval=None), ["mean", "median"]),
    (dict(interval=0.5, statistics=("median",)), ["50% interval", "median"]),
    (dict(statistics="mean"), ["80% interval", "mean"]),
    (dict(interval=None, statistics=()), []),
    (dict(interval=None, statistics=(), y_true=[0.5]), ["observed"]),
])
def test_distribution_legend(plt, options, expected):
    ax = plot_predicted_distribution(stand_in([Z]), index_rows(1), **options)[0]
    assert names(ax) == ["predicted density", *expected]


def test_distribution_interval_is_shaded_between_its_quantiles(plt):
    # quantiles 10 + 2 z: the levels 0.25 and 0.75 lie half way between two of them, at 10 -+ 2 * 0.625
    ax = plot_predicted_distribution(stand_in([Z], scale=2.0, mean=10.0), index_rows(1), interval=0.5)[0]
    assert labels(ax)[1] == "50% interval: 8.75 to 11.25"
    shaded = [c for c in ax.collections if c.get_label().startswith("50%")]
    assert len(shaded) == 1
    x = np.concatenate([p.vertices[:, 0] for p in shaded[0].get_paths()])
    step = np.diff(ax.get_xlim())[0] / 599
    assert 8.75 <= x.min() <= 8.75 + step and 11.25 - step <= x.max() <= 11.25


def test_distribution_horizontal_range(plt):
    reg, X = stand_in([Z, 5 + 3 * Z]), index_rows(2)
    # coverage 1 draws every quantile and the kernel's width on both sides: 0.04 of the span, 2 and 6
    shared = plot_predicted_distribution(reg, X, coverage=1)
    for ax in shared:
        np.testing.assert_allclose(ax.get_xlim(), [-1.08, 8.24], rtol=1e-6)
    own = plot_predicted_distribution(reg, X, coverage=1, sharex=False)
    np.testing.assert_allclose([ax.get_xlim() for ax in own], [[-1.08, 1.08], [1.76, 8.24]], rtol=1e-6)
    assert [ax.get_xlabel() for ax in own] == ["Target", "Target"]
    # the default coverage 0.99, 999 quantiles i / 1000: from 0.005 to 0.995 and 0.04 of that span on both sides
    uniform = plot_predicted_distribution(stand_in([viz.quantile_levels(999)]), X[:1])
    np.testing.assert_allclose(uniform[0].get_xlim(), [0.005 - 0.0396, 0.995 + 0.0396], rtol=1e-5)
    # coverage 0.5: the quantiles at 0.25 and 0.75 (-+0.625), a fixed bandwidth of 0.1
    half = plot_predicted_distribution(reg, X[:1], coverage=0.5, bandwidth=0.1)
    np.testing.assert_allclose(half[0].get_xlim(), [-0.725, 0.725], rtol=1e-6)


def test_distribution_draws_sharp_rows_on_a_wide_range(plt):
    """The drawn curve keeps the mass and the peak of a density far narrower than the horizontal range: next to a
    wide row, beside a distant observation, and under a small bandwidth."""
    for width in (0.1, 0.01, 1e-4):
        axes = plot_predicted_distribution(stand_in([10 * Z, 3.3 + width * Z]), index_rows(2), coverage=1)
        np.testing.assert_allclose([drawn_mass(ax) for ax in axes], 0.8, rtol=0.02)
        # the density of 0.8 spread over 2 * width
        np.testing.assert_allclose(line(axes[1], "predicted density")[1].max(), 0.4 / width, rtol=0.01)
    far = plot_predicted_distribution(stand_in([Z]), index_rows(1), y_true=[1e4])
    np.testing.assert_allclose(drawn_mass(far[0]), 0.8, rtol=0.02)
    atoms = plot_predicted_distribution(stand_in([np.repeat([0.0, 1.0, 2.0], 3)]), index_rows(1), bandwidth=1e-5)
    np.testing.assert_allclose(drawn_mass(atoms[0]), 0.8, rtol=0.02)


@pytest.mark.parametrize("sharex", [True, False])
@pytest.mark.parametrize("rows", [1, 2, 3, 12])
@pytest.mark.filterwarnings("error")  # matplotlib warns when the panels do not fit
def test_distribution_layout_keeps_the_text_apart(plt, rows, sharex):
    """In a new figure no legend and no axis label reaches into any panel, and no two of them overlap."""
    axes = plot_predicted_distribution(stand_in([i + Z for i in range(rows)]), index_rows(rows), sharex=sharex)
    figure = axes[0].figure
    figure.canvas.draw()
    panels = [ax.get_window_extent() for ax in axes]
    texts = [ax.get_legend().get_window_extent() for ax in axes]
    texts += [t.get_window_extent() for ax in axes for t in (ax.xaxis.label, ax.yaxis.label) if t.get_text()]
    for i, text in enumerate(texts):
        assert figure.bbox.x0 <= text.x0 and text.x1 <= figure.bbox.x1
        assert not any(text.overlaps(other) for other in panels + texts[:i])
    assert min(panel.width for panel in panels) > 0.5 * figure.bbox.width


def test_distribution_marks(plt):
    """What tells the lines apart: solid mean, dashed median, orange observation; the text colour follows the style.
    The peak stays below the upper end of the axis."""
    for style in ("default", "dark_background"):
        with plt.style.context(style):
            ax = plot_predicted_distribution(stand_in([Z]), index_rows(1), y_true=[0.5])[0]
            text = plt.rcParams["text.color"]
        mean, median, observed = ax.lines[1:]
        assert (mean.get_linestyle(), median.get_linestyle()) == ("-", "--")
        assert (mean.get_color(), median.get_color(), observed.get_color()) == (text, text, viz.ORANGE)
        assert line(ax, "predicted density")[1].max() < ax.get_ylim()[1]


def test_plots_sort_the_quantiles(plt):
    """predict_quantiles may return a row out of order: the median and the interval are those of the sorted row."""
    shuffled = np.random.default_rng(5).permutation(Z)
    assert abs(shuffled[4]) > 0.1
    ax = plot_predicted_distribution(stand_in([shuffled]), index_rows(1), interval=0.5)[0]
    assert labels(ax) == ["predicted density", "50% interval: -0.625 to 0.625", "mean: 0", "median: 0"]
    ax = plot_predicted_density_map(stand_in([shuffled, 1 + shuffled]), index_rows(2), statistics="median")
    np.testing.assert_allclose(line(ax, "median")[1], [0, 1], atol=1e-7)


def test_distribution_numbers_follow_the_spread(plt):
    # Z / 2 at 1e6: the 80% interval is 1e6 -+ 0.5
    ax = plot_predicted_distribution(stand_in([Z], 0.5, 1e6), index_rows(1), y_true=[1e6 + 0.25])[0]
    assert labels(ax)[1:] == ["80% interval: 999999.5 to 1000000.5", "mean: 1000000", "median: 1000000",
                              "observed: 1000000.25"]
    for value, span, text in ((7.42e-9, 1.0, "0"), (-1.9e-9, 1.0, "0"), (123.456, 200.0, "123.5"),
                              (-0.12345, 2.0, "-0.123"), (120000.0, 1e5, "120000"),
                              (1.23456e12, 1e11, "1.2346e+12"), (1.23456e-5, 1e-5, "1.235e-05")):
        assert viz._number(value, span) == text


def test_distribution_interval_labels(plt):
    reg, X = stand_in([viz.quantile_levels(999)]), index_rows(1)
    for interval, text in ((0.8, "80%"), (0.975, "97.5%"), (0.995, "99.5%"), (0.998, "99.8%")):
        assert labels(plot_predicted_distribution(reg, X, interval=interval)[0])[1].startswith(f"{text} interval: ")
    plt.close("all")
    for model, interval in ((reg, 0.999), (stand_in([Z]), 0.95)):  # more than the predicted quantiles hold
        with pytest.raises(ValueError, match="interval must be at most 0"):
            plot_predicted_distribution(model, X, interval=interval)
    assert plt.get_fignums() == []


def test_plots_raise_a_bandwidth_too_small_to_compute(plt):
    # nearly all of the mass within 1e-12 and one distant quantile at either end: 0.04 of the central range is far
    # below what predicted_density takes
    q = np.concatenate([[-1.0], np.linspace(-5e-13, 5e-13, 997), [1.0]])
    ax = plot_predicted_distribution(stand_in([q]), index_rows(1))[0]
    x, y = line(ax, "predicted density")
    np.testing.assert_allclose(y.max(), 0.996 / 4e-6, rtol=0.01)  # a kernel of half-width 2e-6 * 2
    plot_predicted_distribution(stand_in([Z]), index_rows(1), bandwidth=1e-12)
    cells = mesh_of(plot_predicted_density_map(stand_in([q, q]), index_rows(2)), 2)[1]
    assert np.isfinite(cells).all()


def test_distribution_of_a_point_prediction(plt):
    ax = plot_predicted_distribution(stand_in([np.zeros(9)], scale=2.0, mean=5.0), index_rows(1))[0]
    np.testing.assert_allclose(ax.get_xlim(), [4.92, 5.08])  # 0.04 of the target's scale on both sides
    np.testing.assert_allclose(drawn_mass(ax), 0.8, rtol=0.01)


def test_distribution_on_given_axes(plt):
    reg = stand_in([Z, 2 * Z])
    figure, given = plt.subplots(1, 2)
    axes = plot_predicted_distribution(reg, index_rows(2), axes=given, titles=["a", "b"], color="#123456")
    assert axes.shape == (2,) and all(a is b for a, b in zip(axes, given))
    assert plt.get_fignums() == [figure.number]
    assert [ax.get_title(loc="left") for ax in axes] == ["a", "b"]
    assert [ax.lines[0].get_color() for ax in axes] == ["#123456"] * 2
    _, one = plt.subplots()
    assert plot_predicted_distribution(reg, index_rows(1), axes=one, titles=["only"])[0] is one
    assert one.get_title(loc="left") == "only"


@pytest.mark.parametrize("options, match", [
    (dict(interval=0.0), "interval must be"),
    (dict(interval=1.0), "interval must be"),
    (dict(statistics=("mean", "mode")), r"unknown statistics \['mode'\]"),
    (dict(coverage=0.0), "coverage must be"),
    (dict(coverage=1.1), "coverage must be"),
    (dict(smooth=0.0), "smooth must be"),
    (dict(smooth=np.inf), "smooth must be"),
    (dict(bandwidth=0.0), "bandwidth must be"),
    (dict(bandwidth=np.nan), "bandwidth must be"),
    (dict(bandwidth=[0.1, 0.1]), "bandwidth must be"),
    (dict(y_true=[1.0]), "y_true must hold"),
    (dict(y_true=[1.0, np.nan]), r"y_true must hold .* got \[ *1\. +nan\]"),
    (dict(titles=["a"]), "titles must hold"),
    (dict(X=index_rows(0)), "X must hold 1 to 12 rows"),
    (dict(X=index_rows(13)), "plot_predicted_density_map"),
    (dict(X=np.zeros((1, 2, 3))), "X must hold"),
])
def test_distribution_input_checks(plt, options, match):
    options = {"X": index_rows(2), **options}
    with pytest.raises(ValueError, match=match):
        plot_predicted_distribution(stand_in([Z] * 13), **options)
    assert plt.get_fignums() == []


def test_distribution_refuses_another_number_of_axes(plt):
    _, one = plt.subplots()
    with pytest.raises(ValueError, match="one Axes per row"):
        plot_predicted_distribution(stand_in([Z] * 2), index_rows(2), axes=one)


@pytest.mark.parametrize("plot", [plot_predicted_distribution, plot_predicted_density_map])
def test_plots_refuse_other_objects_and_nan_predictions(plt, plot):
    with pytest.raises(TypeError, match="expected a fitted TabVDRegressor"):
        plot(object(), index_rows(2))
    with pytest.raises(ValueError, match=r"quantiles of rows \[1\] are not finite"):
        plot(stand_in([Z, np.full(9, np.nan)]), index_rows(2))
    assert plt.get_fignums() == []


def mesh_of(ax, rows):
    """(the mesh, its cells (resolution, rows))."""
    mesh, = [c for c in ax.collections if hasattr(c, "get_coordinates")]
    return mesh, np.asarray(mesh.get_array()).reshape(-1, rows)


def test_density_map_of_a_fitted_regressor(plt, fitted):
    reg, Xq = fitted
    ax = plot_predicted_density_map(reg, Xq, statistics=("mean", "median"), resolution=50)
    assert isinstance(ax, plt.Axes)
    mesh, cells = mesh_of(ax, len(Xq))
    assert cells.shape == (50, len(Xq)) and mesh.get_coordinates().shape == (51, len(Xq) + 1, 2)
    assert ax.get_xlim() == (-0.5, len(Xq) - 0.5) and (ax.get_xlabel(), ax.get_ylabel()) == ("Row", "Target")
    quantiles = np.sort(reg.predict_quantiles(Xq).astype(np.float64)) * reg.y_scale_ + reg.y_mean_
    x, mean = line(ax, "mean")
    np.testing.assert_array_equal(x, np.arange(len(Xq)))
    np.testing.assert_allclose(mean, reg.predict(Xq), rtol=1e-6)
    np.testing.assert_allclose(line(ax, "median")[1], quantiles[:, 4], rtol=1e-12)
    assert names(ax) == ["mean", "median"]
    bottom, top = ax.get_ylim()
    assert bottom < quantiles.min() and quantiles.max() < top
    np.testing.assert_allclose(cells.sum(axis=0) * (top - bottom) / 50, 0.8, atol=0.05)


def test_density_map_draws_the_rows_in_the_order_of_x(plt):
    reg = stand_in([Z, 1 + Z, 5 + 2 * Z, 9 + Z])
    x = np.array([0.0, 1.0, 3.0, 10.0])
    order = np.array([2, 0, 3, 1])
    ax = plot_predicted_density_map(reg, index_rows(4), x)
    other = plot_predicted_density_map(reg, index_rows(4)[order], x[order])
    (mesh, cells), (other_mesh, other_cells) = mesh_of(ax, 4), mesh_of(other, 4)
    np.testing.assert_array_equal(cells, other_cells)
    np.testing.assert_array_equal(mesh.get_coordinates(), other_mesh.get_coordinates())
    np.testing.assert_array_equal(line(ax, "mean"), line(other, "mean"))
    np.testing.assert_allclose(line(ax, "mean"), [x, [0, 1, 5, 9]], atol=1e-6)
    # the cells meet half way between neighbours; the outer ones are symmetric around their position
    np.testing.assert_allclose(mesh.get_coordinates()[0, :, 0], [-0.5, 0.5, 2.0, 6.5, 13.5])
    assert ax.get_xlabel() == "x"


def test_density_map_cells_are_the_density(plt):
    ax = plot_predicted_density_map(stand_in([Z, 3 * Z]), index_rows(2), bandwidth=0.5, coverage=1, resolution=60)
    bottom, top = ax.get_ylim()
    np.testing.assert_allclose([bottom, top], [-3.18, 3.18], rtol=1e-6)  # 3% of the range 6 on both sides
    edges = np.linspace(bottom, top, 61)
    expected = predicted_density([Z, 3 * Z], (edges[:-1] + edges[1:]) / 2, 0.5)
    np.testing.assert_allclose(mesh_of(ax, 2)[1], expected.T, atol=1e-6)


def test_density_map_options(plt):
    reg, X = stand_in([Z, 2 * Z]), index_rows(2)
    ax = plot_predicted_density_map(reg, X)
    assert len(ax.figure.axes) == 2  # the map and its colour bar
    assert ax.figure.axes[1].get_ylabel() == "Probability density"
    mesh, cells = mesh_of(ax, 2)
    np.testing.assert_allclose(mesh.get_clim(), [0, np.percentile(cells[cells > 0], 99.5)])
    figure, given = plt.subplots()
    ax = plot_predicted_density_map(reg, X, statistics=(), vmax=0.25, cmap="magma", colorbar=False, ax=given)
    assert ax is given and figure.axes == [given]
    assert ax.get_legend() is None and len(ax.lines) == 0
    mesh = mesh_of(ax, 2)[0]
    assert mesh.get_clim() == (0, 0.25) and mesh.get_cmap().name == "magma"


def test_density_map_bandwidth_is_at_least_one_cell(plt):
    """Narrower than a cell, a point mass would fall between the centres of two cells."""
    ax = plot_predicted_density_map(stand_in([np.zeros(9), Z]), index_rows(2), bandwidth=1e-9, resolution=50)
    bottom, top = ax.get_ylim()
    np.testing.assert_allclose(mesh_of(ax, 2)[1].sum(axis=0) * (top - bottom) / 50, 0.8, rtol=0.02)


@pytest.mark.parametrize("style, cmap", [("default", None), ("dark_background", None), ("default", "magma")])
def test_density_map_legend_is_readable(plt, style, cmap):
    """The legend's text stands on a nearly opaque box of the style's background, not on the colours of the map."""
    from matplotlib.colors import to_rgb

    with plt.style.context(style):
        ax = plot_predicted_density_map(stand_in([Z, 2 * Z]), index_rows(2), cmap=cmap)
        background = to_rgb(plt.rcParams["axes.facecolor"])
    legend = ax.get_legend()
    frame = legend.get_frame()
    assert legend.get_frame_on() and frame.get_facecolor() == (*background, 0.85)
    contrast = np.abs(np.subtract(to_rgb(legend.get_texts()[0].get_color()), background))
    assert contrast.min() > 0.8


def test_density_map_axis_and_colour_bar(plt):
    reg, X = stand_in([Z, 2 * Z]), index_rows(2)
    ax = plot_predicted_density_map(reg, X)
    assert all(tick == round(tick) for tick in ax.get_xticks())  # row numbers
    assert ax.collections[0].colorbar.extend == "max"
    ax = plot_predicted_density_map(reg, X, vmax=50)  # no cell is that dense
    assert ax.collections[0].colorbar.extend == "neither"


def test_density_map_of_one_value(plt):
    ax = plot_predicted_density_map(stand_in(np.zeros((2, 9)), scale=2.0, mean=5.0), index_rows(2))
    np.testing.assert_allclose(ax.get_ylim(), [3.94, 6.06])  # the target's scale around the value, and 3% of it
    assert mesh_of(ax, 2)[1].max() > 0


@pytest.mark.parametrize("options, match", [
    (dict(X=index_rows(1)), "at least 2 rows"),
    (dict(X=np.zeros(3)), "at least 2 rows"),
    (dict(x=[0.0]), "x must hold"),
    (dict(x=[1.0, 1.0]), "x must hold"),
    (dict(x=[0.0, np.nan]), "x must hold"),
    (dict(resolution=1), "resolution must be"),
    (dict(resolution=10.0), "resolution must be"),
    (dict(resolution=True), "resolution must be"),
    (dict(vmax=0.0), "vmax must be"),
    (dict(statistics=("mode",)), "unknown statistics"),
    (dict(coverage=0.0), "coverage must be"),
    (dict(smooth=-1.0), "smooth must be"),
    (dict(bandwidth=-1.0), "bandwidth must be"),
])
def test_density_map_input_checks(plt, options, match):
    options = {"X": index_rows(2), **options}
    with pytest.raises(ValueError, match=match):
        plot_predicted_density_map(stand_in([Z] * 2), **options)
    assert plt.get_fignums() == []


def test_the_plots_hand_a_frame_to_the_regressor_as_it_is(arch_file, plt):
    """A DataFrame reaches the regressor with its column names and types: other names are refused there, and a
    table with a text column is drawn."""
    pd = pytest.importorskip("pandas", reason="needs pandas", exc_type=ImportError)
    X, y, Xq, _ = table("regression")
    names = [f"f{j}" for j in range(X.shape[1])]
    frame = pd.DataFrame(X, columns=names).assign(colour=np.where(X[:, 0] > 0, "red", "blue"))
    query = pd.DataFrame(Xq, columns=names).assign(colour=np.where(Xq[:, 0] > 0, "red", "blue"))
    reg = tabvd.TabVDRegressor(tabvd.load_network(arch_file, "regression"), device="cpu", recipe=None).fit(frame, y)
    assert len(plot_predicted_distribution(reg, query.iloc[:3])) == 3
    assert len(plot_predicted_distribution(reg, query.iloc[0].to_numpy())) == 1  # one row, by position
    assert plot_predicted_density_map(reg, query).get_xlim() is not None
    for plot in (plot_predicted_distribution, plot_predicted_density_map):
        with pytest.raises(ValueError, match="column"):
            plot(reg, query.iloc[:3].rename(columns={"f0": "other"}))
    with pytest.raises(ValueError, match="1 to 12 rows"):
        plot_predicted_distribution(reg, query.iloc[:0])
    with pytest.raises(ValueError, match="at least 2 rows"):
        plot_predicted_density_map(reg, query.iloc[:1])
    plt.close("all")
