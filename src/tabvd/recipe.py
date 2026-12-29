"""The inference recipes of the TabVD estimators (tabvd.classifier.TabVDClassifier, tabvd.regressor.TabVDRegressor).

    recipe None (the constructors' default)
                            one forward pass per chunk of query rows on the raw features: nothing here runs.
    recipe "sdm"            the default inference recipe of structured-data-models (sdm; that of its Kumo Tabular
                            model) around the network, in TabVD's own implementation (tabvd.preprocessing): N processed
                            views of the table, 8 by default. It is the baseline that recipe "tabvd" is compared with.
    recipe "tabvd"          TabVD's own ensemble, based on recipe "sdm": member 0 is the single pass of recipe None,
                            the other members are processed views of the table; 8 members by default.

DEFAULT_RECIPE is the recipe of from_pretrained and of the fine-tuning wrappers.

The estimators and the fine-tuning loop see one interface, Members, with an implementation per recipe (SdmMembers,
TabVDMembers; make_members picks it): per member the context features, their categorical mask, the context targets and
whether the network still has to standardize the features; the query rows in every member's view; and the output step
that combines the members' network outputs. What a processed view is (the steps on the features, the class codes, the
random draws) is described in tabvd.preprocessing; the generator is seeded with the estimator's seed.

SdmMembers: every member is a processed view, member k with the transform option k % 4 of identity, power, robust,
rank. Its output step is sdm's. Classification: the mean over members of the class logits, then a softmax over the
classes; regression: each member's quantiles sorted, then per quantile the mean over members without the int(0.2 * N)
lowest and highest (one of 8 at each end).

TabVDMembers, by member:

    member 0       the clean view, the forward pass of recipe None: raw float32 features (NaN kept), the caller's
                   categorical columns, uncoded class ids, unflipped targets, standardized by the network. One
                   difference, the outliers option: far outliers of a numerical column are clipped first
    member k >= 1  a processed view, called perturbed: the features and classes of member k of recipe "sdm", the
                   transform option k % 4 included. The random draws (sign flips, column order, class offsets) are
                   those of an ensemble of N-1 members, so they are not the draws of that member k

and its options (keyword arguments; the estimators take them as recipe_options; the first value of an option in
OPTIONS is its default):

    context_rows     classification above the estimator's max_context: how each member's context rows are drawn.
                     "proportional": the class shares of the table (the single pass's subsample, recipe "sdm");
                     "sqrt" (default): the classes in proportion to the square roots of their sizes; "balanced": the
                     same number of rows per class. In the last two a class with fewer rows than its share is taken
                     whole and the others share the rest, so a rare class keeps far more of its rows than its share of
                     the table gives it. A member's logits then get log(a class's share of the table / its share of
                     the member's rows) added per class before the members are combined: the member's probabilities
                     under the table's class shares (the correction of a prior shift). Without a cap it has no effect
    outliers         member 0. "clip" (default): a finite cell of a numerical column is clipped to the column's
                     median -+ 20 robust standard deviations (the interquartile range / 1.349), all three from the
                     finite cells of member 0's context rows; a column whose interquartile range is 0 is left alone,
                     and so are categorical columns, missing and infinite cells. The network standardizes a column by
                     its mean and standard deviation, so a few extreme cells otherwise squeeze all other rows of the
                     column into one value (measured: on a table with such cells in 63 of 64 columns the clean
                     member's error halves). A table without such cells is not changed; "keep": the raw cells
    target_flip      regression. "alternate" (default): the members with an odd k >= 1 (1, 3, 5, 7 of 8) get the
                     negated context targets, and their quantiles are mapped back before the members are combined: the
                     quantile at level p of -Y is minus the quantile at level 1 - p of Y, so q becomes -q in reversed
                     order; "none": every member sees the targets as they are
    class_combine    classification, on logits put in the order of the class ids. "logits": the mean over members, then
                     a softmax (the output step of recipe "sdm"); "probabilities": a softmax per member, then the mean
    quantile_combine regression, on each member's mapped-back and sorted quantiles. "trimmed_mean": per quantile level
                     the mean over members without the int(0.2 * N) lowest and highest (as recipe "sdm"); "pool":
                     the quantiles of the equal-weight mixture of the members: per row all N * Q values sorted and cut
                     into Q consecutive groups of N, whose means they are (the mean of the result is the mean of the
                     members' means, and N equal members give that member back)

An option of the other task is accepted and has no effect. The output step of TabVDMembers is torch code of this
module (combine_logits, combine_quantiles); a single member's quantiles are returned as the network gave them.

The network gets each member's table as one table: context rows, then a chunk of query rows, the member's categorical
mask, the context labels in the member's codes, and standardized=True for a processed view, which is standardized
already (the model would do it a second time otherwise), False for the clean member. Members run one after the other,
each over the same query chunks as a single pass, so the peak memory is a single pass's.

Classes: a classification model of M outputs takes up to M classes (32 for TabVD-Small), the shift running over
the classes present; tabvd.classifier splits a table of more into sub-problems of at most M (tabvd.ecoc).

Targets: a regression model reads its quantiles out of the context targets themselves, so every member's context
targets are the estimator's standardized targets (negated for a flipped member), set by Members.set_targets and by
nothing else: fit leaves y_context empty for regression. The target step of sdm's recipe (a z-score and random sign
flips) draws from the recipe's generator, so SdmMembers runs it, but its result is not used. The members' quantiles are
combined as above, in that standardized space.

Context cap: sdm's recipe has none. Above the estimator's max_context each member k has its own random subsample:
the estimator's single-pass subsample for member 0, the same sampler keyed with k for the others (stratified for
classes). Recipe "tabvd" draws every member's rows by its context_rows option instead (member 0 included, which
above the cap is then no longer the single pass of recipe None).
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import torch
from torch import Tensor

from tabvd.preprocessing import MAX_COLUMNS, TRIM_FRACTION, ProcessedMembers

RECIPES = ("none", "sdm", "tabvd")
DEFAULT_RECIPE = "tabvd"  # of from_pretrained and the fine-tuning wrappers
DEFAULT_ESTIMATORS = 8  # the members of sdm's benchmark setting for its small and medium models
ROW_POWERS = {"sqrt": 0.5, "balanced": 0.0, "proportional": 1.0}  # context_rows: the power of the class sizes
CLIP_SIGMAS = 20.0  # outliers="clip": member 0's cells beyond this many robust standard deviations are clipped
OPTIONS = {  # the options of recipe "tabvd" and their values
    "context_rows": tuple(ROW_POWERS),
    "outliers": ("clip", "keep"),
    "target_flip": ("alternate", "none"),
    "class_combine": ("logits", "probabilities"),
    "quantile_combine": ("trimmed_mean", "pool"),
}


def warn_caller(message: str) -> None:
    """A RuntimeWarning at the line that called the package: the nearest frame outside tabvd and torch (torch's no_grad
    decorator puts frames of its own between the package's). Python's default filter prints a repeated message once per
    such line."""
    frame, level = sys._getframe(), 1
    while frame.f_back is not None and frame.f_globals.get("__name__", "").split(".")[0] in ("tabvd", "torch"):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, RuntimeWarning, stacklevel=level)


def parse_recipe(recipe: str | None, num_estimators: int | None) -> tuple[str | None, int]:
    """(recipe or None, members): recipe None or "none" -> (None, 1); "sdm" and "tabvd" -> (recipe, num_estimators
    or 8). num_estimators without a recipe is refused (it would be silently ignored)."""
    if recipe in (None, "none"):
        if num_estimators not in (None, 1):
            raise ValueError(f"num_estimators {num_estimators} needs recipe 'sdm' or 'tabvd' (without a recipe a "
                             "prediction is one forward pass)")
        return None, 1
    if recipe not in RECIPES:
        renamed = ' (recipe "kumo" is now called "sdm")' if recipe == "kumo" else ""
        raise ValueError(f"unknown inference recipe {recipe!r}; known: {', '.join(RECIPES)}{renamed}")
    n = DEFAULT_ESTIMATORS if num_estimators is None else num_estimators
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"num_estimators must be a positive int, got {num_estimators!r}")
    return recipe, int(n)


def parse_options(recipe: str | None, options: dict | None) -> dict[str, str]:
    """The options of a recipe, checked, as a new dict (None: empty). Only recipe "tabvd" has options."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError(f"recipe_options must be None or a dict, got {options!r}")
    if options and recipe != "tabvd":
        raise ValueError(f"recipe_options {sorted(options, key=str)} need recipe 'tabvd', got recipe {recipe!r}")
    for name, value in options.items():
        if name not in OPTIONS:
            raise ValueError(f"unknown name {name!r} in recipe_options; known: {', '.join(OPTIONS)}")
        if value not in OPTIONS[name]:
            raise ValueError(f"recipe_options: {name} must be one of {OPTIONS[name]}, got {value!r}")
    return dict(options)


def member_rows(n: int, cap: int | None, members: int, draw) -> np.ndarray | None:
    """(members, cap) sorted row indices of each member's context, or None when the n rows fit under cap. draw(k):
    the sorted indices of member k (member 0: the single-pass subsample)."""
    if not cap or n <= cap:
        return None
    return np.stack([draw(k) for k in range(members)])


def make_members(recipe: str, num_members: int, seed: int, device, task: str, **options) -> Members:
    """The unfitted members of a recipe ("sdm" or "tabvd"); options: those of recipe "tabvd"."""
    if recipe not in ("sdm", "tabvd"):
        raise ValueError(f"recipe {recipe!r} has no members")
    options = parse_options(recipe, options)
    return (SdmMembers if recipe == "sdm" else TabVDMembers)(num_members, seed, device, task, **options)


class Members:
    """The members of a recipe fitted on one table's context, for a task and a seed. A subclass implements fit,
    transform and the output step of its recipe. Fitted, one entry per member k:

    x_context     (c, W_k) float32 context features in the member's view, on `device`
    masks         (W_k,) bool: the categorical columns of that view
    y_context     (c,) context targets: the member's class codes, or float32 regression targets (set_targets; empty
                  before it)
    standardized  whether the view is standardized already: the `standardized` argument of the model's call
    classes       (classification) the class id, as a string, of every code of the member
    signs         (regression) 1.0, or -1.0 for a member that sees the negated targets

    and processed, the ProcessedMembers of the processed views (None without one); rows, the members' context rows;
    row_power, how the estimator draws those rows above its context cap (classification): the classes in proportion
    to their sizes to this power (1.0: the class shares of the table).
    """

    row_power = 1.0

    def __init__(self, num_members: int, seed: int, device, task: str):
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be classification or regression, got {task!r}")
        self.num_members, self.seed, self.task = int(num_members), int(seed), task
        self.device = torch.device(device)
        self.signs = [1.0] * self.num_members
        self.processed: ProcessedMembers | None = None
        self.rows = None
        self.x_context, self.masks, self.y_context, self.standardized, self.classes = [], [], [], [], []

    def fit(self, X, y, cat_idx=None, rows: np.ndarray | None = None) -> Members:
        """Fit on the features X (n, C) float (NaN missing, categorical columns as category codes), the indices cat_idx
        of the categorical columns and the target y (class ids 0..K-1, or floats), on `device`. rows (E, c): each
        member's own context rows (the context cap), else every row is every member's context."""
        raise NotImplementedError

    def transform(self, X) -> list[Tensor]:
        """The query rows X (R, C) in every member's view: (R, W_k) float32 each."""
        raise NotImplementedError

    def class_output(self, logits: list[Tensor]) -> Tensor:
        """Member class logits (R, K) each, column j the class the member coded j -> (R, K) probabilities of
        classes 0..K-1."""
        raise NotImplementedError

    def quantile_output(self, quantiles: list[Tensor]) -> Tensor:
        """Member quantiles (R, Q) each, of the targets the member saw -> (R, Q) quantiles of the unflipped targets."""
        raise NotImplementedError

    def set_targets(self, y) -> Members:
        """Regression: make y (n,), the caller's standardized targets of all rows of fit, the context targets of every
        member: its own rows of them, times its sign."""
        own = torch.from_numpy(np.array(y, dtype=np.float32)).to(self.device)
        views = {1.0: own}  # members with the same rows and sign share a tensor
        if -1.0 in self.signs:
            views[-1.0] = -own
        if self.rows is None:
            self.y_context = [views[sign] for sign in self.signs]
        else:
            self.y_context = [views[sign][torch.from_numpy(rows).to(self.device)]
                              for sign, rows in zip(self.signs, self.rows, strict=True)]
        return self

    def to(self, device) -> Members:
        """Move everything fitted (the members' contexts, masks and labels, and the statistics that transform applies)
        to `device`; later calls run there."""
        self.device = torch.device(device)
        clean = self.num_members - (self.processed.num_members if self.processed else 0)
        self.x_context = [t.to(self.device) for t in self.x_context[:clean]]
        self.masks = [t.to(self.device) for t in self.masks[:clean]]
        self.y_context = [t.to(self.device) for t in self.y_context]
        if self.processed is not None:  # its tables are shared, not copied
            self.processed.to(self.device)
            self.x_context += self.processed.x_context
            self.masks += self.processed.masks
        return self


class SdmMembers(Members):
    """Recipe "sdm": num_members processed views with the options and the output step of sdm's default recipe."""

    def fit(self, X, y, cat_idx=None, rows: np.ndarray | None = None) -> SdmMembers:
        self.rows = rows
        self.processed = own = ProcessedMembers(self.num_members, self.seed, self.device, self.task)
        own.fit(X, y, cat_idx, rows)
        if own.width > self.num_members * MAX_COLUMNS:  # recipe "tabvd" has member 0, which takes every column
            warn_caller(f"some of the {own.width} columns are seen by no member: {self.num_members} members take "
                        f"{MAX_COLUMNS} columns each")
        self.x_context, self.masks, self.classes = list(own.x_context), list(own.masks), list(own.classes)
        self.y_context = list(own.y_context) if self.task == "classification" else []
        self.standardized = [True] * self.num_members
        return self

    def transform(self, X) -> list[Tensor]:
        return self.processed.transform(X)

    def class_output(self, logits: list[Tensor]) -> Tensor:
        return self.processed.class_output(logits)

    def quantile_output(self, quantiles: list[Tensor]) -> Tensor:
        return self.processed.quantile_output(quantiles)


class TabVDMembers(Members):
    """Recipe "tabvd": the clean member 0 and num_members - 1 processed views, with the options of the module docstring.
    class_combine and quantile_combine are read by the output step, so they may be changed on a fitted object;
    target_flip and context_rows are read by the constructor (context_rows by the estimator too, when it draws the
    members' rows)."""

    OPTION_ORDER = ("power", "robust", "rank", "identity")  # of members 1, 2, ...: option k % 4 of SDM_OPTIONS

    def __init__(self, num_members: int, seed: int, device, task: str, *, context_rows: str = "sqrt",
                 outliers: str = "clip", target_flip: str = "alternate", class_combine: str = "logits",
                 quantile_combine: str = "trimmed_mean"):
        super().__init__(num_members, seed, device, task)
        parse_options("tabvd", {"context_rows": context_rows, "outliers": outliers, "target_flip": target_flip,
                                "class_combine": class_combine, "quantile_combine": quantile_combine})
        self.target_flip, self.class_combine, self.quantile_combine = target_flip, class_combine, quantile_combine
        self.outliers = outliers
        self.bounds: tuple[Tensor, Tensor] | None = None  # member 0's clip bounds per column (outliers="clip")
        self.context_rows, self.row_power = context_rows, ROW_POWERS[context_rows]
        self.prior_shift: Tensor | None = None  # (E, K) added to the members' logits (classification under a cap)
        if task == "regression" and target_flip == "alternate":
            self.signs = [-1.0 if k % 2 else 1.0 for k in range(self.num_members)]

    def fit(self, X, y, cat_idx=None, rows: np.ndarray | None = None) -> TabVDMembers:
        X, y, self.rows = np.asarray(X, dtype=np.float32), np.asarray(y), rows
        clean = slice(None) if rows is None else rows[0]
        mask = torch.zeros(X.shape[1], dtype=torch.bool)
        mask[[] if cat_idx is None else [int(j) for j in cat_idx]] = True
        own = torch.from_numpy(X[clean].copy()).to(self.device)
        self.bounds = outlier_bounds(own, mask.to(self.device)) if self.outliers == "clip" else None
        self.x_context, self.masks = [self._clipped(own)], [mask.to(self.device)]
        self.y_context, self.classes, self.processed = [], [], None
        self.standardized = [False] + [True] * (self.num_members - 1)
        self.prior_shift = None
        if self.task == "classification":
            self.y_context.append(torch.from_numpy(y[clean].astype(np.float32)).to(self.device))
            self.classes.append(tuple(str(c) for c in range(int(y.max()) + 1)))
            if rows is not None and self.row_power != 1.0:
                self.prior_shift = prior_shift(y, rows).to(self.device)
        if self.num_members > 1:
            self.processed = own = ProcessedMembers(self.num_members - 1, self.seed, self.device, self.task,
                                                    options=self.OPTION_ORDER, target_step=False)
            own.fit(X, y, cat_idx, None if rows is None else rows[1:])
            self.x_context += own.x_context
            self.masks += own.masks
            self.y_context += own.y_context  # empty for regression
            self.classes += own.classes
        return self

    def _clipped(self, x: Tensor) -> Tensor:
        """Member 0's table with the finite cells clipped to its bounds (outliers="clip"); x itself otherwise."""
        if self.bounds is None:
            return x
        low, high = self.bounds
        return torch.where(torch.isfinite(x), torch.minimum(torch.maximum(x, low), high), x)

    def transform(self, X) -> list[Tensor]:
        clean = self._clipped(torch.from_numpy(np.array(X, dtype=np.float32)).to(self.device))
        return [clean] + (self.processed.transform(X) if self.processed else [])

    def to(self, device) -> TabVDMembers:
        super().to(device)
        if self.bounds is not None:
            self.bounds = (self.bounds[0].to(self.device), self.bounds[1].to(self.device))
        return self

    def member_logits(self, logits: list[Tensor]) -> Tensor:
        """Member class logits (R, K) each, column j the class the member coded j -> (E, R, K) float32, column c the
        class c for every member."""
        ordered = []
        for classes, out in zip(self.classes, logits, strict=True):
            code = np.argsort([int(float(name)) for name in classes])  # code[c]: the member's code of class c
            ordered.append(out.float()[:, torch.as_tensor(code, device=out.device)])
        stacked = torch.stack(ordered)
        if self.prior_shift is not None:
            stacked = stacked + self.prior_shift.to(stacked.device)[:, None, : stacked.size(-1)]
        return stacked

    def member_quantiles(self, quantiles: list[Tensor]) -> Tensor:
        """Member quantiles (R, Q) each, of the targets the member saw -> (E, R, Q) float32 quantiles of the unflipped
        targets, not sorted."""
        return torch.stack([-q.float().flip(-1) if sign < 0 else q.float()
                            for sign, q in zip(self.signs, quantiles, strict=True)])

    def class_output(self, logits: list[Tensor]) -> Tensor:
        """member_logits, combined by class_combine."""
        return combine_logits(self.member_logits(logits), self.class_combine)

    def quantile_output(self, quantiles: list[Tensor]) -> Tensor:
        """member_quantiles, combined by quantile_combine; a single member's are returned as they are."""
        members = self.member_quantiles(quantiles)
        return members[0] if len(members) == 1 else combine_quantiles(members, self.quantile_combine)


def outlier_bounds(x: Tensor, categorical: Tensor) -> tuple[Tensor, Tensor]:
    """(low, high), each (C,) float32 on x's device: per column of x (rows, C) the median -+ CLIP_SIGMAS robust standard
    deviations, the robust standard deviation being the interquartile range / 1.349 (a normal column's standard
    deviation), all from the column's finite cells with linear interpolation between them. -inf and +inf, which
    clip nothing, for a categorical column, a column without a finite cell and one whose interquartile range is 0."""
    values = torch.where(torch.isfinite(x), x, torch.nan).sort(dim=0).values  # NaN sorts last
    count = torch.isfinite(values).sum(0)

    def quantile(level: float) -> Tensor:
        position = level * (count - 1).clamp(min=0).double()
        below, above = position.floor().long(), position.ceil().long()
        a, b = values.gather(0, below[None])[0].double(), values.gather(0, above[None])[0].double()
        return a + (b - a) * (position - below)

    first, median, third = quantile(0.25), quantile(0.5), quantile(0.75)
    reach = CLIP_SIGMAS * (third - first) / 1.349
    clip = (count > 0) & (reach > 0) & ~categorical.to(x.device)
    inf = torch.full_like(median, torch.inf)
    return torch.where(clip, median - reach, -inf).float(), torch.where(clip, median + reach, inf).float()


def prior_shift(y: np.ndarray, rows: np.ndarray) -> Tensor:
    """(E, K) float32: per member and class id 0..K-1, log(the class's share of y / its share of the member's rows
    y[rows[k]]), K = max(y) + 1. Added to a member's class logits it gives the member's probabilities under the class
    shares of y, for a member whose rows were not drawn with those shares. 0 for a class without rows in y; a class
    missing from a member's rows only (the samplers keep one row at least) gets 0 too."""
    y = np.asarray(y).astype(np.int64)
    k = int(y.max()) + 1
    table = np.bincount(y, minlength=k) / len(y)
    out = np.zeros((len(rows), k), dtype=np.float32)
    for e, own in enumerate(rows):
        member = np.bincount(y[own], minlength=k) / len(own)
        seen = (table > 0) & (member > 0)
        out[e, seen] = np.log(table[seen] / member[seen])
    return torch.from_numpy(out)


def combine_logits(logits: Tensor, method: str) -> Tensor:
    """(E, R, K) class logits of E members, the columns in the same order -> (R, K) probabilities: "logits" (softmax of
    the mean) or "probabilities" (mean of the softmaxes)."""
    if method == "logits":
        return torch.softmax(logits.mean(dim=0), dim=-1)
    if method == "probabilities":
        return torch.softmax(logits, dim=-1).mean(dim=0)
    raise ValueError(f"class_combine must be one of {OPTIONS['class_combine']}, got {method!r}")


def combine_quantiles(quantiles: Tensor, method: str) -> Tensor:
    """(E, R, Q) quantiles of E members, on the same levels -> (R, Q), each member's sorted first: "trimmed_mean" (per
    level the mean without the int(0.2 E) lowest and highest members) or "pool" (per row the E * Q values sorted, the
    mean of each of the Q consecutive groups of E)."""
    if method == "trimmed_mean":
        out = quantiles.sort(dim=-1).values
        cut = int(TRIM_FRACTION * len(out))
        if cut:
            out = out.sort(dim=0).values[cut : len(out) - cut]
        return out.mean(dim=0)
    if method == "pool":
        e, r, q = quantiles.shape
        pooled = quantiles.movedim(0, -1).reshape(r, q * e).sort(dim=-1).values
        # float64: the mean of E equal float32 values is that value
        return pooled.reshape(r, q, e).double().mean(dim=-1).to(quantiles.dtype)
    raise ValueError(f"quantile_combine must be one of {OPTIONS['quantile_combine']}, got {method!r}")


def member_inputs(x_context: Tensor, x_query: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """One member's network input (1, c + R, W) and mask (1, W). A member left without columns (every column
    constant) gets one zero column, as the network needs at least one."""
    x = torch.cat([x_context, x_query])
    if x.shape[1] == 0:
        x, mask = x.new_zeros(x.shape[0], 1), mask.new_zeros(1)
    return x[None], mask[None]
