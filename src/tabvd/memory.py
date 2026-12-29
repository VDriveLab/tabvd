"""How much device memory a prediction takes, estimated, and what the estimators do when it is not there.

The estimate is a fit to measurements, not a bound. Network passes of TabVD-Small-v1.0 were run on an NVIDIA L40S
for tables of 2,000 to 150,000 context rows, 5 to 300 columns and 2,048 query rows or as many as the context, both
tasks, a single pass and recipe "tabvd", bfloat16 and float32 (116 shapes), and the peak of
torch.cuda.max_memory_allocated over the prediction recorded. It follows

    bytes = per_cell * rows * columns + per_row * rows + per_regression_row * query rows + constant

with rows = context rows + query rows of the pass, to within +2% and -34% of the rounded-up constants below (PASS);
on average the formula is 11% above the measurement. A processed member of a recipe takes what the unprocessed
table takes.

A device has to hold more than that peak, because the allocator cannot reuse every block it has freed. 16 of the
shapes were run again under a cap on the process's device memory, raised step by step: a pass ran in 1.15 to 1.7
times its peak allocated memory, and without a cap the allocator reserved 1.2 to 2.4 times the peak. The estimate
is the formula times OVERHEAD, the largest factor seen. TabVD-Small-v0.3b was not measured; it is given the same
constants.

The kept caches of fit_mode "fit_with_cache" (CACHE, measured on 10 shapes with 1 and 8 members) are within 3% of
their formula. Building them takes, at its peak, the caches and less than one pass over the context of a member,
and ran in 1.05 to 1.25 times that peak (CACHE_OVERHEAD); a prediction afterwards takes the caches and a pass.

What the estimators do with it (tabvd.estimator), on a CUDA device only; on the CPU nothing below applies:

    max_context="auto"   fit keeps every row (of a table above the limits of tabvd.estimator: the rows they allow)
                         when a prediction with them fits in the free device memory, and
                         otherwise the most rows that fit, as a random subsample (the one max_context=n gives), with
                         a RuntimeWarning that names the numbers. The default of from_pretrained
    query_chunk="auto"   a prediction takes as many query rows per pass as the context has rows (at least 2,048), or
                         fewer when that does not fit in the free device memory, down to MIN_QUERY_ROWS
    out of memory        a pass that fails with torch.OutOfMemoryError under query_chunk="auto" is run again with half
                         the query rows, down to MIN_QUERY_ROWS; then the error is raised with advice

estimate_memory is the same arithmetic for a user who wants to know before loading a table."""

from __future__ import annotations

import torch

from tabvd.recipe import parse_recipe

GIB = 2**30
# bytes per cell, per row, per query row of a regression pass, and constant, of the peak allocated memory of a network
# pass over one table: (bfloat16, float32)
PASS = {True: (2_500, 9_000, 40_000, 64 * 2**20), False: (4_900, 18_000, 40_000, 64 * 2**20)}
# What a pass needs on the device over its peak allocated memory: the allocator cannot reuse every freed block, so a
# pass that allocates at most A bytes at a time runs out of memory on a device with less than about OVERHEAD * A
OVERHEAD = 1.7
# a kept context cache of TabVD-Small-v1.0 (fit_mode "fit_with_cache"), per member: bytes per context row, per
# column and per cell under bfloat16; the first two double in float32 (measured, see docs/usage.md)
CACHE = (33_000, 750_000, 130)
CACHE_MARGIN = 1.1  # the cache estimate is multiplied by it
CACHE_OVERHEAD = 1.25  # what building the caches needs on the device over its peak allocated memory
BUDGET = 0.9  # the share of the free device memory that fit and predict plan with
MIN_QUERY_ROWS = 256  # the fewest query rows of a pass the automatic fallback goes down to, and what it rounds to
MIN_CONTEXT_ROWS = 256  # the fewest context rows max_context="auto" goes down to
MEMBER_COLUMNS = 500  # a processed member of a recipe keeps at most this many columns (tabvd.preprocessing)
SHARED_PASS_CELLS = 2**18  # tabvd.estimator.PASS_CELLS: members of one shape share a pass of at most this many cells
SHARED_QUERY_CELLS = 2**20  # the query cells that members sharing kept caches take in one pass (shared_query_rows)
FIT_MODES = ("fit_preprocessors", "fit_with_cache")


def pass_allocated(context_rows: int, query_rows: int, columns: int, *, task: str = "classification",
                   amp: bool = True, members: int = 1) -> int:
    """The estimated peak of the memory one network pass allocates, in bytes, for `members` tables of this shape in
    the pass."""
    cell, row, regression, constant = PASS[bool(amp)]
    rows = context_rows + query_rows
    own = cell * rows * columns + row * rows + (regression * query_rows if task == "regression" else 0)
    return members * own + constant


def pass_bytes(context_rows: int, query_rows: int, columns: int, **settings) -> int:
    """The estimated device memory one network pass needs, in bytes: OVERHEAD times pass_allocated."""
    return int(OVERHEAD * pass_allocated(context_rows, query_rows, columns, **settings))


def shared_members(context_rows: int, query_rows: int, columns: int, members: int, cached: bool) -> int:
    """The most processed members of a recipe in one network pass on a CUDA device (TabVDEstimator._groups): as many
    as SHARED_PASS_CELLS cells allow, counted over the context and, without kept caches, the query rows."""
    rows = context_rows + (0 if cached else query_rows)
    return max(1, min(members, SHARED_PASS_CELLS // max(1, rows * columns)))


def shared_query_rows(query_rows: int, columns: int, members: int) -> int:
    """The query rows that `members` members sharing kept caches take in one pass, of a chunk of query_rows: the
    chunk when their query cells together stay within SHARED_QUERY_CELLS or within the cells of one member's chunk,
    else as many rows as that allows, a multiple of MIN_QUERY_ROWS and at least that. So a shared pass holds about
    what a pass of one member holds, or little."""
    rows = max(SHARED_QUERY_CELLS, query_rows * columns) // (members * columns)
    if members == 1 or rows >= query_rows:
        return query_rows
    return min(query_rows, max(MIN_QUERY_ROWS, rows // MIN_QUERY_ROWS * MIN_QUERY_ROWS))


def prediction_bytes(context_rows: int, query_rows: int, columns: int, *, task: str, recipe: str | None, members: int,
                     amp: bool, cached: bool, share: bool = True) -> int:
    """The largest pass of a prediction: the unprocessed table on its own (a single pass, member 0 of recipe
    "tabvd"), or the processed members that share a pass (share False: as if every member had its own pass)."""
    alone = pass_bytes(context_rows, query_rows, columns, task=task, amp=amp) if recipe != "sdm" else 0
    if recipe is None:
        return alone
    width = min(columns, MEMBER_COLUMNS)
    processed = members - (recipe == "tabvd")
    if processed < 1:
        return alone
    together = shared_members(context_rows, query_rows, width, processed, cached) if share else 1
    rows = shared_query_rows(query_rows, width, together) if cached else query_rows
    return max(alone, pass_bytes(context_rows, rows, width, task=task, amp=amp, members=together))


def stored_bytes(context_rows: int, columns: int, members: int, recipe: str | None) -> int:
    """The bytes the fitted members' tables take on the device (float32 cells; the unprocessed table has every
    column, a processed member at most MEMBER_COLUMNS)."""
    if recipe is None:
        return 4 * context_rows * columns
    full = 1 if recipe == "tabvd" else 0
    return 4 * context_rows * (full * columns + (members - full) * min(columns, MEMBER_COLUMNS))


def cache_bytes(context_rows: int, columns: int, members: int, amp: bool = True) -> int:
    """The estimated bytes of the kept context caches of fit_mode "fit_with_cache", all members."""
    per_row, per_column, per_cell = CACHE
    scale = 1 if amp else 2
    return int(CACHE_MARGIN * members * (scale * (per_row * context_rows + per_column * columns)
                                         + per_cell * context_rows * columns))


def needed_bytes(context_rows: int, query_rows: int, columns: int, *, task: str, recipe: str | None, members: int,
                 amp: bool, cached: bool, copies: int = 1, share: bool = True) -> int:
    """Everything a fitted estimator and one pass of a prediction hold on the device, estimated. members: those of
    the recipe (1 without one); copies: the fitted copies of them (the sub-problems of a classifier with more classes
    than the network has outputs), which run one after the other; share: see prediction_bytes. With kept caches:
    the larger of what building them needs (all caches and a pass over the context of the widest member, times
    CACHE_OVERHEAD) and of what a prediction needs afterwards (all caches and its largest pass)."""
    settings = dict(task=task, recipe=recipe, members=members, amp=amp, cached=cached, share=share)
    total = prediction_bytes(context_rows, query_rows, columns, **settings)
    if cached:
        width = min(columns, MEMBER_COLUMNS) if recipe == "sdm" else columns
        caches = copies * cache_bytes(context_rows, width, members, amp)
        building = prediction_bytes(context_rows, 0, columns, **settings) / OVERHEAD  # the passes that encode
        total = max(caches + total, int(CACHE_OVERHEAD * (caches + building)))
    return total + copies * stored_bytes(context_rows, columns, members, recipe)


def estimate_memory(context_rows: int, features: int, query_rows: int | None = None, *,
                    task: str = "classification", recipe: str | None = "tabvd", num_estimators: int | None = None,
                    amp: bool = True, fit_mode: str = "fit_preprocessors") -> int:
    """The device memory, in bytes, that an estimator needs on a CUDA device for a table of `context_rows` rows and
    `features` columns (the columns after the input encoding: a date column counts as its 5 or 6 numeric columns):
    the fitted tables, the largest network pass of a prediction with `query_rows` query rows per pass (None: as many
    as query_chunk="auto" takes, the context rows and at least 2,048) and, with fit_mode "fit_with_cache", the caches.
    The weights (about 0.15 GB for TabVD-Small) are not included, and for more classes than the network has outputs
    the fitted tables and the caches are needed once per sub-problem. The other arguments are the estimators'
    settings. An estimate from measurements of TabVD-Small-v1.0 on one GPU type (see the module docstring), usually
    above what is needed; divide by 2**30 for GiB."""
    if task not in ("classification", "regression"):
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
    if fit_mode not in FIT_MODES:
        raise ValueError(f"fit_mode must be one of {FIT_MODES}, got {fit_mode!r}")
    if context_rows < 1 or features < 1 or (query_rows is not None and query_rows < 1):
        raise ValueError("context_rows, features and query_rows must be at least 1")
    recipe, members = parse_recipe(recipe, num_estimators)
    query = max(2_048, context_rows) if query_rows is None else query_rows
    return needed_bytes(context_rows, query, features, task=task, recipe=recipe, members=members, amp=amp,
                        cached=fit_mode == "fit_with_cache")


def free_bytes(device: torch.device) -> int | None:
    """The bytes a process may still take on a CUDA device: what the driver reports free plus what torch holds
    without using. None on other devices (no fallback there)."""
    if device.type != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


def _largest(most: int, least: int, fits) -> int:
    """The largest n in [least, most] with fits(n), by bisection (fits holds up to some n and not above it); `least`
    when not even that fits, and `most` when it is below `least`."""
    if most <= least or fits(most):
        return most
    low, high = least, most  # fits(high) is False; low is the answer so far
    if not fits(low):
        return least
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low


def largest_context(rows: int, columns: int, budget: int, **settings) -> int:
    """The most context rows, at most `rows`, whose needed_bytes with 2,048 query rows stays within `budget`; at least
    MIN_CONTEXT_ROWS, or `rows` if that is fewer. settings: those of needed_bytes. Passes shared by several members
    are not counted: only small contexts share, where fewer context rows save nothing and the query rows of a pass
    are what gives way (largest_chunk)."""
    return _largest(rows, MIN_CONTEXT_ROWS,
                    lambda n: needed_bytes(n, 2_048, columns, share=False, **settings) <= budget)


def largest_chunk(context_rows: int, columns: int, wanted: int, budget: int, **settings) -> int:
    """The most query rows of a pass, at most `wanted`, whose prediction_bytes stays within `budget`: a multiple of
    MIN_QUERY_ROWS (the passes pad their query rows to such multiples) and at least that, or `wanted` if it is
    fewer or fits. settings: those of prediction_bytes."""
    step = MIN_QUERY_ROWS
    blocks = _largest(-(-wanted // step), 1,
                      lambda n: prediction_bytes(context_rows, n * step, columns, **settings) <= budget)
    return min(wanted, blocks * step)
