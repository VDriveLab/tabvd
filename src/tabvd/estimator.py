"""What the two estimators (tabvd.classifier.TabVDClassifier, tabvd.regressor.TabVDRegressor) share: the settings,
the input checks, the query chunks, the network passes of a prediction and their context cache, moving a fitted
estimator between devices, and building one from a weights file. The estimators are the same for every released
model: what differs between models is in the weights file and the network it names (tabvd.architectures, read by
tabvd.checkpoint)."""

from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor, nn

from tabvd import memory
from tabvd.inputs import InputEncoder
from tabvd.recipe import DEFAULT_RECIPE, make_members, member_inputs, parse_options, parse_recipe, warn_caller

AUTO = "auto"
# The largest context an estimator takes: rows, and cells (rows times columns after the input encoding). Limits of
# this version of the package, not of the networks. A table of any size is taken: max_context brings it under them,
# and max_context="auto" does so by itself (context_limit rows, as a random subsample); a context that an integer or
# None would put above them is refused.
MAX_CONTEXT_ROWS, MAX_CONTEXT_CELLS = 1_000_000, 10_000_000
AUTO_QUERY_CHUNK_FLOOR = 2048  # the fewest query rows per forward pass that query_chunk="auto" picks
FIT_PREPROCESSORS, FIT_WITH_CACHE = "fit_preprocessors", "fit_with_cache"
FIT_MODES = (FIT_PREPROCESSORS, FIT_WITH_CACHE)
# Without a kept cache a prediction encodes every member's context once per block of query rows. A block is at most
# BLOCK_ROWS rows and its members' outputs at most BLOCK_BYTES, and at least one chunk.
BLOCK_ROWS, BLOCK_BYTES = 65_536, 2**30
# Members whose tables have one shape share a network pass while the pass holds at most PASS_CELLS cells (rows times
# columns, over its members): a small table costs the pass's fixed overhead, not its arithmetic, so members in one
# pass take about half the time of their own passes (1,000 context rows of 20 columns, on an L40S). A larger table
# costs its arithmetic, and a shared pass was no faster there (10,000 rows of 20 columns: 8% slower).
# Only on PASS_DEVICES: on the CPU a pass costs its arithmetic, and a shared pass would only take more memory.
PASS_CELLS, PASS_DEVICES = memory.SHARED_PASS_CELLS, ("cuda",)


def default_device(device=None) -> torch.device:
    """`device`, or CUDA when it is available, else the CPU."""
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def check_cat_idx(cat_idx, num_features: int) -> list[int] | None:
    """The indices of the categorical columns, checked: None stays None (all numeric); else sorted distinct
    integers in [0, num_features). A boolean mask is refused (it would be read as the indices 0 and 1)."""
    if cat_idx is None:
        return None
    values = np.asarray(cat_idx).reshape(-1) if np.ndim(cat_idx) else np.asarray([cat_idx])
    if values.size and values.dtype.kind not in "iu":
        hint = "; pass the indices of a boolean mask, e.g. np.flatnonzero(mask)" if values.dtype.kind == "b" else ""
        raise ValueError(f"cat_idx must hold integer column indices, got dtype {values.dtype}{hint}")
    if values.size and (values.min() < 0 or values.max() >= num_features):
        raise ValueError(f"cat_idx must lie in [0, {num_features}) (the columns of X), got {values.tolist()}")
    return sorted({int(j) for j in values})


def context_limit(columns: int) -> int:
    """The most context rows of a table of `columns` columns within MAX_CONTEXT_ROWS and MAX_CONTEXT_CELLS (0: not
    even one row)."""
    return min(MAX_CONTEXT_ROWS, MAX_CONTEXT_CELLS // columns)


def check_context_size(rows: int, columns: int, *, auto: bool = False) -> None:
    """Refuse a context of `rows` rows of `columns` columns above MAX_CONTEXT_ROWS or MAX_CONTEXT_CELLS. auto: the
    caller's max_context may be "auto", and the message names it."""
    cells = rows * columns
    if rows > MAX_CONTEXT_ROWS or cells > MAX_CONTEXT_CELLS:
        most = context_limit(columns)
        setting = f"max_context to at most {most:,}" + (', or to "auto",' if auto else "")
        raise ValueError(
            f"the context would hold {rows:,} rows of {columns:,} columns ({cells:,} cells); this version of tabvd "
            f"takes at most {MAX_CONTEXT_ROWS:,} context rows and {MAX_CONTEXT_CELLS:,} context cells. "
            + (f"Set {setting} to predict from a subsample of the rows" if most >= 1 else
               "The table has more columns than a single context row may hold: select columns first"))


class TabVDEstimator:
    """The shared part of the estimators. A subclass sets `task` and implements fit and the predictions.

    Settings (constructor arguments, and attributes a caller may change between calls):

    device          where the network runs (None: CUDA when available, else the CPU); change it with to()
    recipe          None: one forward pass on the raw features; "sdm" (structured-data-models' default recipe) or
                    "tabvd" (TabVD's own): the ensembles of tabvd.recipe
    num_estimators  the members of the recipe (None: 8)
    recipe_options  the options of recipe "tabvd" for experiments, a dict (None: the defaults); see tabvd.recipe. Read
                    at the next fit
    max_context     the most context rows: None for every row of fit, an integer (above it the context is a random
                    subsample), or "auto" for every row unless the table is above MAX_CONTEXT_ROWS or
                    MAX_CONTEXT_CELLS, or a network pass with the rows is estimated not to fit in the free memory of
                    a CUDA device (tabvd.memory): then as many rows as the limits and the memory allow, with a
                    RuntimeWarning. A context that None or an integer puts above the limits is refused. Read at the
                    next fit
    fit_mode        "fit_preprocessors" (default): fit stores the context and fits the recipe's preprocessing, and
                    every prediction call encodes the context in the network again. "fit_with_cache": fit also runs
                    the network on the context and keeps what the query rows read from it (the context cache), so a
                    prediction costs its query rows only. The cache takes memory on the device in proportion to the
                    context rows (for TabVD-Small-v1.0 about 32 KB per context row under bfloat16, twice that in
                    float32), for every member of the recipe; it is rebuilt after to() and after a change of amp
    query_chunk     the query rows of one network pass: an integer, or "auto" for as many as the context has rows
                    (at least 2048), fewer when that is estimated not to fit in the free memory of a CUDA device,
                    and half as many again after a pass that ran out of memory (tabvd.memory). It bounds the
                    memory of a pass. The context is encoded once per prediction call and block of query rows, not
                    once per chunk (networks without a context cache encode it with every chunk)
    query_pad       pad the query rows of every forward pass to a multiple of this many rows (None: no padding);
                    see _chunks
    seed            seeds the recipe's draws and the subsample of a capped context; read at the next fit
    amp             run the network under bfloat16 autocast on CUDA (the CPU always runs float32)
    """

    task: str
    # the first key of the generator that picks context rows above max_context (tabvd.seeding.keyed_rng)
    context_key = "tabvd-context"

    def __init__(self, model: nn.Module, *, device=None, max_context: int | str | None = None,
                 query_chunk: int | str = 2048, query_pad: int | None = None, seed: int = 0, amp: bool = True,
                 recipe: str | None = None, num_estimators: int | None = None, recipe_options: dict | None = None,
                 fit_mode: str = FIT_PREPROCESSORS):
        if getattr(model, "task", None) != self.task:
            other = "TabVDRegressor" if self.task == "classification" else "TabVDClassifier"
            raise ValueError(f"{type(self).__name__} needs a {self.task} model (tabvd.load_network(path, "
                             f"{self.task!r})), got task {getattr(model, 'task', None)!r}; use {other}")
        self.recipe, self.num_estimators = parse_recipe(recipe, num_estimators)
        self.recipe_options = parse_options(self.recipe, recipe_options)
        self.device = default_device(device)
        self.model = model.to(self.device).eval()
        self.max_context, self.query_chunk, self.query_pad = max_context, query_chunk, query_pad
        self.seed, self.amp, self.fit_mode = seed, amp, fit_mode
        self.caches_, self._cache_key = None, None

    def _fit_safely(self, X, y, cat_idx):
        """The subclass's _fit, with two guarantees. The context caches of an earlier fit are dropped first, so that
        their memory is free for this fit and counts as free in its estimate. And a fit that fails leaves the
        estimator as it was, fitted on the earlier table or unfitted (the dropped caches are built again by the next
        prediction)."""
        self._drop_caches()
        saved = dict(self.__dict__)
        try:
            return self._fit(X, y, cat_idx)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(saved)
            raise

    def _drop_caches(self) -> None:
        self.caches_ = None

    def _check_settings(self) -> None:
        """The settings a caller may change between calls: max_context None, "auto" or an integer >= 1, query_pad
        None or an integer >= 1, query_chunk "auto" or an integer >= 1, fit_mode one of FIT_MODES (the cache needs a
        network with one)."""
        if self.fit_mode not in FIT_MODES:
            raise ValueError(f"fit_mode must be one of {FIT_MODES}, got {self.fit_mode!r}")
        if self.fit_mode == FIT_WITH_CACHE and not hasattr(self.model, "encode"):
            raise ValueError(f"fit_mode {FIT_WITH_CACHE!r} needs a network with a context cache; "
                             f"{getattr(self.model, 'architecture', type(self.model).__name__)} has none")
        for name in ("max_context", "query_pad", "query_chunk"):
            value = getattr(self, name)
            if (name != "query_pad" and isinstance(value, str) and value == AUTO) or \
                    (name != "query_chunk" and value is None):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                allowed = {"query_chunk": 'an integer >= 1 or "auto"', "query_pad": "None or an integer >= 1",
                           "max_context": 'None, an integer >= 1 or "auto"'}[name]
                raise ValueError(f"{name} must be {allowed}, got {value!r}")

    def _context_features(self, X, cat_idx=None) -> tuple[np.ndarray, list[int] | None]:
        """The table of fit as the network takes it: a new float32 array (n, W), n and W at least 1, infinite cells
        NaN (the network's missing value), and the checked indices of its categorical columns (None: none). A table
        of numbers is taken as it is; text, category, boolean and date columns are encoded by the fitted inputs_
        (tabvd.inputs.InputEncoder), which predictions apply again. Sets n_features_in_ (the columns of X),
        n_features_ (W, the columns after the encoding) and n_rows_in_ (n)."""
        self._check_settings()
        self.inputs_ = InputEncoder().fit(X, cat_idx)
        X = self.inputs_.transform(X)
        if self.inputs_.passthrough_:
            X = np.array(X, dtype=np.float32)  # a copy: the caller's array is not changed below
        if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
            raise ValueError(f"X must be (rows, features) with at least one row and one feature, got shape "
                             f"{X.shape}")
        X[np.isinf(X)] = np.nan
        self.n_features_in_, self.n_features_, self.n_rows_in_ = self.inputs_.n_features_in_, X.shape[1], len(X)
        return X, check_cat_idx(self.inputs_.cat_idx_, X.shape[1])

    def _query_features(self, X) -> np.ndarray:
        """The table of a prediction as a new float32 array (rows, W), encoded as the context was; infinite cells
        become NaN."""
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError(f"this {type(self).__name__} is not fitted yet: call fit(X, y) first")
        self._check_settings()
        X = self.inputs_.transform(X)
        if self.inputs_.passthrough_:
            X = np.array(X, dtype=np.float32)  # a copy: the caller's array is not changed below
        X[np.isinf(X)] = np.nan
        return X

    def _context_cap(self, rows: int, *, copies: int = 1, least: int = 1) -> int | None:
        """The most context rows of this fit of `rows` rows, None when every row is kept: max_context. "auto" is
        resolved in two steps, each with a RuntimeWarning when it lowers the rows: a table above MAX_CONTEXT_ROWS or
        MAX_CONTEXT_CELLS keeps context_limit rows, and those are resolved against the free memory of the device
        (tabvd.memory; None off CUDA) for `copies` fitted copies of the members (the sub-problems of a classifier
        with many classes), never below `least` rows. Refuses a context that None or an integer puts above the
        limits, and a table of which not one row is within them. Sets context_cap_ (the result) and memory_limited_
        (whether "auto" lowered the rows for the memory)."""
        cap, self.memory_limited_ = self.max_context, False
        if isinstance(cap, str):  # "auto"
            columns = self.n_features_
            most = min(rows, context_limit(columns))  # the rows this version of the package takes
            if most < 1:
                self._check_context(rows)
            cap = most if most < rows else None
            taken = f"all {rows:,} rows" if cap is None else \
                f"{most:,} rows (the most this version of tabvd takes of the table's {rows:,})"
            advice = "Set max_context to an integer to choose the number of rows yourself" + \
                (", or to None to keep every row" if cap is None else "")
            free, fit = memory.free_bytes(self.device), most
            if free is not None:
                settings = dict(self._memory_settings(), copies=copies)
                fit = max(least, memory.largest_context(most, columns, int(memory.BUDGET * free), **settings))
            if fit < most:
                cap, self.memory_limited_ = fit, True
                need = memory.needed_bytes(most, AUTO_QUERY_CHUNK_FLOOR, columns, share=False, **settings)
                warn_caller(
                    f"a context of {taken} of {columns:,} columns is estimated to need "
                    f"{need / memory.GIB:.1f} GiB on {self.device}, where {free / memory.GIB:.1f} GiB are free: "
                    f"the context is a random subsample of {fit:,} rows (max_context=\"auto\"). {advice}")
            elif cap is not None:
                warn_caller(
                    f"the table holds {rows:,} rows of {columns:,} columns ({rows * columns:,} cells), and this "
                    f"version of tabvd takes at most {MAX_CONTEXT_ROWS:,} context rows and {MAX_CONTEXT_CELLS:,} "
                    f"context cells: the context is a random subsample of {most:,} rows (max_context=\"auto\"). "
                    f"{advice}")
        else:
            self._check_context(rows if cap is None else min(rows, int(cap)))
            cap = None if cap is None or cap >= rows else int(cap)
        self.context_cap_ = cap
        return cap

    def _amp(self) -> bool:
        """Whether the network passes run under bfloat16 autocast."""
        return bool(self.amp) and self.device.type == "cuda"

    def _check_context(self, rows: int) -> None:
        """Refuse a context of `rows` rows above MAX_CONTEXT_ROWS or MAX_CONTEXT_CELLS."""
        check_context_size(rows, self.n_features_, auto=True)

    def _cat_mask(self, cat_idx: list[int] | None) -> np.ndarray | None:
        """(1, W) bool: the categorical columns of check_cat_idx's result; None stays None."""
        if cat_idx is None:
            return None
        mask = np.zeros((1, self.n_features_), dtype=bool)
        mask[0, cat_idx] = True
        return mask

    def _query_rows(self) -> int:
        """The query rows of one network pass: query_chunk, or for "auto" as many as the context has rows, at
        least AUTO_QUERY_CHUNK_FLOOR, so that a pass holds at most about twice the memory the context alone
        needs; fewer when a pass of that many is estimated not to fit in the free memory of a CUDA device
        (tabvd.memory.largest_chunk)."""
        if not isinstance(self.query_chunk, str):
            return int(self.query_chunk)
        wanted = max(AUTO_QUERY_CHUNK_FLOOR, self.n_context_)
        free = memory.free_bytes(self.device)
        if free is None:
            return wanted
        return memory.largest_chunk(self.n_context_, self.n_features_, wanted, int(memory.BUDGET * free),
                                    **self._memory_settings())

    def _memory_settings(self) -> dict:
        """The settings the estimates of tabvd.memory depend on."""
        return dict(task=self.task, recipe=self.recipe, amp=self._amp(), cached=self.fit_mode == FIT_WITH_CACHE,
                    members=1 if self.recipe is None else self.num_estimators)

    def _chunks(self, X: np.ndarray, step: int) -> Iterator[tuple[np.ndarray, int]]:
        """(query rows of one forward pass, m): X in chunks of `step` rows; the first m rows of a chunk are
        X's. With query_pad, a chunk is padded with copies of its last row to a multiple of query_pad rows (a pad
        above the chunk size counts as the chunk size), so the forward passes of calls with different numbers of rows
        have the same shapes. A query row never reads another query row, so the padding changes no prediction; it
        removes the differences in the last bits that kernels and thread splits of other shapes give (a row then
        gets the same prediction whether it is predicted alone or with others, as long as both calls fall into the
        same padded size)."""
        pad = min(self.query_pad, step) if self.query_pad else 0
        for s in range(0, len(X), step):
            chunk = X[s : s + step]
            m = len(chunk)
            extra = (-m) % pad if pad else 0
            if extra:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], extra, axis=0)])
            yield chunk, m

    def _make_members(self):
        """The unfitted members of the recipe (tabvd.recipe.Members)."""
        return make_members(self.recipe, self.num_estimators, self.seed, self.device, self.task,
                            **(self.recipe_options or {}))

    @torch.no_grad()
    def _member_outputs(self, chunk: np.ndarray, m: int | None = None) -> list[Tensor]:
        """For a network without a context cache: its float32 output (rows, num_outputs) of every member of the
        recipe on one chunk of query rows, context and chunk in one forward pass per member; the members run one
        after the other. Warns as _warn_not_finite."""
        members = self.ensemble_
        out, checks = [], []
        for k, (x_ctx, y_ctx, mask, standardized, x_query) in enumerate(
                zip(members.x_context, members.y_context, members.masks, members.standardized,
                    members.transform(chunk), strict=True)):
            x, cat_mask = member_inputs(x_ctx, x_query, mask)
            with self._autocast():
                output = self.model((x, y_ctx[None]), context_size=len(x_ctx), cat_mask=cat_mask,
                                    standardized=standardized)[0]
            out.append(output.float())
            checks.append((out[k], m, k))
        self._warn_not_finite(checks)
        return out

    def _contexts(self) -> list[tuple[Tensor, Tensor, Tensor, bool]]:
        """Per member of the recipe (one entry without a recipe): the context features (c, W), the context targets
        (c,), the categorical mask (W,) and whether the features are standardized already. A member left without
        columns has one zero column, as tabvd.recipe.member_inputs gives it."""
        if self.recipe is None:
            x = torch.from_numpy(self.X_context_).to(self.device)
            mask = torch.zeros(x.shape[1], dtype=torch.bool, device=self.device) if self.cat_mask_ is None else \
                torch.from_numpy(self.cat_mask_).to(self.device).reshape(-1)
            return [(x, torch.from_numpy(self.y_context_).to(self.device), mask, False)]
        members = self.ensemble_
        tables = zip(members.x_context, members.y_context, members.masks, members.standardized, strict=True)
        return [(x.new_zeros(len(x), 1), y, mask.new_zeros(1), flag) if x.shape[1] == 0 else (x, y, mask, flag)
                for x, y, mask, flag in tables]

    def _views(self, chunk: np.ndarray) -> list[Tensor]:
        """The query rows of a chunk as every member sees them (one entry without a recipe), a zero column for a
        member without columns."""
        if self.recipe is None:
            return [torch.from_numpy(chunk).to(self.device)]
        return [view.new_zeros(len(view), 1) if view.shape[1] == 0 else view
                for view in self.ensemble_.transform(chunk)]

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self._amp())

    def _groups(self, contexts: list, query_rows: int) -> list[list[int]]:
        """The members of every network pass: members whose tables have one shape (context rows, columns, and
        standardized or not) run together, as many as PASS_CELLS allows for the context and query_rows query rows
        of each, on a device of PASS_DEVICES; a member is in one group, in member order."""
        groups, open_groups = [], {}
        cells = PASS_CELLS if self.device.type in PASS_DEVICES else 0
        for k, (x, _, _, standardized) in enumerate(contexts):
            key = (tuple(x.shape), bool(standardized))
            limit = max(1, cells // ((x.shape[0] + query_rows) * x.shape[1]))
            if key not in open_groups or len(open_groups[key]) >= limit:
                open_groups[key] = []
                groups.append(open_groups[key])
            open_groups[key].append(k)
        return groups

    @staticmethod
    def _stacked(contexts: list, group: list[int]) -> tuple[Tensor, Tensor, Tensor, bool]:
        """The tables of a group as one batch: features (B, c, W), targets (B, c), masks (B, W), standardized."""
        x, y, mask = (torch.stack([contexts[k][i] for k in group]) for i in range(3))
        return x, y, mask, contexts[group[0]][3]

    @torch.no_grad()
    def _caches(self) -> list:
        """The kept context caches, (members, cache) per group of members, built when missing or when amp or the
        device changed since."""
        key = (bool(self.amp), str(self.device))
        if self.caches_ is None or self._cache_key != key:
            contexts, caches = self._contexts(), []
            for group in self._groups(contexts, 0):
                x, y, mask, standardized = self._stacked(contexts, group)
                with self._autocast():
                    caches.append((group, self.model.encode(x, y, cat_mask=mask, standardized=standardized)[0]))
            self.caches_, self._cache_key = caches, key
        return self.caches_

    def _fitted(self) -> None:
        """The end of fit: the caches of an earlier fit are dropped, and built now with fit_mode "fit_with_cache"."""
        self.caches_ = None
        if self.fit_mode == FIT_WITH_CACHE:
            try:
                self._caches()
            except torch.OutOfMemoryError as err:
                self.caches_ = None
                raise self._out_of_memory("the context caches of fit_mode \"fit_with_cache\" do", err) from err

    def _out_of_memory(self, what: str, err: Exception) -> torch.OutOfMemoryError:
        """The error for device memory running out, with what a caller can do about it."""
        rows, columns = getattr(self, "n_context_", 0), getattr(self, "n_features_", 0)
        return torch.OutOfMemoryError(
            f"{what} not fit in the memory of {self.device} for a context of {rows:,} rows of {columns:,} columns. "
            'Use max_context="auto" or a smaller max_context to predict from fewer context rows, a smaller '
            'query_chunk, fit_mode="fit_preprocessors" or fewer num_estimators; tabvd.memory.estimate_memory gives '
            f"the memory a table needs. The device's message: {err}")

    def __getstate__(self) -> dict:
        """A pickle holds no context caches: with fit_mode "fit_with_cache" the next prediction builds them."""
        return {**self.__dict__, "caches_": None}

    def cache_nbytes(self) -> int:
        """The bytes the context caches hold on the device (0 without caches)."""
        return sum(cache.nbytes() for _, cache in self.caches_ or [])

    def _block_rows(self, chunk_rows: int) -> int:
        """The query rows of a block: as many chunks as BLOCK_ROWS and BLOCK_BYTES allow, at least one."""
        members = 1 if self.recipe is None else self.num_estimators
        rows = min(BLOCK_ROWS, BLOCK_BYTES // (4 * self.model.num_outputs * members))
        return max(1, rows // chunk_rows) * chunk_rows

    def _outputs(self, X: np.ndarray) -> Iterator[list[Tensor]]:
        """Per block of the query rows X, in order: the network's float32 output (rows of the block, num_outputs) of
        every member (one entry without a recipe), in the member's own class codes or on its own targets: _passes
        with _query_rows() query rows per pass. Under query_chunk "auto", a pass that runs out of device memory is
        run again with half the query rows (a RuntimeWarning says so), down to tabvd.memory.MIN_QUERY_ROWS; the
        blocks before it are not run again. Kept caches that are missing (after to(), a pickle or a change of amp)
        are built first: fewer query rows would not help them fit."""
        if self.fit_mode == FIT_WITH_CACHE and hasattr(self.model, "encode"):
            try:
                self._caches()
            except torch.OutOfMemoryError as err:
                self.caches_ = None
                raise self._out_of_memory("the context caches of fit_mode \"fit_with_cache\" do", err) from err
        chunk_rows, done = self._query_rows(), 0
        while True:
            failed = None
            try:
                for outputs in self._passes(X[done:], chunk_rows):
                    done += len(outputs[0])
                    yield outputs
                return
            except torch.OutOfMemoryError as err:
                if not isinstance(self.query_chunk, str) or chunk_rows <= memory.MIN_QUERY_ROWS:
                    raise self._out_of_memory("a network pass does", err) from err
                failed = str(err).split(". ")[0]
            # outside the except block: the error and the tensors its traceback holds are released by now
            chunk_rows = max(memory.MIN_QUERY_ROWS, chunk_rows // 2)
            torch.cuda.empty_cache()
            warn_caller(f"a network pass ran out of memory on {self.device} ({failed}); running it again with "
                        f"{chunk_rows:,} query rows per pass (query_chunk=\"auto\")")

    @torch.no_grad()
    def _passes(self, X: np.ndarray, chunk_rows: int) -> Iterator[list[Tensor]]:
        """_outputs for chunks of chunk_rows query rows.

        The members run in groups (_groups), a group in one network pass. With kept caches (fit_mode
        "fit_with_cache") a block is a chunk and every pass reads the cache. Else every group encodes its contexts
        with the first chunk of a block, keeps the cache for the block's other chunks and drops it. A network
        without a context cache runs context and chunk together, member by member and chunk by chunk. Warns about
        a recipe member whose output for a chunk's own rows is not finite (see _warn_not_finite)."""
        if not hasattr(self.model, "encode"):
            for chunk, m in self._chunks(X, chunk_rows):
                if self.recipe is not None:
                    yield [out[:m] for out in self._member_outputs(chunk, m)]
                    continue
                (x_ctx, y_ctx, mask, _), (x_query,) = self._contexts()[0], self._views(chunk)
                with self._autocast():
                    out = self.model((torch.cat([x_ctx, x_query])[None], y_ctx[None]), context_size=len(x_ctx),
                                     cat_mask=mask[None] if self.cat_mask_ is not None else None)[0]
                yield [out.float()[:m]]
            return
        if self.fit_mode == FIT_WITH_CACHE:
            kept = self._caches()
            groups, tables, block = [group for group, _ in kept], None, chunk_rows
        else:
            contexts = self._contexts()
            groups = self._groups(contexts, chunk_rows)  # not by the rows asked for: the same passes for any X
            tables = [self._stacked(contexts, group) for group in groups]
            kept, block = None, self._block_rows(chunk_rows)
        for start in range(0, len(X), block):
            chunks = list(self._chunks(X[start : start + block], chunk_rows))
            views = [self._views(chunk) for chunk, _ in chunks]
            outputs: list = [None] * sum(len(group) for group in groups)
            checks = []
            for g, group in enumerate(groups):
                cache = None if kept is None else kept[g][1]
                parts = []
                for (_, m), view in zip(chunks, views, strict=True):
                    x_query = torch.stack([view[k] for k in group])
                    with self._autocast():
                        if cache is None:
                            x_ctx, y_ctx, mask, standardized = tables[g]
                            cache, out = self.model.encode(x_ctx, y_ctx, x_query, cat_mask=mask,
                                                           standardized=standardized, keep=len(chunks) > 1)
                        else:
                            out = self._query(cache, x_query)
                    checks += [(out[j], m, k) for j, k in enumerate(group)]
                    parts.append(out[:, :m])
                del cache
                joined = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
                for j, k in enumerate(group):
                    outputs[k] = joined[j]
            self._warn_not_finite(checks)
            del checks
            yield outputs

    def _query(self, cache, x_query: Tensor) -> Tensor:
        """The network's output for the query rows x_query (members, rows, columns) of members with a kept cache;
        several members take the rows a part at a time when together they hold many cells
        (tabvd.memory.shared_query_rows), so that a shared pass does not need far more memory than one member's."""
        members, rows, columns = x_query.shape
        step = memory.shared_query_rows(rows, columns, members)
        if step >= rows:
            return self.model.query(cache, x_query)
        return torch.cat([self.model.query(cache, x_query[:, at : at + step]) for at in range(0, rows, step)], 1)

    def _warn_not_finite(self, checks: list[tuple[Tensor, int | None, int]]) -> None:
        """Warn about every recipe member k whose output for the first m rows of a chunk (None: all; the others
        are padding) is not finite in the outputs in use (the classes of the context, or every quantile): the
        output step may hide it, as a trimmed mean drops the member and a softmax makes every probability of the
        row NaN. checks: (output, m, k) per member and chunk. They are read in one go after the passes of a block
        are queued: reading a result waits for the device, and a wait after every pass would keep the next pass
        from being queued while the device works."""
        if self.recipe is None or not checks:
            return
        classes = self.ensemble_.classes
        finite = torch.stack([out[:m, : len(classes[k]) if classes else None].isfinite().all()
                              for out, m, k in checks]).tolist()
        for k in dict.fromkeys(k for (_, _, k), ok in zip(checks, finite, strict=True) if not ok):
            warn_caller(f"the network's output of member {k} of recipe {self.recipe!r} holds values that are not "
                        "finite, so the combined prediction is not reliable")

    def to(self, device) -> TabVDEstimator:
        """Move the network and everything fitted (the recipe's members and their preprocessing) to `device`;
        later predictions run there. Works before and after fit. The context caches are dropped; with fit_mode
        "fit_with_cache" the next prediction builds them on the new device. Returns self."""
        self.caches_ = None
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        members = getattr(self, "ensemble_", None)
        if members is not None:
            members.to(self.device)
        return self

    @classmethod
    def from_pretrained(cls, weights: str | os.PathLike | None = None, *, device=None,
                        recipe: str | None = DEFAULT_RECIPE, num_estimators: int | None = None,
                        max_context: int | str | None = AUTO, seed: int = 0, amp: bool | str = AUTO,
                        query_chunk: int | str = AUTO, query_pad: int | None = 256,
                        recipe_options: dict | None = None, fit_mode: str = FIT_PREPROCESSORS):
        """An unfitted estimator on a released model. `weights`: the name of a released model (a key of
        tabvd.hub.MODELS, e.g. "tabvd-small-v1.0"), the path of a weights file, or None for the default model
        (tabvd.hub.resolve_weights). Defaults: the recipe tabvd.recipe.DEFAULT_RECIPE with 8 members (num_estimators
        None), max_context "auto" (every row unless the table is above the package's limits or the device memory is
        short), query_chunk "auto" and fit_mode "fit_preprocessors" ("fit_with_cache" keeps the context cache: see
        the class docstring); recipe None is a single forward pass. amp "auto": bfloat16 autocast when the file's
        precision is "bf16" (autocast applies on CUDA only; on the CPU the network runs in float32). The other
        settings: see the class docstring of TabVDEstimator."""
        from tabvd.checkpoint import load_config, load_network
        from tabvd.hub import resolve_weights

        path = resolve_weights(weights)
        config = load_config(path)
        device = default_device(device)
        model = load_network(path, cls.task, device=device)
        if amp == AUTO:
            amp = config["precision"] == "bf16"
        return cls(model, device=device, max_context=max_context, query_chunk=query_chunk, query_pad=query_pad,
                   seed=seed, amp=bool(amp), recipe=recipe, num_estimators=num_estimators,
                   recipe_options=recipe_options, fit_mode=fit_mode)
