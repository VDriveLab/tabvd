"""Mixed-type tables as the numbers the estimators read: InputEncoder turns text, categorical, boolean and date columns
into float32 columns and says which of them hold category codes.

    enc = InputEncoder().fit(X, cat_idx)    # a numpy array (or anything numpy converts to one) or a pandas DataFrame
    enc.transform(X)                        # (rows, n_features_out_) float32, NaN = missing
    enc.cat_idx_                            # the output columns that hold category codes

A table that is numeric already (every column of a numpy number or boolean dtype) is passed through: transform is
np.asarray(X, dtype=np.float32) and cat_idx_ the caller's cat_idx, with column names replaced by positions. Any other
table is read column by column. The type of a column is decided in fit, by the first rule that applies (missing: None,
NaN, NaT, pandas.NA):

    dtype of numbers or booleans    numeric: the values as float32, also for a column named in cat_idx
    dtype timedelta                 numeric: the duration in days
    dtype datetime                  a date (below), with or without a time zone
    dtype category (pandas)         a category (below), whatever the categories are
    text and other objects, by the values that are not missing:
      none                          every output is missing
      ISO dates or date objects     a date. ISO: YYYY-MM-DD, with an optional time HH:MM[:SS[.fraction]] after "T" or a
                                    space, and an optional offset (Z, +07:00) after the time; all values have to match
      timedelta objects             numeric: the duration in days
      all numbers, or text that     numeric. Text that float() reads as a number counts, "007" and "1e3" included:
      reads as numbers              name such a column in cat_idx when it holds identifiers
      free text                     ValueError. Free text: more than TEXT_DISTINCT of the values are distinct, their
                                    median length is at least TEXT_LENGTH characters, and more than TEXT_SPACES of
                                    them hold whitespace
      else                          a category

A column of dates or of text that is named in cat_idx is a category, free text and text of digits included.

category    One output with the codes 0..K-1, the rank of the value among the values fit saw (by their text when they
            have no common order; the order of an ordered pandas category is not used). A missing value and a value
            fit did not see are NaN. Values are matched by their text, a whole number by its digits (1, 1.0 and "1"
            are one value, so a column that pandas turned into floats for a missing cell still matches). A table
            in which a category column has values and none of them was seen in fit gives a RuntimeWarning. A
            column with at least IDENTIFIER_VALUES distinct values, more than IDENTIFIER_DISTINCT of its values, looks
            like an identifier: fit names all such columns in one RuntimeWarning.
date        Numeric outputs: __days (days since 1970-01-01 with the time as a fraction; float32 resolves a few
            minutes), __year, __month (1-12), __day (of the month), __weekday (0 = Monday) and, when a time in fit is
            not midnight, __hour (0-23). A missing date is NaN in all of them. A time with a zone is read as the local
            time it shows, not converted to UTC, so that a day stays the day it was recorded as; a zoned pandas
            column in another zone than in fit is converted to the zone of fit first.

transform checks the columns against fit: their number, and for two DataFrames also names and order. A value that does
not fit a numeric or a date column is an error that names the column. pandas is not needed and not imported: a DataFrame
is recognized by its attributes. A fitted encoder holds builtin Python objects only and can be pickled."""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable
from dataclasses import dataclass
from operator import methodcaller
from typing import NamedTuple

import numpy as np

from tabvd.recipe import warn_caller

TEXT_DISTINCT, TEXT_LENGTH, TEXT_SPACES = 0.5, 30, 0.5  # a column of free text: see the module docstring
IDENTIFIER_DISTINCT, IDENTIFIER_VALUES = 0.5, 10  # a column that looks like an identifier

NUMBER_KINDS = "biufc"  # the numpy dtype kinds that a table passed through may have
NUMERIC, DATE, DURATION, CATEGORY, EMPTY = "numeric", "date", "duration", "category", "empty"
DATE_PARTS = ("days", "year", "month", "day", "weekday", "hour")
DAY, HOUR = 86_400_000_000, 3_600_000_000  # in microseconds
DATE_TYPES, DURATION_TYPES = (datetime.date, np.datetime64), (datetime.timedelta, np.timedelta64)
# group 1: the local date and time, as numpy parses it; the digits below a microsecond and the offset are left out
ISO_DATE = re.compile(r"(\d{4}-\d\d-\d\d([T ]\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?)?)"
                      r"(?:(?<=\.\d{6})\d{1,3})?(?(2)(?:\s?(?:Z|[+-]\d\d(?::?\d\d){0,2}))?)", re.ASCII)
WHITESPACE = re.compile(r"\s")


class _Cells(NamedTuple):
    """One column as read from the table: its cells as a 1-D array, or as codes into `categories` (-1 = missing)."""

    values: np.ndarray
    categories: list | None = None
    zone: str | None = None  # the time zone of a zoned pandas column, whose values are its local times


class _Distinct(NamedTuple):
    """The distinct values of a column without the missing ones, and per row the index of its value (-1 = missing)."""

    values: list
    codes: np.ndarray


@dataclass
class _Column:
    """What fit decided for one column of the table."""

    label: str  # the column in messages
    kind: str
    categories: list | None = None  # CATEGORY: the values in the order of their codes
    as_text: bool = False  # CATEGORY: the categories are texts, and a value is looked up by its text
    parts: tuple[str, ...] = ()  # DATE: the outputs
    zone: str | None = None


def _is_frame(X) -> bool:
    return all(hasattr(X, name) for name in ("iloc", "columns", "dtypes"))


def _is_numeric(table) -> bool:
    """Whether numpy converts the table to float32 without a look at its cells."""
    dtypes = table.dtypes if _is_frame(table) else [table.dtype]
    return all(isinstance(dtype, np.dtype) and dtype.kind in NUMBER_KINDS for dtype in dtypes)


def _as_table(X):
    """A DataFrame as it is; anything else as an array: numbers, datetimes, timedeltas or objects."""
    if _is_frame(X):
        return X
    table = np.asarray(X)
    if table.dtype.kind in "US" and not isinstance(X, np.ndarray):
        table = np.asarray(X, dtype=object)  # numpy made text of the numbers and None in a list that holds text
    if table.dtype.kind == "S":
        table = table.astype(str)
    return table if table.dtype.kind in NUMBER_KINDS + "mM" else table.astype(object)


def _read(table, j: int, zone: str | None = None) -> _Cells:
    """Column j of a table of _as_table; the times of a zoned pandas column in `zone` (None: its own)."""
    if not _is_frame(table):
        return _Cells(table[:, j])
    column = table.iloc[:, j]
    dtype = column.dtype
    if isinstance(dtype, np.dtype):
        return _Cells(column.to_numpy())
    if dtype.name == "category":
        return _Cells(column.cat.codes.to_numpy(), column.cat.categories.tolist())
    if dtype.kind == "M" and getattr(dtype, "tz", None) is not None:
        if zone not in (None, str(dtype.tz)):
            column = column.dt.tz_convert(zone)
        return _Cells(column.dt.tz_localize(None).to_numpy(), zone=str(dtype.tz))
    if dtype.kind in "biuf":  # pandas' nullable numbers and booleans
        return _Cells(column.to_numpy(dtype=np.float32, na_value=np.nan))
    return _Cells(column.to_numpy(dtype=object))


def _is_missing(value) -> bool:
    return value is None or type(value).__name__ in ("NAType", "NaTType") or bool(value != value)


def _distinct(cells: _Cells) -> _Distinct:
    """The loops over the rows are those of dict and map, which run in C."""
    values, codes = cells.categories, cells.values
    if values is None:
        kind = cells.values.dtype.kind
        rows = (cells.values.astype(f"{kind}8[us]") if kind in "mM" else cells.values).tolist()
        values = list(dict.fromkeys(rows))
    present = values if set(map(type, values)) <= {str} else [v for v in values if not _is_missing(v)]
    if cells.categories is not None:  # pandas categories hold no missing value
        return _Distinct(present, codes)
    index = dict.fromkeys(values, -1)
    index.update(zip(present, range(len(present))))
    return _Distinct(present, np.fromiter(map(index.__getitem__, rows), dtype=np.int64, count=len(rows)))


def _of_types(values: list, types) -> bool:
    return all(issubclass(t, types) for t in set(map(type, values)))


def _parse_numbers(values: list) -> np.ndarray:
    """Numbers and texts of numbers as float64; ValueError for anything else."""
    if any(issubclass(t, (np.datetime64, np.timedelta64)) for t in set(map(type, values))):
        raise ValueError("dates and durations are not numbers")  # float() would return their integer
    try:
        return np.fromiter(map(float, values), dtype=np.float64, count=len(values))
    except (TypeError, OverflowError) as err:
        raise ValueError(str(err)) from err


def _parse_dates(values: list) -> np.ndarray:
    """Date objects and ISO texts as datetime64[us], the local time they show; ValueError for anything else."""
    if not _of_types(values, (str, *DATE_TYPES)):
        raise ValueError("not all values are dates")
    if any(issubclass(t, np.datetime64) for t in set(map(type, values))):  # whose text depends on the unit
        values = [v.astype("M8[us]") if isinstance(v, np.datetime64) else v for v in values]
    texts = list(map(str, values))
    if not all(map(ISO_DATE.fullmatch, texts)):
        raise ValueError("not all values are ISO dates (YYYY-MM-DD, with an optional time)")
    return np.array(list(map(methodcaller("group", 1), map(ISO_DATE.fullmatch, texts))), dtype="M8[us]")


def _parse_durations(values: list) -> np.ndarray:
    """Timedelta objects as timedelta64[us]; ValueError for anything else."""
    if not _of_types(values, DURATION_TYPES):
        raise ValueError("not all values are timedeltas")
    return np.array(values, dtype="m8[us]")


def _numbers(cells: _Cells) -> np.ndarray:
    """A numeric column as numbers, NaN = missing; ValueError when a value is no number."""
    if cells.categories is None and cells.values.dtype.kind in NUMBER_KINDS:
        return cells.values
    distinct = _distinct(cells)
    return np.append(_parse_numbers(distinct.values), np.nan)[distinct.codes]


def _times(cells: _Cells, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """A column of dates (kind "M") or durations ("m") as (microseconds, 0 for a missing one; the missing rows)."""
    if cells.categories is None and cells.values.dtype.kind == kind:
        times = cells.values.astype(f"{kind}8[us]")
    else:
        distinct = _distinct(cells)
        parsed = (_parse_dates if kind == "M" else _parse_durations)(distinct.values)
        times = np.append(parsed, np.array(["NaT"], dtype=parsed.dtype))[distinct.codes]
    missing = np.isnat(times)
    return np.where(missing, 0, times.astype(np.int64)), missing


def _date_part(part: str, micros: np.ndarray) -> np.ndarray:
    days = micros // DAY
    if part == "days":
        return micros / DAY
    if part == "weekday":
        return (days + 3) % 7  # 1970-01-01 was a Thursday
    if part == "hour":
        return micros % DAY // HOUR
    dates = days.astype("M8[D]")
    months = dates.astype("M8[M]")
    if part == "day":
        return (dates - months.astype("M8[D]")).astype(np.int64) + 1
    return months.astype(np.int64) % 12 + 1 if part == "month" else dates.astype("M8[Y]").astype(np.int64) + 1970


def _is_free_text(texts: list[str], counts: np.ndarray) -> bool:
    """texts: the distinct values; counts: the rows of each."""
    rows = counts.sum()
    if len(texts) <= TEXT_DISTINCT * rows:
        return False
    lengths = np.fromiter(map(len, texts), dtype=np.int64, count=len(texts))
    if np.median(np.repeat(lengths, counts)) < TEXT_LENGTH:
        return False
    spaces = np.fromiter(map(bool, map(WHITESPACE.search, texts)), dtype=bool, count=len(texts))
    return bool(counts[spaces].sum() > TEXT_SPACES * rows)


def _key(value) -> str:
    """The text a category value is matched by: a whole number by its digits, whatever its type."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _category(label: str, values: list) -> _Column:
    """A category column with the distinct values of fit."""
    try:
        values = sorted(values)
    except TypeError:
        values = sorted(values, key=str)
    if _of_types(values, (int, float, np.number, np.bool_)) and not _of_types(values, DURATION_TYPES):
        return _Column(label, CATEGORY, [v.item() if isinstance(v, np.generic) else v for v in values])
    return _Column(label, CATEGORY, list(dict.fromkeys(map(_key, values))), as_text=True)


def _codes(column: _Column, cells: _Cells) -> np.ndarray:
    """A category column as codes, NaN = missing or not seen in fit."""
    distinct = _distinct(cells)
    index = {_key(category): code for code, category in enumerate(column.categories)}
    codes = [index.get(_key(value), np.nan) for value in distinct.values]
    if codes and all(code != code for code in codes):
        warn_caller(f"no value of the category column {column.label!r} was seen in fit (for example "
                    f"{distinct.values[0]!r}): the column is read as missing")
    return np.array([*codes, np.nan], dtype=np.float32)[distinct.codes]


def _some(names: Iterable, most: int = 5) -> str:
    names = list(names)
    return ", ".join(map(repr, names[:most])) + (f" and {len(names) - most} more" if len(names) > most else "")


def _cat_positions(cat_idx, names: list | None):
    """cat_idx with column names replaced by positions, sorted; without a name in it, cat_idx itself."""
    entries = list(cat_idx) if np.iterable(cat_idx) and not isinstance(cat_idx, str) else [cat_idx]
    wanted = [entry for entry in entries if isinstance(entry, str)]
    if not wanted:
        return cat_idx
    if names is None:
        raise ValueError(f"cat_idx holds column names ({_some(wanted)}), but X has none: pass positions")
    unknown = [name for name in wanted if name not in names]
    if unknown:
        raise ValueError(f"cat_idx names columns that X does not have: {_some(unknown)}")
    twice = [name for name in wanted if names.count(name) > 1]
    if twice:
        raise ValueError(f"cat_idx names columns that X has more than once: {_some(twice)}; pass positions")
    # without the names, so that the check of cat_idx sees what else the caller passed
    return _checked([names.index(entry) if isinstance(entry, str) else entry for entry in entries], len(names))


def _checked(cat_idx, num_features: int) -> list[int]:
    from tabvd.estimator import check_cat_idx  # here: tabvd.estimator imports this module

    return check_cat_idx(cat_idx, num_features) or []


class InputEncoder:
    """Turns a table into float32 numbers; the rules are in the module docstring.

    Fitted: passthrough_ (the table was numeric already), cat_idx_ (the output columns with category codes, a sorted
    list; for a table passed through the cat_idx of fit, None included), n_features_in_, n_features_out_,
    feature_names_in_ (the column names of a DataFrame, else None) and feature_names_out_ (texts; "x0", "x1", ... for a
    table without names, and <column>__<part> for the outputs of a date)."""

    def fit(self, X, cat_idx=None) -> InputEncoder:
        """Decide the type of every column. cat_idx: the categorical columns, as positions in X or as the (text) names
        of DataFrame columns; an integer is always a position. None: only those the types tell."""
        table = _as_table(X)
        if table.ndim != 2 or table.shape[0] < 1 or table.shape[1] < 1:
            raise ValueError(f"X must be (rows, features) with at least one row and one feature, got shape "
                             f"{table.shape}")
        n = table.shape[1]
        names = table.columns.tolist() if _is_frame(table) else None
        labels = [f"x{j}" for j in range(n)] if names is None else list(map(str, names))
        cat_idx = _cat_positions(cat_idx, names)
        passthrough = _is_numeric(table)
        if passthrough:
            columns, outputs, categorical = [_Column(label, NUMERIC) for label in labels], labels, cat_idx
        else:
            columns, outputs, categorical = self._fit_columns(table, labels, set(_checked(cat_idx, n)))
        self.passthrough_, self.columns_, self.cat_idx_ = passthrough, columns, categorical
        self.n_features_in_, self.n_features_out_ = n, len(outputs)
        self.feature_names_in_, self.feature_names_out_ = names, outputs
        return self

    @staticmethod
    def _fit_columns(table, labels: list[str], named: set[int]) -> tuple[list[_Column], list[str], list[int]]:
        """(the columns, the names of the outputs, the outputs with category codes)."""
        columns, outputs, categorical, texts, identifiers = [], [], [], [], []
        for j, label in enumerate(labels):
            cells = _read(table, j)
            try:
                column, distinct, rows = _fit_column(label, cells, j in named)
            except TypeError as err:  # a list or a dict in a cell
                raise ValueError(f"column {label!r} holds values that are neither numbers, dates nor categories: "
                                 f"{err}") from err
            if column is None:
                texts.append(label)
                continue
            if column.kind == CATEGORY and distinct >= IDENTIFIER_VALUES and distinct > IDENTIFIER_DISTINCT * rows:
                identifiers.append(f"{label!r} ({distinct} distinct values in {rows} rows)")
            if column.kind == CATEGORY or j in named:
                categorical.append(len(outputs))
            outputs += [f"{label}__{part}" for part in column.parts] or [label]
            columns.append(column)
        if texts:
            raise ValueError(f"free text in column {_some(texts)}: the values are long and mostly distinct. Encode the "
                             "text as numbers or drop the column; to read every distinct text as a category, name the "
                             "column in cat_idx")
        if identifiers:
            warn_caller(f"categorical columns that look like identifiers: {', '.join(identifiers)}. A value that fit "
                        "did not see is read as missing; consider dropping such a column")
        return columns, outputs, categorical

    def transform(self, X) -> np.ndarray:
        """The table as float32 (rows, n_features_out_), NaN = missing."""
        if not hasattr(self, "columns_"):
            raise RuntimeError("this InputEncoder is not fitted yet: call fit(X) first")
        table = _as_table(X)
        self._check_columns(table)
        if self.passthrough_ and _is_numeric(table):
            return np.asarray(X, dtype=np.float32)
        out = np.empty((table.shape[0], self.n_features_out_), dtype=np.float32)
        k = 0
        for j, column in enumerate(self.columns_):
            try:
                for values in _outputs(column, _read(table, j, column.zone)):
                    out[:, k] = values
                    k += 1
            except (TypeError, ValueError) as err:
                raise ValueError(f"column {column.label!r} was read as {column.kind} in fit, and X holds other values "
                                 f"there: {err}") from err
        return out

    def _check_columns(self, table) -> None:
        """ValueError unless the table has the columns of fit."""
        names, fitted = table.columns.tolist() if _is_frame(table) else None, self.feature_names_in_
        if names is not None and fitted is not None and names != fitted:
            missing = [name for name in fitted if name not in names]
            other = [name for name in names if name not in fitted]
            parts = [f"missing: {_some(missing)}"] * bool(missing) + [f"not in fit: {_some(other)}"] * bool(other)
            if not parts and len(names) != len(fitted):
                parts = [f"{len(names)} columns, {len(fitted)} in fit"]
            elif not parts:
                j = next(j for j, (a, b) in enumerate(zip(names, fitted)) if a != b)
                parts = [f"another order, from position {j} on: {names[j]!r}, in fit {fitted[j]!r}"]
            raise ValueError(f"X must have the columns of the fitted context; {'; '.join(parts)}")
        if table.ndim != 2 or table.shape[1] != self.n_features_in_:
            raise ValueError(f"X must be (rows, {self.n_features_in_}) like the fitted context, got shape "
                             f"{table.shape}")


def _fit_column(label: str, cells: _Cells, named: bool) -> tuple[_Column | None, int, int]:
    """(the column, or None for free text; for a category its distinct values and its rows, both without the missing
    ones, else 0). named: whether cat_idx names the column."""
    kind = "category" if cells.categories is not None else cells.values.dtype.kind
    if kind in NUMBER_KINDS or kind == "m":
        return _Column(label, DURATION if kind == "m" else NUMERIC), 0, 0
    if kind == "M" and not named:
        return _date_column(label, cells.values, cells.zone), 0, 0
    values, codes = _distinct(cells)
    counts = np.bincount(codes[codes >= 0], minlength=len(values))
    if kind == "category":  # those that occur
        values, counts = [values[i] for i in np.flatnonzero(counts)], counts[counts > 0]
    elif not values:
        return _Column(label, EMPTY), 0, 0
    if kind == "O":
        has_text = any(issubclass(t, str) for t in set(map(type, values)))
        rules = {DATE: _parse_dates, DURATION: _parse_durations, NUMERIC: _parse_numbers}
        for decided in () if named and has_text else (DURATION, NUMERIC) if named else rules:
            try:
                parsed = rules[decided](values)
            except ValueError:
                continue
            return _date_column(label, parsed) if decided == DATE else _Column(label, decided), 0, 0
        if has_text and not named and _is_free_text(list(map(str, values)), counts):
            return None, 0, 0
    return _category(label, values), len(values), int(counts.sum())


def _date_column(label: str, times: np.ndarray, zone: str | None = None) -> _Column:
    """A date column, with the hour when a time is not midnight."""
    times = times[~np.isnat(times)].astype("M8[us]").astype(np.int64)
    return _Column(label, DATE, parts=DATE_PARTS if (times % DAY).any() else DATE_PARTS[:-1], zone=zone)


def _outputs(column: _Column, cells: _Cells) -> Iterable[np.ndarray]:
    """The outputs of one column for the cells of a table."""
    if column.kind == NUMERIC:
        return [_numbers(cells)]
    if column.kind == CATEGORY:
        return [_codes(column, cells)]
    if column.kind == EMPTY:
        return [np.full(len(cells.values), np.nan, dtype=np.float32)]
    micros, missing = _times(cells, "M" if column.kind == DATE else "m")
    if column.kind == DURATION:
        return [np.where(missing, np.nan, micros / DAY)]
    return [np.where(missing, np.nan, _date_part(part, micros)) for part in column.parts]
