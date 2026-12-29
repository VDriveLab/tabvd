"""Mixed-type tables as numbers (tabvd.inputs): the type of every kind of column, its outputs, and the errors. The tests
that take the fixture `pd` are skipped without pandas."""

from __future__ import annotations

import datetime
import os
import pickle
import subprocess
import sys
import warnings
from decimal import Decimal

import numpy as np
import pytest

from tabvd.inputs import InputEncoder

NAN = float("nan")
TEXTS = [f"The {word} arrived late and the box was damaged" for word in ("parcel", "letter", "chair", "lamp", "book")]


@pytest.fixture
def pd():
    return pytest.importorskip("pandas", reason="needs pandas", exc_type=ImportError)


@pytest.fixture(autouse=True)
def no_warnings():
    """A warning that a test does not expect is an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def objects(*columns) -> np.ndarray:
    """An object array with these columns."""
    out = np.empty((len(columns[0]), len(columns)), dtype=object)
    for j, column in enumerate(columns):
        out[:, j] = column
    return out


def encoded(X, query=None, cat_idx=None) -> tuple[InputEncoder, np.ndarray]:
    enc = InputEncoder().fit(X, cat_idx)
    out = enc.transform(X if query is None else query)
    assert out.dtype == np.float32 and out.shape[1] == enc.n_features_out_ == len(enc.feature_names_out_)
    return enc, out


def column(values, query=None, cat_idx=None) -> list:
    """The one output of a table with one column of objects."""
    _, out = encoded(objects(values), None if query is None else objects(query), cat_idx)
    assert out.shape[1] == 1
    return out[:, 0].tolist()


def same(a, b) -> bool:
    return np.array_equal(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), equal_nan=True)


# --- numeric tables ---

@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "int64", "uint8", "bool"])
@pytest.mark.parametrize("cat_idx", [None, [2, 0], np.array([1])])
def test_a_numeric_array_is_passed_through(dtype, cat_idx):
    X = (np.random.default_rng(0).normal(size=(50, 3)) * 10).astype(np.float64)
    if dtype.startswith("float"):
        X[3, 1], X[4, 2] = np.nan, np.inf
    X = (np.abs(X) if dtype == "uint8" else X).astype(dtype)
    enc, out = encoded(X, cat_idx=cat_idx)
    assert enc.passthrough_ and enc.cat_idx_ is cat_idx
    assert out.tobytes() == np.asarray(X, dtype=np.float32).tobytes()
    assert (enc.n_features_in_, enc.n_features_out_) == (3, 3)
    assert enc.feature_names_in_ is None and enc.feature_names_out_ == ["x0", "x1", "x2"]


def test_a_numeric_frame_is_passed_through(pd):
    big = 2**53 + 1  # numpy converts this integer through float64 when another column is one
    X = pd.DataFrame({"a": [big, 2, 3], "b": [0.1, NAN, 1e-3], "c": [True, False, True]})
    enc, out = encoded(X, cat_idx=[2])
    assert enc.passthrough_ and enc.cat_idx_ == [2] and enc.feature_names_in_ == enc.feature_names_out_ == list("abc")
    assert out.tobytes() == np.asarray(X, dtype=np.float32).tobytes()
    assert InputEncoder().fit(X, cat_idx=["c", "a"]).cat_idx_ == [0, 2]


def test_a_list_of_numbers_is_passed_through():
    enc, out = encoded([[1, 2.5], [NAN, 4]])
    assert enc.passthrough_ and same(out, [[1, 2.5], [NAN, 4]])


def test_a_numeric_fit_reads_numbers_of_other_types():
    enc = InputEncoder().fit(np.ones((3, 2)))
    assert same(enc.transform(objects([1, None], ["2.5", True])), [[1, 2.5], [NAN, 1]])
    with pytest.raises(ValueError, match="column 'x1' was read as numeric in fit"):
        enc.transform(objects([1.0], ["red"]))


@pytest.mark.parametrize("values", [
    [1, 2.5, None, True, NAN, np.float32(4), Decimal("0.5")],
    ["1", " 2.5", None, "-3e2", "nan", "007", "0.1"],
])
def test_objects_that_are_numbers_are_numeric(values):
    enc, _ = encoded(objects(values))
    assert not enc.passthrough_ and enc.cat_idx_ == []
    assert same(column(values), [NAN if v is None else float(v) for v in values])


def test_objects_that_are_booleans_are_numeric():
    assert same(column([True, None, False]), [1, NAN, 0])


def test_nullable_numbers_and_booleans(pd):
    X = pd.DataFrame({"i": pd.array([1, None, 3], dtype="Int64"), "b": pd.array([True, None, False], dtype="boolean"),
                      "f": pd.array([0.1, None, 2.0], dtype="Float64")})
    enc, out = encoded(X)
    assert enc.cat_idx_ == [] and same(out, [[1, 1, 0.1], [NAN] * 3, [3, 0, 2]])


def test_a_numeric_column_named_in_cat_idx_keeps_its_values():
    X = objects([7, 12, None], ["b", "a", "b"])
    enc, out = encoded(X, cat_idx=[0])
    assert enc.cat_idx_ == [0, 1] and same(out, [[7, 1], [12, 0], [NAN, 1]])


# --- categories ---

def test_texts_become_sorted_codes():
    assert column(["red", "blue", "green", "blue"]) == [2, 0, 1, 0]


def test_missing_and_unseen_values_are_nan():
    fit = ["b", None, "a", NAN, "b"]
    assert same(column(fit), [1, NAN, 0, NAN, 1])
    assert same(column(fit, ["a", "c", None, "b", 3]), [0, NAN, NAN, 1, NAN])


def test_mixed_objects_are_matched_by_text():
    assert same(column([10, "a", 9, None, 10], ["10", 9, "a", 9.5]), [0, 1, 2, NAN])


def test_text_of_digits_is_a_category_when_named():
    values = ["007", "12", None, "007"]
    assert same(column(values), [7, 12, NAN, 7])
    assert same(column(values, cat_idx=[0]), [0, 1, NAN, 0])


def test_a_text_array_and_a_list_are_read_by_column():
    for X in (np.array([["1", "x"], ["2", "a"]]), [[1, "x"], [2, "a"]], np.array([[b"1", b"x"], [b"2", b"a"]])):
        enc, out = encoded(X)
        assert enc.cat_idx_ == [1] and out.tolist() == [[1, 1], [2, 0]]


def test_pandas_categories_and_strings(pd):
    X = pd.DataFrame({
        "color": pd.Categorical(["red", None, "blue"], categories=["red", "blue", "unused"]),
        "size": pd.Categorical([10, 2, 10]),
        "name": pd.array(["x", pd.NA, "w"], dtype="string"),
        "bin": pd.cut([1, 7, 20], [0, 5, 10, 30]),  # "(10, 30]" sorts before "(5, 10]" as a text
        "none": [None, None, None],
    })
    enc, out = encoded(X)
    assert enc.cat_idx_ == [0, 1, 2, 3]
    assert same(out, [[1, 1, 1, 0, NAN], [NAN, 0, NAN, 1, NAN], [0, 1, 0, 2, NAN]])
    # the codes are those of fit, whatever the dtype and the categories of the query; "unused" was not seen
    query = pd.DataFrame({"color": pd.Categorical(["unused", "blue"]), "size": [2.0, 3.0], "name": ["w", "x"],
                          "bin": X["bin"].astype(object).tolist()[:2], "none": ["a", 1]})
    assert same(enc.transform(query), [[NAN, 0, 0, 0, NAN], [0, NAN, 1, 1, NAN]])


def test_cat_idx_by_name_and_by_position(pd):
    X = pd.DataFrame({"when": ["2024-01-01", "2024-01-02"], "k": [3, 4], "code": ["1", "0"], "v": [0.5, 1.5]})
    for cat_idx in (["code", "k"], [1, 2], np.array([2, 1]), ["k", 2], pd.Index(["k", "code"])):
        enc, out = encoded(X, cat_idx=cat_idx)
        assert enc.cat_idx_ == [5, 6]  # after the five outputs of the date
        assert enc.feature_names_out_[5:] == ["k", "code", "v"] and out[:, 5:].tolist() == [[3, 1, 0.5], [4, 0, 1.5]]
    assert InputEncoder().fit(X, cat_idx="code").cat_idx_ == [6]


def test_a_date_named_in_cat_idx_is_a_category(pd):
    X = pd.DataFrame({"a": pd.to_datetime(["2024-01-02", None, "2024-01-01"]), "b": ["2024-01-02", None, "2024-01-01"]})
    enc, out = encoded(X, cat_idx=["a", "b"])
    assert enc.cat_idx_ == [0, 1] and same(out, [[1, 1], [NAN, NAN], [0, 0]])


@pytest.mark.parametrize("cat_idx, match", [
    (["nope"], "does not have: 'nope'"), (["twice"], "more than once: 'twice'"), ([4], "must lie in"),
    ([True, False, True, False], "boolean mask")])
def test_a_wrong_cat_idx_is_refused(pd, cat_idx, match):
    X = pd.DataFrame([["a", 1, 2, 3], ["b", 1, 2, 3]], columns=["s", "twice", "twice", "v"])
    with pytest.raises(ValueError, match=match):
        InputEncoder().fit(X, cat_idx)


def test_names_need_a_table_with_names():
    with pytest.raises(ValueError, match="X has none: pass positions"):
        InputEncoder().fit(np.ones((2, 2)), ["a"])


# --- dates and durations ---

def test_date_values():
    days = np.array([["1970-01-01"], ["1969-12-31"], ["2024-02-29"], ["NaT"], ["2000-12-31"]], dtype="M8[D]")
    enc, out = encoded(days)
    assert enc.feature_names_out_ == ["x0__days", "x0__year", "x0__month", "x0__day", "x0__weekday"]
    assert enc.cat_idx_ == [] and not enc.passthrough_
    assert same(out, [[0, 1970, 1, 1, 3], [-1, 1969, 12, 31, 2], [19782, 2024, 2, 29, 3], [NAN] * 5,
                      [11322, 2000, 12, 31, 6]])


def test_date_parts_agree_with_the_standard_library():
    rng = np.random.default_rng(0)
    times = np.datetime64("1900-01-01T00:00:00") + rng.integers(0, 200 * 365 * 86400, 2000).astype("m8[s]")
    _, out = encoded(times[:, None])
    expected = [((t - datetime.datetime(1970, 1, 1)) / datetime.timedelta(1), t.year, t.month, t.day, t.weekday(),
                 t.hour) for t in times.tolist()]
    assert same(out, expected)


@pytest.mark.parametrize("values", [
    ["2024-01-01T06:00:00", None, "2024-01-01 18:30"],
    ["2024-01-01T06:00:00Z", NAN, "2024-01-01 18:30:00.000000001+07:00"],
    [datetime.datetime(2024, 1, 1, 6), None, datetime.datetime(2024, 1, 1, 18, 30)],
    [np.datetime64("2024-01-01T06"), np.datetime64("NaT"), "2024-01-01T18:30"],
])
def test_dates_in_object_columns(values):
    enc, out = encoded(objects(values))
    assert enc.feature_names_out_[-1] == "x0__hour"
    assert same(out, [[19723.25, 2024, 1, 1, 0, 6], [NAN] * 6, [19723 + 18.5 / 24, 2024, 1, 1, 0, 18]])


def test_dates_without_a_time_have_no_hour():
    enc, out = encoded(objects([datetime.date(2024, 1, 1), None]))
    assert enc.n_features_out_ == 5 and same(out, [[19723, 2024, 1, 1, 0], [NAN] * 5])
    # the outputs are those of fit: the time of a query shows in the days only
    assert same(enc.transform(objects(["2024-01-01T12:00"])), [[19723.5, 2024, 1, 1, 0]])


def test_texts_that_are_not_all_dates_are_categories():
    for values in (["2024-01-01", "unknown"], ["2024-13-01", "2024-01-01"], ["2024-01-01Z", "2024-01-01"]):
        enc, _ = encoded(objects(values))
        assert enc.cat_idx_ == [0] and enc.n_features_out_ == 1


def test_a_date_column_takes_dates_only():
    enc = InputEncoder().fit(objects(["2024-01-01", "2024-01-02"]))
    assert np.isnan(enc.transform(np.array([[np.nan]]))).all()
    for query in (objects(["soon"]), np.array([[3.0]])):
        with pytest.raises(ValueError, match="column 'x0' was read as date in fit"):
            enc.transform(query)


def test_zoned_dates_are_read_in_local_time(pd):
    utc = pd.Series(pd.to_datetime(["2024-01-01 20:00", None], utc=True))
    local = pd.DataFrame({"t": utc.dt.tz_convert("Asia/Ho_Chi_Minh")})  # 03:00 on January 2
    enc, out = encoded(local)
    expected = [[19724.125, 2024, 1, 2, 1, 3], [NAN] * 6]
    assert enc.feature_names_out_[0] == "t__days" and same(out, expected)
    assert same(enc.transform(pd.DataFrame({"t": utc})), expected)  # the same moments in another zone
    assert same(enc.transform(pd.DataFrame({"t": local["t"].astype(object)})), expected)


def test_durations_are_days(pd):
    hours = [datetime.timedelta(hours=36), None, datetime.timedelta(days=-1)]
    X = pd.DataFrame({"a": pd.to_timedelta(hours), "b": pd.Series(hours, dtype=object)})
    enc, out = encoded(X)
    assert enc.feature_names_out_ == ["a", "b"] and same(out, [[1.5, 1.5], [NAN, NAN], [-1, -1]])
    assert same(column(hours), [1.5, NAN, -1])
    assert same(encoded(np.array([[36], [-24]], dtype="m8[h]"))[1], [[1.5], [-1]])


# --- free text and identifiers ---

def test_category_values_match_by_their_text_and_whole_numbers_by_their_digits():
    """A column of numbers and texts fitted as objects still matches when a later table holds the numbers as floats
    (pandas does that to a column with a missing cell) or as texts."""
    column = np.array([1, 2, "A", 2, 1, "A"], dtype=object)
    enc = InputEncoder().fit(column[:, None])
    codes = enc.transform(column[:, None])[:, 0]
    assert len(set(codes[[0, 1, 2]])) == 3 and codes[0] == codes[4] and codes[1] == codes[3]
    for other in (np.array([1.0, 2.0, "A", 2.0, 1.0, "A"], dtype=object), np.array(["1", "2", "A", "2", "1", "A"]),
                  np.array([np.int64(1), np.float32(2), "A", 2, True + 0, "A"], dtype=object)):
        assert np.array_equal(enc.transform(other.reshape(-1, 1))[:, 0], codes)
    # a pandas-like category of whole numbers, queried as floats and as texts
    enc = InputEncoder().fit(np.array([["3"], ["7"], ["3"], [None]], dtype=object), cat_idx=[0])
    known = enc.transform(np.array([["3"], ["7"]], dtype=object))[:, 0]
    assert known[0] != known[1]
    for other in ([[3], [7]], [[3.0], [7.0]], [[np.float64(3)], [np.int32(7)]]):
        assert np.array_equal(enc.transform(np.array(other, dtype=object))[:, 0], known)
    assert np.isnan(enc.transform(np.array([[3.5], ["x"], [3]], dtype=object))[:2, 0]).all()
    half = InputEncoder().fit(np.array([["a"], [1.5], ["a"], [1.5]], dtype=object))
    assert np.array_equal(half.transform(np.array([[1.5], ["1.5"], [1.50], ["a"]], dtype=object))[:, 0],
                          half.transform(np.array([[1.5], [1.5], [1.5], ["a"]], dtype=object))[:, 0])


def test_a_category_column_that_matches_nothing_warns():
    enc = InputEncoder().fit(np.array([["red"], ["blue"], ["red"], ["blue"]], dtype=object))
    with pytest.warns(RuntimeWarning, match="no value of the category column 'x0' was seen in fit .*'RED'"):
        out = enc.transform(np.array([["RED"], ["BLUE"]], dtype=object))
    assert np.isnan(out).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # one known value, or no value at all: no warning
        assert enc.transform(np.array([["RED"], ["blue"]], dtype=object))[1, 0] == 0
        assert np.isnan(enc.transform(np.array([[None], [None]], dtype=object))).all()
        assert enc.transform(np.empty((0, 1), dtype=object)).shape == (0, 1)


def test_free_text_is_refused():
    X = objects([1, 2, 3, 4, 5], TEXTS)
    with pytest.raises(ValueError, match="free text in column 'x1'"):
        InputEncoder().fit(X)
    enc, out = encoded(X, cat_idx=[1])  # a named column is a category whatever its texts are
    assert enc.cat_idx_ == [1] and out[:, 1].tolist() == [4, 3, 1, 2, 0]


def test_the_free_text_error_names_the_columns_of_a_frame(pd):
    with pytest.raises(ValueError, match="free text in column 'review', 'note'"):
        InputEncoder().fit(pd.DataFrame({"v": range(5), "review": TEXTS, "note": TEXTS}))


@pytest.mark.parametrize("texts", [
    TEXTS[:2] * 5,  # few distinct values
    [t[:29] for t in TEXTS],  # short
    [t.replace(" ", "_") for t in TEXTS],  # no whitespace
])
def test_what_is_not_free_text(texts):
    enc, _ = encoded(objects(texts))
    assert enc.cat_idx_ == [0]


def test_identifiers_are_reported_once():
    names = [f"u{i:02d}" for i in range(20)]
    X = objects(names, names, ["a", "b"] * 10, range(20))
    with pytest.warns(RuntimeWarning, match=r"'x0' \(20 distinct values in 20 rows\), 'x1'") as caught:
        enc = InputEncoder().fit(X)
    assert len(caught) == 1 and caught[0].filename == __file__ and "x2" not in str(caught[0].message)
    assert enc.cat_idx_ == [0, 1, 2] and enc.transform(X)[:, 0].tolist() == list(range(20))
    encoded(objects(names[:10] * 2))  # half of the values are distinct: no warning
    encoded(objects(names[:9]))  # a small table: no warning


def test_cells_that_are_no_values_are_refused():
    with pytest.raises(ValueError, match="column 'x0' holds values that are neither"):
        InputEncoder().fit(objects([[1], [2]], ["a", "b"]))


# --- the columns of transform ---

def test_another_number_of_columns_is_refused():
    for X in (np.ones((3, 3)), objects("ab", "cd", "ef")):
        enc = InputEncoder().fit(X)
        with pytest.raises(ValueError, match=r"X must be \(rows, 3\) like the fitted context, got shape \(4, 2\)"):
            enc.transform(np.ones((4, 2)))


@pytest.mark.parametrize("text", [False, True])
def test_other_column_names_are_refused(pd, text):
    X = pd.DataFrame({"a": ["x", "y"] if text else [0, 1], "b": [1, 2], "c": [3, 4]})
    enc = InputEncoder().fit(X)
    for query, match in ((X[["a", "b"]], "missing: 'c'$"), (X.assign(d=1), "not in fit: 'd'$"),
                         (X.rename(columns={"b": "B"}), "missing: 'b'; not in fit: 'B'"),
                         (X[["a", "c", "b"]], "another order, from position 1 on: 'c', in fit 'b'")):
        with pytest.raises(ValueError, match=match):
            enc.transform(query)
    assert same(enc.transform(X.to_numpy()), enc.transform(X))  # without names the number of columns counts


def test_shapes_and_an_unfitted_encoder():
    for X in (np.ones(3), np.ones((0, 2)), np.ones((2, 0)), np.array(["a", "b"])):
        with pytest.raises(ValueError, match=r"X must be \(rows, features\)"):
            InputEncoder().fit(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        InputEncoder().transform(np.ones((2, 2)))
    assert InputEncoder().fit(objects("ab", [1, 2])).transform(objects([], [])).shape == (0, 2)


# --- the encoder ---

def test_a_pickled_encoder_gives_the_same_numbers(pd):
    X = pd.DataFrame({"t": pd.to_datetime(["2024-01-01 10:00", None]).tz_localize("Asia/Tokyo"),
                      "c": pd.Categorical(pd.to_datetime(["2024-01-01", "2023-01-01"])), "s": ["b", "a"], "v": [1, 2]})
    enc, out = encoded(X)
    payload = pickle.dumps(enc)
    assert b"pandas" not in payload and payload == pickle.dumps(InputEncoder().fit(X))
    copy = pickle.loads(payload)
    assert copy.transform(X).tobytes() == out.tobytes() and copy.cat_idx_ == enc.cat_idx_ == [6, 7]


def test_without_pandas():
    script = """
import sys
sys.modules["pandas"] = None  # import pandas raises ImportError
import numpy as np
from tabvd.inputs import InputEncoder
X = np.array([[1.0, 2.0], [np.nan, 4.0]])
enc = InputEncoder().fit(X, [1])
assert enc.passthrough_ and enc.cat_idx_ == [1]
assert enc.transform(X).tobytes() == X.astype(np.float32).tobytes()
mixed = np.array([["b", 1, "2024-01-01"], ["a", None, "2024-01-02"]], dtype=object)
assert InputEncoder().fit(mixed).transform(mixed).shape == (2, 7)
print("done")
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "done"


# --- in the estimators and the fine-tuning wrappers ---

def mixed(n: int = 60, seed: int = 0):
    """(a table of a number, a text, a date and a code column, with missing cells; classification labels; targets)."""
    rng = np.random.default_rng(seed)
    number = rng.normal(size=n)
    colour = rng.choice(["red", "green", "blue"], size=n).astype(object)
    colour[3] = None
    day = [f"2024-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)]
    code = rng.integers(0, 4, size=n).astype(float)
    code[5] = NAN
    labels = np.where(number > 0.3, "high", np.where(number < -0.3, "low", "mid"))
    return objects(number, colour, day, code), labels, 10.0 + 3.0 * number


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("recipe", [None, "tabvd"])
def test_estimators_take_mixed_tables(arch_file, task, recipe):
    """The estimator predicts what it predicts on the encoded table with the encoder's categorical columns."""
    import tabvd

    X, labels, targets = mixed()
    y = labels if task == "classification" else targets
    cls = tabvd.TabVDClassifier if task == "classification" else tabvd.TabVDRegressor
    settings = dict(device="cpu", recipe=recipe, num_estimators=3 if recipe else None)
    est = cls(tabvd.load_network(arch_file, task), **settings).fit(X[:45], y[:45], cat_idx=[3])
    encoder = InputEncoder().fit(X[:45], [3])
    assert encoder.cat_idx_ == [1, 7] and encoder.feature_names_out_[2:7] == [
        "x2__days", "x2__year", "x2__month", "x2__day", "x2__weekday"]
    assert (est.n_features_in_, est.n_features_, est.inputs_.cat_idx_) == (4, 8, [1, 7])
    plain = cls(tabvd.load_network(arch_file, task), **settings).fit(encoder.transform(X[:45]), y[:45], cat_idx=[1, 7])
    assert plain.inputs_.passthrough_ and (plain.n_features_in_, plain.n_features_) == (8, 8)
    assert np.array_equal(est.predict(X[45:]), plain.predict(encoder.transform(X[45:])))
    clone = pickle.loads(pickle.dumps(est))
    assert np.array_equal(clone.predict(X[45:]), est.predict(X[45:]))
    with pytest.raises(ValueError, match="X must be \\(rows, 4\\) like the fitted context"):
        est.predict(X[45:, :3])
    with pytest.raises(ValueError, match="column 'x0' was read as numeric in fit"):
        est.predict(X[45:, [1, 1, 2, 3]])


def test_estimators_take_frames(arch_file, pd):
    import tabvd

    X, labels, _ = mixed()
    frame = pd.DataFrame({"number": X[:, 0].astype(float), "colour": pd.Categorical(X[:, 1]),
                          "day": pd.to_datetime(X[:, 2]), "code": X[:, 3].astype(float)})
    clf = tabvd.TabVDClassifier(tabvd.load_network(arch_file, "classification"), device="cpu")
    clf.fit(frame.iloc[:45], labels[:45], cat_idx=["code"])
    assert clf.inputs_.feature_names_in_ == ["number", "colour", "day", "code"] and clf.inputs_.cat_idx_ == [1, 7]
    by_position = tabvd.TabVDClassifier(tabvd.load_network(arch_file, "classification"), device="cpu")
    by_position.fit(X[:45], labels[:45], cat_idx=[3])
    assert np.array_equal(clf.predict_proba(frame.iloc[45:]), by_position.predict_proba(X[45:]))
    with pytest.raises(ValueError, match="X must have the columns of the fitted context"):
        clf.predict(frame.iloc[45:][["colour", "number", "day", "code"]])


def test_a_table_of_numbers_is_not_copied_twice_or_changed(arch_file):
    import tabvd

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)).astype(np.float32)
    X[0, 0], X[1, 1] = np.inf, -np.inf
    before = X.copy()
    reg = tabvd.TabVDRegressor(tabvd.load_network(arch_file, "regression"), device="cpu").fit(X, X[:, 2])
    reg.predict(X)
    assert np.array_equal(X, before) and reg.inputs_.passthrough_
    assert np.isnan(reg.X_context_[0, 0]) and np.isnan(reg.X_context_[1, 1])  # infinite cells are missing


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_fine_tuning_takes_mixed_tables(tiny_file, task, tmp_path):
    from tabvd.finetuning import FinetunedTabVDClassifier, FinetunedTabVDRegressor

    X, labels, targets = mixed(n=120)
    y = labels if task == "classification" else targets
    cls = FinetunedTabVDClassifier if task == "classification" else FinetunedTabVDRegressor
    ft = cls(tiny_file, device="cpu", recipe=None, epochs=1, learning_rate=1e-3)
    ft.fit(X[:90], y[:90], cat_idx=[3], X_val=X[90:110], y_val=y[90:110])
    assert (ft.estimator_.n_features_in_, ft.estimator_.n_features_) == (4, 8)
    assert len(ft.predict(X[110:])) == 10
    with pytest.raises(ValueError, match="X_val: X must be \\(rows, 4\\)"):
        cls(tiny_file, device="cpu", recipe=None, epochs=1).fit(X[:90], y[:90], X_val=X[90:110, :2], y_val=y[90:110])
