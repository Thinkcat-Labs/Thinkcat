"""Standalone vectorized tabular feature cleaning, categorical encoding, numerical transforms, and SVD views."""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder

CatMode = Literal["common_rand", "val", "freq"]
NumSlot = Literal["identity", "power", "robust", "asinh"]

_YJ_STEPS = 44
_INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0


def as_dataframe(X: Any, columns: list[str] | None = None) -> pd.DataFrame:
    """Convert a DataFrame or 2D array-like input into a clean pandas DataFrame."""
    if isinstance(X, pd.DataFrame):
        df = X.reset_index(drop=True).copy()
        if columns is not None:
            if set(df.columns) == set(columns) and len(df.columns) == len(columns):
                df = df[columns].copy()
            elif df.shape[1] != len(columns):
                raise ValueError(f"Expected {len(columns)} features, got {df.shape[1]}")
            else:
                df.columns = list(columns)
        return df
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D tabular input, got shape {arr.shape}")
    if columns is not None:
        if arr.shape[1] != len(columns):
            raise ValueError(f"Expected {len(columns)} features, got {arr.shape[1]}")
        cols = list(columns)
    else:
        cols = [f"f_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def clean_table(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize duplicate names, object numeric/string columns, and unsigned integers."""
    seen: dict[str, int] = {}
    cols: list[str] = []
    for raw_c in df.columns:
        c = str(raw_c)
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 0
            cols.append(c)
    needs_index_reset = not (
        isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1
    )
    out = df.reset_index(drop=True) if needs_index_reset else df.copy(deep=False)
    out.columns = cols

    dtypes = out.dtypes
    for idx_c, c in enumerate(cols):
        dt = dtypes.iloc[idx_c]
        if is_object_dtype(dt):
            inferred = infer_dtype(out[c], skipna=True)
            if inferred in ("floating", "integer", "mixed-integer-float", "decimal", "empty"):
                out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float64)
            else:
                vals = out[c].where(out[c].notna(), None)
                out[c] = pd.Series([None if v is None else str(v) for v in vals], dtype="string")
        elif getattr(dt, "kind", "") == "u" and getattr(dt, "itemsize", 0) > 1:
            fits = dt.itemsize < 8 or (
                len(out[c]) == 0 or int(out[c].max()) <= np.iinfo(np.int64).max
            )
            out[c] = out[c].astype("int64" if fits else "float64")
    return out


_PURE_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_DATE_SEP_OR_MONTH_RE = re.compile(
    r"(?:[-/:T]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)",
    re.I,
)
_ID_NAME_RE = re.compile(
    r"^(?:id|row_?id|record_?id|sample_?id|obs_?id|uid|uuid|guid|pk|index|idx|unnamed:\s*0|unnamed_0)$",
    re.I,
)


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse a datetime64 or string series into naive UTC-normalized timestamps (invalid -> NaT)."""
    if is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is not None:
            return series.dt.tz_convert("UTC").dt.tz_localize(None)
        return series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            dt = pd.to_datetime(series, errors="coerce", format="mixed")
        except TypeError:
            dt = pd.to_datetime(series, errors="coerce")
        if is_datetime64_any_dtype(dt) and getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        elif not is_datetime64_any_dtype(dt):
            # Mixed timezone offsets can produce object dtype; normalize via utc=True
            dt = pd.to_datetime(series, errors="coerce", utc=True)
            if is_datetime64_any_dtype(dt) and getattr(dt.dt, "tz", None) is not None:
                dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    return dt


def _detect_datetime_series(series: pd.Series) -> tuple[bool, pd.Series | None]:
    """Conservatively detect native datetime64 or unambiguous datetime string columns."""
    if is_datetime64_any_dtype(series):
        return True, _parse_datetime_series(series)
    if is_bool_dtype(series) or is_numeric_dtype(series):
        return False, None
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.dtype.categories
        if is_datetime64_any_dtype(cats):
            return True, _parse_datetime_series(series.astype("object"))
        if is_numeric_dtype(cats) or is_bool_dtype(cats):
            return False, None
    elif not (is_string_dtype(series) or is_object_dtype(series)):
        return False, None

    valid = series.dropna()
    if len(valid) < 2:
        return False, None

    sample = valid.iloc[:256].astype(str).str.strip()
    sample = sample[sample != ""]
    if len(sample) < 2:
        return False, None

    # Fast pre-filter: reject pure numbers and non-date strings before calling pd.to_datetime
    n_s = len(sample)
    n_num = int(sample.str.match(_PURE_NUM_RE).sum())
    if n_num > 0.2 * n_s:
        return False, None

    lengths = sample.str.len()
    has_sep = sample.str.contains(_DATE_SEP_OR_MONTH_RE, regex=True)
    n_digits = sample.str.count(r"\d")
    date_like = (lengths >= 6) & (lengths <= 40) & has_sep & (n_digits >= 4)
    if float(date_like.mean()) < 0.90:
        return False, None

    dt_sample = _parse_datetime_series(sample)
    if not is_datetime64_any_dtype(dt_sample):
        return False, None
    if float(dt_sample.notna().mean()) < 0.90:
        return False, None
    years = dt_sample.dropna().dt.year
    if len(years) < 2 or int(years.min()) < 1678 or int(years.max()) > 2261:
        return False, None

    dt_full = _parse_datetime_series(series)
    if not is_datetime64_any_dtype(dt_full):
        return False, None
    valid_full = dt_full.dropna()
    if len(valid_full) < 2 or (len(valid_full) / max(1, len(valid))) < 0.80:
        return False, None
    if int(valid_full.dt.year.min()) < 1678 or int(valid_full.dt.year.max()) > 2261:
        return False, None
    return True, dt_full


def _extract_datetime_components(dt: pd.Series) -> dict[str, np.ndarray]:
    """Extract raw continuous and periodic datetime components (NaT -> NaN)."""
    epoch = pd.Timestamp("1970-01-01")
    total_sec = ((dt - epoch) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64, copy=False)
    year = dt.dt.year.to_numpy(dtype=np.float64, copy=False)
    month = dt.dt.month.to_numpy(dtype=np.float64, copy=False)
    day = dt.dt.day.to_numpy(dtype=np.float64, copy=False)
    weekday = dt.dt.dayofweek.to_numpy(dtype=np.float64, copy=False)
    tod = (
        dt.dt.hour.to_numpy(dtype=np.float64, copy=False)
        + dt.dt.minute.to_numpy(dtype=np.float64, copy=False) / 60.0
        + dt.dt.second.to_numpy(dtype=np.float64, copy=False) / 3600.0
    )
    return {
        "total_seconds": total_sec,
        "year": year,
        "month": month,
        "day": day,
        "weekday": weekday,
        "tod": tod,
    }


def _finite_nunique(arr: np.ndarray) -> int:
    fin = arr[np.isfinite(arr)]
    return int(np.unique(fin).size) if fin.size > 0 else 0


def _is_id_column(name: str, series: pd.Series) -> bool:
    """Conservatively identify pure row-identifier columns (requires zero nulls and 100% uniqueness)."""
    n_rows = len(series)
    if n_rows < 20 or is_bool_dtype(series) or is_datetime64_any_dtype(series):
        return False
    if int(series.isna().sum()) > 0:
        return False
    if int(series.nunique(dropna=False)) != n_rows:
        return False

    cname = str(name).strip()
    is_int_like = is_integer_dtype(series)
    vals: np.ndarray | None = None
    if is_int_like:
        vals = series.to_numpy(dtype=np.float64, copy=False)
    elif is_numeric_dtype(series):
        raw = series.to_numpy(dtype=np.float64, copy=False)
        if np.isfinite(raw).all() and np.all(raw == np.floor(raw)):
            is_int_like = True
            vals = raw

    if _ID_NAME_RE.match(cname):
        return True
    if cname.lower().endswith("_id") and (is_int_like or is_string_dtype(series) or is_object_dtype(series)):
        return True
    if is_int_like and vals is not None:
        diffs = np.diff(vals)
        if bool(np.all(diffs > 0)) or bool(np.all(diffs < 0)):
            return True
    return False


@dataclass(frozen=True)
class _DatetimeColumnSpec:
    column: str
    features: tuple[str, ...]  # subset of ("total_seconds", "year", "month", "day", "weekday", "tod")


@dataclass(frozen=True)
class TablePreprocessor:
    """Train-fitted datetime feature expander (skrub circular style) and optional ID column filter."""

    datetime_specs: dict[str, _DatetimeColumnSpec]
    dropped_id_cols: frozenset[str]

    @property
    def is_noop(self) -> bool:
        return not self.datetime_specs and not self.dropped_id_cols

    def transform(
        self,
        df: pd.DataFrame,
        categorical_indices: list[int] | tuple[int, ...] | None = None,
    ) -> tuple[pd.DataFrame, list[int] | None]:
        if self.is_noop:
            cat_out = list(categorical_indices) if categorical_indices is not None else None
            return df, cat_out

        cat_in = set(categorical_indices) if categorical_indices is not None else None
        out_cols: dict[str, Any] = {}
        new_cat_indices: list[int] = []
        used_names: set[str] = set()

        def _unique_name(base: str) -> str:
            if base not in used_names:
                used_names.add(base)
                return base
            k = 1
            while f"{base}__{k}" in used_names:
                k += 1
            cand = f"{base}__{k}"
            used_names.add(cand)
            return cand

        out_pos = 0
        for orig_idx, col in enumerate(df.columns):
            if col in self.dropped_id_cols:
                continue
            spec = self.datetime_specs.get(col)
            if spec is not None:
                dt = _parse_datetime_series(df[col])
                comp = _extract_datetime_components(dt)
                for feat in spec.features:
                    if feat == "total_seconds":
                        out_cols[_unique_name(f"{col}__total_seconds")] = comp["total_seconds"]
                        out_pos += 1
                    elif feat == "year":
                        out_cols[_unique_name(f"{col}__year")] = comp["year"]
                        out_pos += 1
                    elif feat == "month":
                        angle = 2.0 * math.pi * (comp["month"] - 1.0) / 12.0
                        out_cols[_unique_name(f"{col}__month_sin")] = np.sin(angle)
                        out_cols[_unique_name(f"{col}__month_cos")] = np.cos(angle)
                        out_pos += 2
                    elif feat == "day":
                        angle = 2.0 * math.pi * (comp["day"] - 1.0) / 31.0
                        out_cols[_unique_name(f"{col}__day_sin")] = np.sin(angle)
                        out_cols[_unique_name(f"{col}__day_cos")] = np.cos(angle)
                        out_pos += 2
                    elif feat == "weekday":
                        angle = 2.0 * math.pi * comp["weekday"] / 7.0
                        out_cols[_unique_name(f"{col}__weekday_sin")] = np.sin(angle)
                        out_cols[_unique_name(f"{col}__weekday_cos")] = np.cos(angle)
                        out_pos += 2
                    elif feat == "tod":
                        angle = 2.0 * math.pi * comp["tod"] / 24.0
                        out_cols[_unique_name(f"{col}__tod_sin")] = np.sin(angle)
                        out_cols[_unique_name(f"{col}__tod_cos")] = np.cos(angle)
                        out_pos += 2
            else:
                out_cols[_unique_name(str(col))] = df[col].reset_index(drop=True)
                if cat_in is not None and orig_idx in cat_in:
                    new_cat_indices.append(out_pos)
                out_pos += 1

        out_df = pd.DataFrame(out_cols)
        return out_df, (new_cat_indices if cat_in is not None else None)


def fit_table_preprocessor(
    df: pd.DataFrame,
    *,
    parse_datetime: bool = True,
    drop_id_columns: bool = False,
    categorical_indices: list[int] | tuple[int, ...] | None = None,
) -> TablePreprocessor:
    """Fit datetime expansion (skrub circular style) and optional ID column filter on train data."""
    if not parse_datetime and not drop_id_columns:
        return TablePreprocessor(datetime_specs={}, dropped_id_cols=frozenset())

    cat_in = set(categorical_indices) if categorical_indices is not None else set()
    dt_specs: dict[str, _DatetimeColumnSpec] = {}
    if parse_datetime:
        for idx, col in enumerate(df.columns):
            if idx in cat_in:
                continue
            is_dt, dt_series = _detect_datetime_series(df[col])
            if not is_dt or dt_series is None:
                continue
            comp = _extract_datetime_components(dt_series)
            feats: list[str] = ["total_seconds"]
            if _finite_nunique(comp["year"]) > 1:
                feats.append("year")
            if _finite_nunique(comp["month"]) > 1:
                feats.append("month")
            if _finite_nunique(comp["day"]) > 1:
                feats.append("day")
            if _finite_nunique(comp["weekday"]) > 1:
                feats.append("weekday")
            if _finite_nunique(comp["tod"]) > 1:
                feats.append("tod")
            dt_specs[col] = _DatetimeColumnSpec(column=col, features=tuple(feats))

    dropped: set[str] = set()
    if drop_id_columns and df.shape[1] >= 2:
        for idx, col in enumerate(df.columns):
            if idx in cat_in or col in dt_specs:
                continue
            if _is_id_column(col, df[col]):
                dropped.add(col)
        # Never drop every column in the table
        if len(dropped) >= df.shape[1] and not dt_specs:
            dropped.clear()

    return TablePreprocessor(datetime_specs=dt_specs, dropped_id_cols=frozenset(dropped))


def infer_column_types(
    df: pd.DataFrame,
    categorical_indices: list[int] | tuple[int, ...] | None = None,
    *,
    numeric_low_card_threshold: int = 3,
    numeric_low_card_min_rows: int = 151,
) -> tuple[list[str], list[str]]:
    """Split columns into numerical and categorical lists.

    Numeric columns with ``2..numeric_low_card_threshold`` distinct values
    (including nulls) are treated as categorical when ``len(df) >= numeric_low_card_min_rows``
    (default 151, i.e. strictly ``n_rows > 150`` to avoid misclassifying coarse numeric
    measurements as categorical on small ``<= 150``-row tables) and ``categorical_indices``
    is not explicitly specified.
    """
    cat_idx_set = set(categorical_indices) if categorical_indices is not None else None
    n_rows = len(df)
    allow_low_card_num = (
        cat_idx_set is None
        and numeric_low_card_threshold >= 2
        and n_rows >= numeric_low_card_min_rows
    )
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for i, c in enumerate(df.columns):
        s = df[c]
        if cat_idx_set is not None and i in cat_idx_set:
            cat_cols.append(c)
        elif is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            cat_cols.append(c)
        elif is_numeric_dtype(s):
            if allow_low_card_num:
                if n_rows > 1024 and numeric_low_card_threshold < 1024:
                    if int(s.iloc[:1024].nunique(dropna=False)) > numeric_low_card_threshold:
                        num_cols.append(c)
                        continue
                nu = int(s.nunique(dropna=False))
                if 2 <= nu <= numeric_low_card_threshold:
                    cat_cols.append(c)
                else:
                    num_cols.append(c)
            else:
                num_cols.append(c)
        else:
            cat_cols.append(c)
    return num_cols, cat_cols


@dataclass
class _FittedCategoryEncoder:
    ordered_cats: np.ndarray | list[str]
    code_lut: np.ndarray  # [k] int64 mapping aligned index -> final code
    log_count_lut: np.ndarray | None  # [k] float64 mapping aligned index -> log1p(count)
    missing_log_count: float
    add_count: bool
    is_numeric_origin: bool
    n_categories: int
    n_common: int
    n_total_rows: int


def _fit_base_category_column(
    series: pd.Series,
    cat_mode: CatMode,
    *,
    min_count_common: int = 10,
    min_cardinality_count_feat: int = 50,
) -> _FittedCategoryEncoder:
    """Fit aligned base category vocabulary & counts (deterministic before optional shuffling)."""
    is_cat_num = (
        isinstance(series.dtype, pd.CategoricalDtype)
        and is_numeric_dtype(series.dtype.categories)
        and not is_bool_dtype(series.dtype.categories)
    )
    is_num = (is_numeric_dtype(series) and not is_bool_dtype(series)) or is_cat_num
    n_total = len(series)

    if is_num:
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
        valid_mask = np.isfinite(arr)
        n_missing = int((~valid_mask).sum())
        valid_vals = arr[valid_mask]
        if valid_vals.size == 0:
            return _FittedCategoryEncoder(
                ordered_cats=np.empty(0, dtype=np.float64),
                code_lut=np.empty(0, dtype=np.int64),
                log_count_lut=None,
                missing_log_count=math.log1p(float(n_missing)),
                add_count=False,
                is_numeric_origin=True,
                n_categories=0,
                n_common=0,
                n_total_rows=n_total,
            )
        uniq, cnts = np.unique(valid_vals, return_counts=True)
        if cat_mode == "freq":
            order = np.argsort(-cnts, kind="mergesort")
            ordered_cats: np.ndarray | list[str] = uniq[order].astype(np.float64)
            ordered_cnts = cnts[order]
        else:
            ordered_cats = uniq.astype(np.float64)
            ordered_cnts = cnts
    else:
        s = series.astype("string")
        valid = s.dropna()
        n_missing = int(n_total - len(valid))
        if len(valid) == 0:
            return _FittedCategoryEncoder(
                ordered_cats=[],
                code_lut=np.empty(0, dtype=np.int64),
                log_count_lut=None,
                missing_log_count=math.log1p(float(n_missing)),
                add_count=False,
                is_numeric_origin=False,
                n_categories=0,
                n_common=0,
                n_total_rows=n_total,
            )
        vc = valid.value_counts(dropna=True)
        if cat_mode == "freq":
            ordered_cats = [str(x) for x in vc.index.tolist()]
            ordered_cnts = vc.to_numpy(dtype=np.int64)
        else:
            ordered_cats = sorted(str(x) for x in vc.index.tolist())
            vc_map = {str(k): int(v) for k, v in vc.items()}
            ordered_cnts = np.array([vc_map[k] for k in ordered_cats], dtype=np.int64)

    k = len(ordered_cats)
    n_common = int((ordered_cnts >= min_count_common).sum())
    add_count = k > min_cardinality_count_feat
    log_count_lut = np.log1p(ordered_cnts.astype(np.float64)) if add_count else None
    return _FittedCategoryEncoder(
        ordered_cats=ordered_cats,
        code_lut=np.arange(k, dtype=np.int64),
        log_count_lut=log_count_lut,
        missing_log_count=math.log1p(float(n_missing)),
        add_count=add_count,
        is_numeric_origin=is_num,
        n_categories=k,
        n_common=n_common,
        n_total_rows=n_total,
    )


def _with_code_lut(enc: _FittedCategoryEncoder, code_lut: np.ndarray) -> _FittedCategoryEncoder:
    return _FittedCategoryEncoder(
        ordered_cats=enc.ordered_cats,
        code_lut=code_lut.astype(np.int64, copy=False),
        log_count_lut=enc.log_count_lut,
        missing_log_count=enc.missing_log_count,
        add_count=enc.add_count,
        is_numeric_origin=enc.is_numeric_origin,
        n_categories=enc.n_categories,
        n_common=enc.n_common,
        n_total_rows=enc.n_total_rows,
    )


def _apply_category_column(
    series: pd.Series,
    enc: _FittedCategoryEncoder,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Vectorized C-speed category lookup: missing and unseen map to finite code -1.0."""
    n = len(series)
    if enc.n_categories == 0:
        arr = np.full(n, -1.0, dtype=np.float64)
        cnt = np.full(n, enc.missing_log_count, dtype=np.float64) if enc.add_count else None
        return arr, cnt

    if enc.is_numeric_origin:
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
        cats = enc.ordered_cats
        assert isinstance(cats, np.ndarray)
        # If sorted ascending (val / common_rand), use O(N log K) searchsorted; else use pandas Categorical
        if cats.size <= 1 or bool(np.all(cats[:-1] <= cats[1:])):
            fin = np.isfinite(vals)
            idx = np.full(n, -1, dtype=np.int64)
            if fin.any():
                fv = vals[fin]
                pos = np.searchsorted(cats, fv)
                in_bounds = pos < cats.size
                matched = np.zeros_like(in_bounds)
                matched[in_bounds] = cats[pos[in_bounds]] == fv[in_bounds]
                out_idx = np.full(fv.size, -1, dtype=np.int64)
                out_idx[matched] = pos[matched]
                idx[fin] = out_idx
        else:
            idx = pd.Categorical(vals, categories=cats).codes.astype(np.int64, copy=False)
    else:
        s = series.astype("string")
        idx = pd.Categorical(s, categories=enc.ordered_cats).codes.astype(np.int64, copy=False)

    valid = idx >= 0
    arr = np.full(n, -1.0, dtype=np.float64)
    if valid.any():
        arr[valid] = enc.code_lut[idx[valid]].astype(np.float64)

    cnt_arr: np.ndarray | None = None
    if enc.add_count and enc.log_count_lut is not None:
        cnt_arr = np.full(n, enc.missing_log_count, dtype=np.float64)
        if valid.any():
            cnt_arr[valid] = enc.log_count_lut[idx[valid]]
    return arr, cnt_arr


def _standardize_fit(x: np.ndarray, eps: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-column population mean and std (ddof=0); add ``eps`` when ``eps > 0``."""
    valid = np.isfinite(x)
    cnt = valid.sum(axis=0)
    safe_cnt = np.maximum(cnt, 1)
    mean = np.where(valid, x, 0.0).sum(axis=0) / safe_cnt
    mean = np.where(cnt > 0, mean, 0.0)
    diff = np.where(valid, x - mean[None, :], 0.0)
    var = (diff * diff).sum(axis=0) / safe_cnt
    var = np.where(cnt > 0, var, 0.0)
    std = np.sqrt(var)
    if eps == 0.0:
        finfo_eps = np.finfo(np.float64).eps
        const = (cnt <= 1) | (var <= (10.0 * finfo_eps * np.maximum(np.abs(mean), 1.0)) ** 2)
        scale = np.where(const, 1.0, std)
    else:
        scale = std + eps
    return mean, scale


def _yj_transform_2d(
    x: np.ndarray,
    lambdas: np.ndarray,
    *,
    finite_mask: np.ndarray | None = None,
    mag_log: np.ndarray | None = None,
    positive: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized overflow-safe Yeo-Johnson transform on 2D float64 matrix ``[N, C]``."""
    finfo = np.finfo(np.float64)
    eps = finfo.eps
    log_max = math.log(finfo.max)
    if finite_mask is None:
        finite_mask = np.isfinite(x)
    safe_x = np.where(finite_mask, x, 0.0)
    if positive is None:
        positive = safe_x >= 0.0
    if mag_log is None:
        mag_log = np.log1p(np.abs(safe_x))

    lam = lambdas[None, :]
    exp = np.where(positive, lam, 2.0 - lam)
    zero_exp = np.abs(exp) < eps
    safe_exp = np.where(zero_exp, 1.0, exp)
    scaled = safe_exp * mag_log
    power = np.expm1(np.minimum(scaled, log_max)) / safe_exp
    power = np.where(scaled > log_max, np.inf, power)
    out = np.where(zero_exp, mag_log, power)
    out = np.copysign(out, safe_x)
    return np.where(finite_mask, out, np.nan)


def _fit_yeo_johnson_lambdas_2d(
    x: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    """Vectorized 2D golden-section MLE for Yeo-Johnson lambdas across all columns in float64."""
    n_rows, n_cols = x.shape
    if n_cols == 0:
        return np.empty(0, dtype=np.float64)

    if device is not None and device.type == "cuda" and n_rows * n_cols >= 65_536:
        try:
            return _fit_yeo_johnson_lambdas_2d_torch(x, device)
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    finfo = np.finfo(np.float64)
    finite = np.isfinite(x)
    cnt = finite.sum(axis=0)
    safe_cnt = np.maximum(cnt, 1).astype(np.float64)
    safe_x = np.where(finite, x, 0.0)
    mu = safe_x.sum(axis=0) / safe_cnt
    diff = np.where(finite, x - mu[None, :], 0.0)
    var = (diff * diff).sum(axis=0) / safe_cnt
    const = (cnt < 2) | (var <= (10.0 * finfo.eps * np.maximum(np.abs(mu), 1.0)) ** 2)

    abs_x = np.abs(safe_x)
    max_abs = abs_x.max(axis=0)
    zero_col = max_abs == 0.0
    log1p_max_x = np.where(zero_col, 1.0, np.log1p(20.0 * max_abs))
    log_eps = math.log(finfo.eps)
    log_tiny = (math.log(finfo.tiny) - log_eps) / 2.0
    log_max = (math.log(finfo.max) + log_eps) / 2.0
    pos_lo = log_tiny / log1p_max_x
    pos_hi = log_max / log1p_max_x

    neg = finite & (x < 0.0)
    any_neg = neg.any(axis=0)
    all_neg = (neg | ~finite).all(axis=0)

    mixed_lo = np.maximum(2.0 - pos_hi, pos_lo)
    mixed_hi = np.minimum(2.0 - mixed_lo, pos_hi)
    left = np.where(any_neg, mixed_lo, pos_lo)
    right = np.where(any_neg, mixed_hi, pos_hi)
    left = np.where(all_neg, 2.0 - pos_hi, left)
    right = np.where(all_neg, 2.0 - pos_lo, right)
    skip = const | zero_col
    left = np.where(skip, 1.0, left)
    right = np.where(skip, 1.0, right)

    mag_log = np.log1p(abs_x)
    positive = safe_x >= 0.0
    log_jac = np.where(finite, np.copysign(mag_log, safe_x), 0.0).sum(axis=0)

    def _ll(lam_vec: np.ndarray) -> np.ndarray:
        t = _yj_transform_2d(safe_x, lam_vec, finite_mask=finite, mag_log=mag_log, positive=positive)
        t_safe = np.where(finite, t, 0.0)
        m = t_safe.sum(axis=0) / safe_cnt
        d = np.where(finite, t_safe - m[None, :], 0.0)
        v = (d * d).sum(axis=0) / safe_cnt
        ok = np.isfinite(v) & (v >= finfo.tiny)
        v_safe = np.where(ok, v, 1.0)
        ll = -0.5 * safe_cnt * np.log(v_safe) + (lam_vec - 1.0) * log_jac
        return np.where(ok, ll, -np.inf)

    span = (right - left) * _INV_PHI
    c = right - span
    d = left + span
    fc = _ll(c)
    fd = _ll(d)
    for _ in range(_YJ_STEPS):
        choose_right = fc < fd
        left = np.where(choose_right, c, left)
        right = np.where(choose_right, right, d)
        span = (right - left) * _INV_PHI
        c_next = np.where(choose_right, d, right - span)
        d_next = np.where(choose_right, left + span, c)
        new_pt = np.where(choose_right, d_next, c_next)
        new_sc = _ll(new_pt)
        fc_new = np.where(choose_right, fd, new_sc)
        fd_new = np.where(choose_right, new_sc, fc)
        c, d, fc, fd = c_next, d_next, fc_new, fd_new

    lambdas = 0.5 * (left + right)
    return np.where(skip | ~np.isfinite(lambdas), 1.0, lambdas)


@torch.no_grad()
def _fit_yeo_johnson_lambdas_2d_torch(x_np: np.ndarray, device: torch.device) -> np.ndarray:
    """GPU-accelerated float64 golden-section MLE for Yeo-Johnson lambdas (exact match to CPU)."""
    finfo = torch.finfo(torch.float64)
    eps = finfo.eps
    tiny = finfo.tiny
    log_eps = math.log(eps)
    log_tiny = (math.log(tiny) - log_eps) / 2.0
    log_max_bnd = (math.log(finfo.max) + log_eps) / 2.0
    log_max_exp = math.log(finfo.max)

    x = torch.as_tensor(x_np, dtype=torch.float64, device=device)
    finite = torch.isfinite(x)
    cnt = finite.sum(dim=0)
    safe_cnt = cnt.clamp(min=1).to(torch.float64)
    safe_x = torch.where(finite, x, torch.zeros((), dtype=torch.float64, device=device))
    mu = safe_x.sum(dim=0) / safe_cnt
    diff = torch.where(finite, safe_x - mu.unsqueeze(0), torch.zeros((), dtype=torch.float64, device=device))
    var = (diff * diff).sum(dim=0) / safe_cnt
    const = (cnt < 2) | (var <= (10.0 * eps * mu.abs().clamp(min=1.0)).square())

    abs_x = safe_x.abs()
    max_abs = abs_x.amax(dim=0)
    zero_col = max_abs == 0.0
    log1p_max_x = torch.where(zero_col, torch.ones_like(max_abs), torch.log1p(20.0 * max_abs))
    pos_lo = log_tiny / log1p_max_x
    pos_hi = log_max_bnd / log1p_max_x

    neg = finite & (safe_x < 0.0)
    any_neg = neg.any(dim=0)
    all_neg = (neg | ~finite).all(dim=0)

    mixed_lo = torch.maximum(2.0 - pos_hi, pos_lo)
    mixed_hi = torch.minimum(2.0 - mixed_lo, pos_hi)
    left = torch.where(any_neg, mixed_lo, pos_lo)
    right = torch.where(any_neg, mixed_hi, pos_hi)
    left = torch.where(all_neg, 2.0 - pos_hi, left)
    right = torch.where(all_neg, 2.0 - pos_lo, right)
    skip = const | zero_col
    left = torch.where(skip, torch.ones_like(left), left)
    right = torch.where(skip, torch.ones_like(right), right)

    mag_log = torch.log1p(abs_x)
    positive = safe_x >= 0.0
    log_jac = torch.where(finite, torch.copysign(mag_log, safe_x), torch.zeros((), dtype=torch.float64, device=device)).sum(dim=0)
    zeros = torch.zeros((), dtype=torch.float64, device=device)
    ones = torch.ones((), dtype=torch.float64, device=device)
    inf_val = torch.tensor(float("inf"), dtype=torch.float64, device=device)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float64, device=device)

    def _ll(lam_vec: torch.Tensor) -> torch.Tensor:
        lam = lam_vec.unsqueeze(0)
        exp = torch.where(positive, lam, 2.0 - lam)
        zero_exp = exp.abs() < eps
        safe_exp = torch.where(zero_exp, ones, exp)
        scaled = safe_exp * mag_log
        power = torch.expm1(scaled.clamp(max=log_max_exp)) / safe_exp
        power = torch.where(scaled > log_max_exp, inf_val, power)
        out = torch.where(zero_exp, mag_log, power)
        out = torch.copysign(out, safe_x)
        t_safe = torch.where(finite, out, zeros)
        m = t_safe.sum(dim=0) / safe_cnt
        d = torch.where(finite, t_safe - m.unsqueeze(0), zeros)
        v = (d * d).sum(dim=0) / safe_cnt
        ok = torch.isfinite(v) & (v >= tiny)
        v_safe = torch.where(ok, v, ones)
        ll = -0.5 * safe_cnt * torch.log(v_safe) + (lam_vec - 1.0) * log_jac
        return torch.where(ok, ll, neg_inf)

    span = (right - left) * _INV_PHI
    c = right - span
    d = left + span
    fc = _ll(c)
    fd = _ll(d)
    for _ in range(_YJ_STEPS):
        choose_right = fc < fd
        left = torch.where(choose_right, c, left)
        right = torch.where(choose_right, right, d)
        span = (right - left) * _INV_PHI
        c_next = torch.where(choose_right, d, right - span)
        d_next = torch.where(choose_right, left + span, c)
        new_pt = torch.where(choose_right, d_next, c_next)
        new_sc = _ll(new_pt)
        fc_new = torch.where(choose_right, fd, new_sc)
        fd_new = torch.where(choose_right, new_sc, fc)
        c, d, fc, fd = c_next, d_next, fc_new, fd_new

    lambdas = 0.5 * (left + right)
    lambdas = torch.where(skip | ~torch.isfinite(lambdas), ones, lambdas)
    return lambdas.cpu().numpy()


def _apply_yeo_johnson_2d(x: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    res = _yj_transform_2d(x, lambdas)
    bound = np.finfo(np.float64).max
    # Clamp +/-inf to +/-bound while preserving NaN, matching float64 overflow clamp before ClipSigma.
    return np.clip(res, -bound, bound)


def _fit_clip_sigma_bounds(x: np.ndarray, threshold: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage z-score bounds per column (ddof=1), matching two-pass outlier clipping."""
    finite = np.isfinite(x)
    cnt1 = finite.sum(axis=0)
    safe_cnt1 = np.maximum(cnt1, 1)
    mean1 = np.where(finite, x, 0.0).sum(axis=0) / safe_cnt1
    mean1 = np.where(cnt1 > 0, mean1, 0.0)
    diff1 = np.where(finite, x - mean1[None, :], 0.0)
    var1 = (diff1 * diff1).sum(axis=0) / np.maximum(cnt1 - 1, 1)
    std1 = np.maximum(np.sqrt(var1), 1e-6)

    lo1 = mean1 - threshold * std1
    hi1 = mean1 + threshold * std1
    keep = finite & (x >= lo1[None, :]) & (x <= hi1[None, :])
    cnt2 = keep.sum(axis=0)
    safe_cnt2 = np.maximum(cnt2, 1)
    mean2 = np.where(keep, x, 0.0).sum(axis=0) / safe_cnt2
    diff2 = np.where(keep, x - mean2[None, :], 0.0)
    var2 = (diff2 * diff2).sum(axis=0) / np.maximum(cnt2 - 1, 1)
    std2 = np.maximum(np.sqrt(var2), 1e-6)

    has_kept = cnt2 > 0
    mean = np.where(has_kept, mean2, mean1)
    std = np.where(has_kept, std2, std1)
    return mean - threshold * std, mean + threshold * std


def _apply_clip_sigma_log(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Log-expanded z-score clipping: clamp into [lo - log1p(|x|), hi + log1p(|x|)]."""
    mask = np.isfinite(x)
    if not mask.any():
        return x.copy()
    log_abs = np.log1p(np.abs(np.where(mask, x, 0.0)))
    clipped = np.maximum(lower[None, :] - log_abs, x)
    clipped = np.minimum(upper[None, :] + log_abs, clipped)
    return np.where(mask, clipped, x)


def _extract_raw_matrix(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    cat_encoders: dict[str, _FittedCategoryEncoder],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build raw matrix in canonical pre-shuffle order: [num_cols] + [cat_count_cols] + [cat_cols]."""
    num_arrs: list[np.ndarray] = []
    cnt_arrs: list[np.ndarray] = []
    cat_arrs: list[np.ndarray] = []

    if num_cols:
        num_df = df[num_cols]
        # Fast bulk conversion when all numeric columns are already numeric dtypes
        try:
            mat = num_df.to_numpy(dtype=np.float64, copy=True)
            mat[~np.isfinite(mat)] = np.nan
            num_arrs.append(mat)
        except (ValueError, TypeError):
            for c in num_cols:
                arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                arr[~np.isfinite(arr)] = np.nan
                num_arrs.append(arr[:, None])

    for c in cat_cols:
        enc = cat_encoders[c]
        code_arr, cnt_arr = _apply_category_column(df[c], enc)
        cat_arrs.append(code_arr[:, None])
        if cnt_arr is not None:
            cnt_arrs.append(cnt_arr[:, None])

    parts: list[np.ndarray] = []
    cat_flags: list[np.ndarray] = []
    from_cat_flags: list[np.ndarray] = []

    if num_arrs:
        m_num = np.hstack(num_arrs)
        parts.append(m_num)
        cat_flags.append(np.zeros(m_num.shape[1], dtype=bool))
        from_cat_flags.append(np.zeros(m_num.shape[1], dtype=bool))
    if cnt_arrs:
        m_cnt = np.hstack(cnt_arrs)
        parts.append(m_cnt)
        cat_flags.append(np.zeros(m_cnt.shape[1], dtype=bool))
        from_cat_flags.append(np.ones(m_cnt.shape[1], dtype=bool))
    if cat_arrs:
        m_cat = np.hstack(cat_arrs)
        parts.append(m_cat)
        cat_flags.append(np.ones(m_cat.shape[1], dtype=bool))
        from_cat_flags.append(np.ones(m_cat.shape[1], dtype=bool))

    if not parts:
        return (
            np.zeros((len(df), 1), dtype=np.float64),
            np.array([False], dtype=bool),
            np.array([False], dtype=bool),
        )
    return (
        np.hstack(parts),
        np.concatenate(cat_flags),
        np.concatenate(from_cat_flags),
    )


def _extract_numeric_block_f64(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Extract a list of numeric columns as a finite-or-NaN float64 2D array."""
    if not cols:
        return np.empty((len(df), 0), dtype=np.float64)
    sub = df[cols]
    try:
        mat = sub.to_numpy(dtype=np.float64, copy=True)
        mat[~np.isfinite(mat)] = np.nan
        return mat
    except (ValueError, TypeError):
        out = np.empty((len(df), len(cols)), dtype=np.float64)
        for j, c in enumerate(cols):
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            out[:, j] = arr
        return out


def _scan_raw_schema_and_keep_mask(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    cat_encoders: dict[str, _FittedCategoryEncoder],
    *,
    chunk_cols: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(keep_mask, is_cat_all, from_cat_all)`` in streaming column chunks without full float64 allocation."""
    if not num_cols and not cat_cols:
        return (
            np.array([True], dtype=bool),
            np.array([False], dtype=bool),
            np.array([False], dtype=bool),
        )

    keep_parts: list[np.ndarray] = []
    cat_flags: list[np.ndarray] = []
    from_cat_flags: list[np.ndarray] = []

    if num_cols:
        num_keep = np.empty(len(num_cols), dtype=bool)
        for c0 in range(0, len(num_cols), chunk_cols):
            c1 = min(len(num_cols), c0 + chunk_cols)
            blk = _extract_numeric_block_f64(df, num_cols[c0:c1])
            finite = np.isfinite(blk)
            cnt = finite.sum(axis=0)
            with np.errstate(all="ignore"):
                hi = np.where(finite, blk, -np.inf).max(axis=0)
                lo = np.where(finite, blk, np.inf).min(axis=0)
            num_keep[c0:c1] = (cnt >= 2) & (hi > lo)
        keep_parts.append(num_keep)
        cat_flags.append(np.zeros(len(num_cols), dtype=bool))
        from_cat_flags.append(np.zeros(len(num_cols), dtype=bool))

    cnt_keeps: list[bool] = []
    cat_keeps: list[bool] = []
    for c in cat_cols:
        code_arr, cnt_arr = _apply_category_column(df[c], cat_encoders[c])
        fin_c = np.isfinite(code_arr)
        if int(fin_c.sum()) >= 2:
            vc = code_arr[fin_c]
            cat_keeps.append(bool(vc.max() > vc.min()))
        else:
            cat_keeps.append(False)
        if cnt_arr is not None:
            fin_n = np.isfinite(cnt_arr)
            if int(fin_n.sum()) >= 2:
                vn = cnt_arr[fin_n]
                cnt_keeps.append(bool(vn.max() > vn.min()))
            else:
                cnt_keeps.append(False)

    if cnt_keeps:
        keep_parts.append(np.array(cnt_keeps, dtype=bool))
        cat_flags.append(np.zeros(len(cnt_keeps), dtype=bool))
        from_cat_flags.append(np.ones(len(cnt_keeps), dtype=bool))
    if cat_keeps:
        keep_parts.append(np.array(cat_keeps, dtype=bool))
        cat_flags.append(np.ones(len(cat_keeps), dtype=bool))
        from_cat_flags.append(np.ones(len(cat_keeps), dtype=bool))

    keep_mask = np.concatenate(keep_parts)
    if not keep_mask.any() and keep_mask.size > 0:
        keep_mask[0] = True
    return keep_mask, np.concatenate(cat_flags), np.concatenate(from_cat_flags)


def _extract_selected_raw_matrix(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    cat_encoders: dict[str, _FittedCategoryEncoder],
    sel_raw_idx: np.ndarray,
) -> np.ndarray:
    """Extract only the canonical raw columns specified by ``sel_raw_idx`` in exact target order."""
    n_rows = len(df)
    k = int(sel_raw_idx.size)
    if not num_cols and not cat_cols:
        return np.zeros((n_rows, k), dtype=np.float64)

    out = np.empty((n_rows, k), dtype=np.float64)
    n_num = len(num_cols)
    cnt_cats = [c for c in cat_cols if cat_encoders[c].add_count]
    n_cnt = len(cnt_cats)

    num_pos = np.flatnonzero(sel_raw_idx < n_num)
    if num_pos.size > 0:
        needed_num = [num_cols[int(i)] for i in sel_raw_idx[num_pos]]
        out[:, num_pos] = _extract_numeric_block_f64(df, needed_num)

    non_num_pos = np.flatnonzero(sel_raw_idx >= n_num)
    if non_num_pos.size > 0:
        cat_targets: dict[str, tuple[list[int], list[int]]] = {}
        for pos in non_num_pos:
            r = int(sel_raw_idx[pos])
            if r < n_num + n_cnt:
                cname = cnt_cats[r - n_num]
                entry = cat_targets.setdefault(cname, ([], []))
                entry[0].append(int(pos))
            else:
                cname = cat_cols[r - n_num - n_cnt]
                entry = cat_targets.setdefault(cname, ([], []))
                entry[1].append(int(pos))
        for cname, (cnt_pos, code_pos) in cat_targets.items():
            code_arr, cnt_arr = _apply_category_column(df[cname], cat_encoders[cname])
            for p in code_pos:
                out[:, p] = code_arr
            if cnt_arr is not None:
                for p in cnt_pos:
                    out[:, p] = cnt_arr
    return out


@dataclass
class FittedMemberTransform:
    """Fitted preprocessing state for one ensemble member (strictly context-only)."""

    num_cols: list[str]
    cat_cols: list[str]
    cat_encoders: dict[str, _FittedCategoryEncoder]
    keep_mask: np.ndarray
    is_cat_col: np.ndarray
    mean0: np.ndarray
    std0: np.ndarray
    num_slot: NumSlot
    slot_params: dict[str, Any]
    clip_lower: np.ndarray
    clip_upper: np.ndarray
    flip_signs: np.ndarray
    col_order: np.ndarray
    svd_state: dict[str, Any] | None = None
    selected_raw_indices: np.ndarray | None = None

    def _transform_raw(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform a pre-extracted canonical raw float64 matrix into ``(x_model, x_ecdf_preclip, cat_mask)``."""
        preclip = raw * self.flip_signs[None, :]

        # Standardization (eps=1e-6) + hard Clip(-100, 100)
        x = (raw - self.mean0[None, :]) / self.std0[None, :]
        x = np.clip(x, -100.0, 100.0)

        # Slot transform
        if self.num_slot == "power":
            x_t = _apply_yeo_johnson_2d(x, self.slot_params["lambdas"])
            bound = np.finfo(np.float64).max
            with np.errstate(over="ignore", invalid="ignore"):
                x = (x_t - self.slot_params["mean"][None, :]) / self.slot_params["std"][None, :]
            x = np.clip(x, -bound, bound)
        elif self.num_slot == "robust":
            med = self.slot_params["median"]
            iqr = self.slot_params["iqr"]
            x = (x - med[None, :]) / iqr[None, :]
            mask = np.isfinite(x)
            u = np.where(mask, x / 3.0, 0.0)
            limit = math.sqrt(np.finfo(np.float64).max) / 2.0
            u = np.clip(u, -limit, limit)
            sat = (u / np.sqrt(1.0 + u * u)) * 3.0
            x = np.where(mask, sat, x)
        elif self.num_slot == "asinh":
            x = np.arcsinh(x)
            x = (x - self.slot_params["mean"][None, :]) / self.slot_params["std"][None, :]

        x = _apply_clip_sigma_log(x, self.clip_lower, self.clip_upper)
        x = x * self.flip_signs[None, :]

        x = x[:, self.col_order].astype(np.float32, copy=False)
        preclip = preclip[:, self.col_order].astype(np.float32, copy=False)
        cat_mask = self.is_cat_col[self.col_order].astype(bool, copy=False)
        return x, preclip, cat_mask

    def transform(
        self,
        df: pd.DataFrame,
        *,
        apply_svd: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform a DataFrame into ``(x_model, x_ecdf_preclip, cat_mask)`` in float32."""
        frame = _apply_svd_state(df, self.svd_state) if (apply_svd and self.svd_state is not None) else df
        if self.selected_raw_indices is not None:
            raw = _extract_selected_raw_matrix(
                frame, self.num_cols, self.cat_cols, self.cat_encoders, self.selected_raw_indices
            )
        else:
            raw, _, _ = _extract_raw_matrix(frame, self.num_cols, self.cat_cols, self.cat_encoders)
            raw = raw[:, self.keep_mask]
        return self._transform_raw(raw)


def _finalize_member_arrays(
    raw: np.ndarray,
    x_clipped_f32: np.ndarray,
    *,
    flip_signs: np.ndarray,
    col_order: np.ndarray,
    is_cat_col: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply +/-1 sign flips and column ordering to pre-computed clipped features (bit-exact with transform)."""
    signs_f32 = flip_signs.astype(np.float32, copy=False)
    x = (x_clipped_f32 * signs_f32[None, :])[:, col_order].astype(np.float32, copy=False)
    preclip = (raw * flip_signs[None, :])[:, col_order].astype(np.float32, copy=False)
    cat_mask = is_cat_col[col_order].astype(bool, copy=False)
    return x, preclip, cat_mask


def _fit_slot_and_clip(
    raw: np.ndarray,
    num_slot: NumSlot,
    device: torch.device | None = None,
    *,
    return_clipped: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    """Fit Standardize(1e-6), slot transform, and two-stage ClipSigma(4.0, log) on ``raw``."""
    n_rows, n_cols = raw.shape
    if n_cols > 1024 and n_rows * n_cols > 50_000_000:
        m0_parts: list[np.ndarray] = []
        s0_parts: list[np.ndarray] = []
        lo_parts: list[np.ndarray] = []
        hi_parts: list[np.ndarray] = []
        sp_parts: dict[str, list[np.ndarray]] = {}
        x_clipped_out = np.empty((n_rows, n_cols), dtype=np.float32) if return_clipped else None
        for c0 in range(0, n_cols, 1024):
            c1 = min(n_cols, c0 + 1024)
            m0, s0, sp, lo, hi, xc = _fit_slot_and_clip(
                raw[:, c0:c1], num_slot, device=device, return_clipped=return_clipped
            )
            m0_parts.append(m0)
            s0_parts.append(s0)
            lo_parts.append(lo)
            hi_parts.append(hi)
            if x_clipped_out is not None and xc is not None:
                x_clipped_out[:, c0:c1] = xc
            for k, v in sp.items():
                sp_parts.setdefault(k, []).append(v)
        merged_sp = {k: np.concatenate(vs) for k, vs in sp_parts.items()}
        return (
            np.concatenate(m0_parts),
            np.concatenate(s0_parts),
            merged_sp,
            np.concatenate(lo_parts),
            np.concatenate(hi_parts),
            x_clipped_out,
        )

    mean0, std0 = _standardize_fit(raw, eps=1e-6)
    x = np.clip((raw - mean0[None, :]) / std0[None, :], -100.0, 100.0)

    slot_params: dict[str, Any] = {}
    if num_slot == "power":
        lambdas = _fit_yeo_johnson_lambdas_2d(x, device=device)
        x_t = _apply_yeo_johnson_2d(x, lambdas)
        m_p, s_p = _standardize_fit(x_t, eps=0.0)
        slot_params = {"lambdas": lambdas, "mean": m_p, "std": s_p}
        x_slot = np.clip((x_t - m_p[None, :]) / s_p[None, :], -np.finfo(np.float64).max, np.finfo(np.float64).max)
    elif num_slot == "robust":
        with np.errstate(all="ignore"):
            qs = np.nanpercentile(x, [25.0, 50.0, 75.0], axis=0)
        q25, med, q75 = qs[0], qs[1], qs[2]
        med = np.where(np.isfinite(med), med, 0.0)
        span = q75 - q25
        iqr = np.where(np.isfinite(span) & (span > 0.0), span, 1.0)
        slot_params = {"median": med, "iqr": iqr}
        x_r = (x - med[None, :]) / iqr[None, :]
        mask = np.isfinite(x_r)
        u = np.where(mask, x_r / 3.0, 0.0)
        limit = math.sqrt(np.finfo(np.float64).max) / 2.0
        u = np.clip(u, -limit, limit)
        x_slot = np.where(mask, (u / np.sqrt(1.0 + u * u)) * 3.0, x_r)
    elif num_slot == "asinh":
        x_t = np.arcsinh(x)
        m_a, s_a = _standardize_fit(x_t, eps=1e-6)
        slot_params = {"mean": m_a, "std": s_a}
        x_slot = (x_t - m_a[None, :]) / s_a[None, :]
    else:
        x_slot = x

    clip_lower, clip_upper = _fit_clip_sigma_bounds(x_slot, threshold=4.0)
    x_clipped_f32 = (
        _apply_clip_sigma_log(x_slot, clip_lower, clip_upper).astype(np.float32, copy=False)
        if return_clipped
        else None
    )
    return mean0, std0, slot_params, clip_lower, clip_upper, x_clipped_f32


def fit_svd_state(df: pd.DataFrame, seed: int, max_features: int | None = 500) -> dict[str, Any] | None:
    """Fit an unsupervised TruncatedSVD feature augmentation strictly on X_train (streaming float32 assembly)."""
    num_cols = [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]
    n_tr = len(df)
    chunk_cols = 512

    num_keep_cols: list[str] = []
    mu_list: list[np.ndarray] = []
    sd_list: list[np.ndarray] = []

    if num_cols:
        for c0 in range(0, len(num_cols), chunk_cols):
            c1 = min(len(num_cols), c0 + chunk_cols)
            sub_cols = num_cols[c0:c1]
            blk = _extract_numeric_block_f64(df, sub_cols)
            fm = np.isfinite(blk)
            keep = fm.sum(axis=0) >= 2
            if not keep.any():
                continue
            blk_k = blk[:, keep]
            fm_k = fm[:, keep]
            mu = np.where(fm_k, blk_k, 0.0).sum(axis=0) / np.maximum(fm_k.sum(axis=0), 1)
            imp = np.where(fm_k, blk_k, mu[None, :])
            sd = imp.std(axis=0)
            nz = sd > 1e-12
            if nz.any():
                kept_local = np.where(keep)[0][nz]
                num_keep_cols.extend(sub_cols[int(i)] for i in kept_local)
                mu_list.append(mu[nz])
                sd_list.append(sd[nz])

    num_mu = np.concatenate(mu_list) if mu_list else np.array([], dtype=np.float64)
    num_sd = np.concatenate(sd_list) if sd_list else np.array([], dtype=np.float64)

    low_cat = [c for c in cat_cols if df[c].nunique(dropna=True) <= 50]
    ohe = None
    ohe_mat: np.ndarray | None = None
    if low_cat:
        tr_c = df[low_cat].astype("string").fillna("__NA__")
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)
        ohe_mat = ohe.fit_transform(tr_c)

    n_num_kept = len(num_keep_cols)
    n_ohe = int(ohe_mat.shape[1]) if ohe_mat is not None else 0
    n_feat = n_num_kept + n_ohe
    if n_feat == 0:
        return None
    max_comp = min(n_tr - 1, n_feat - 1)
    if max_comp < 1:
        return None

    mat = np.empty((n_tr, n_feat), dtype=np.float32)
    for c0 in range(0, n_num_kept, chunk_cols):
        c1 = min(n_num_kept, c0 + chunk_cols)
        blk = _extract_numeric_block_f64(df, num_keep_cols[c0:c1])
        mu_c = num_mu[c0:c1]
        sd_c = num_sd[c0:c1]
        imp = np.where(np.isfinite(blk), blk, mu_c[None, :])
        mat[:, c0:c1] = np.clip((imp - mu_c[None, :]) / sd_c[None, :], -10.0, 10.0).astype(np.float32)
    if ohe_mat is not None and n_ohe > 0:
        mat[:, n_num_kept:] = ohe_mat
        del ohe_mat

    k_raw = max(1, int(math.sqrt(df.shape[1])))
    k_svd = min(k_raw, max_comp, 64)
    svd = TruncatedSVD(n_components=k_svd, random_state=seed)
    svd.fit(mat)
    del mat

    n_orig = df.shape[1]
    keep_orig_idx = None
    prepend = False
    svd_cap = 500 if max_features is None else min(500, max_features)
    if n_orig + k_svd > svd_cap:
        keep_orig = max(1, svd_cap - k_svd)
        keep_orig_idx = np.unique(np.linspace(0, n_orig - 1, keep_orig, dtype=int))
        prepend = True

    return {
        "num_keep_cols": num_keep_cols,
        "num_mu": num_mu,
        "num_sd": num_sd,
        "low_cat": low_cat,
        "ohe": ohe,
        "svd": svd,
        "k_svd": k_svd,
        "keep_orig_idx": keep_orig_idx,
        "prepend": prepend,
    }


def _apply_svd_state(df: pd.DataFrame, state: dict[str, Any]) -> pd.DataFrame:
    n_rows = len(df)
    num_keep_cols: list[str] = state["num_keep_cols"]
    num_mu: np.ndarray = state["num_mu"]
    num_sd: np.ndarray = state["num_sd"]
    ohe_mat: np.ndarray | None = None
    if state["ohe"] is not None and state["low_cat"]:
        c_df = df[state["low_cat"]].astype("string").fillna("__NA__")
        ohe_mat = state["ohe"].transform(c_df)
    n_num = len(num_keep_cols)
    n_ohe = int(ohe_mat.shape[1]) if ohe_mat is not None else 0
    mat = np.empty((n_rows, n_num + n_ohe), dtype=np.float32)
    chunk_cols = 512
    for c0 in range(0, n_num, chunk_cols):
        c1 = min(n_num, c0 + chunk_cols)
        blk = _extract_numeric_block_f64(df, num_keep_cols[c0:c1])
        mu_c = num_mu[c0:c1]
        sd_c = num_sd[c0:c1]
        imp = np.where(np.isfinite(blk), blk, mu_c[None, :])
        mat[:, c0:c1] = np.clip((imp - mu_c[None, :]) / sd_c[None, :], -10.0, 10.0).astype(np.float32)
    if ohe_mat is not None and n_ohe > 0:
        mat[:, n_num:] = ohe_mat
        del ohe_mat
    comps = np.nan_to_num(state["svd"].transform(mat), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    del mat
    new_cols = [f"__svd_sqrt_{i}__" for i in range(comps.shape[1])]
    df_new = pd.DataFrame(comps, columns=new_cols)
    base = df.reset_index(drop=True)
    if state["keep_orig_idx"] is not None:
        base = base.iloc[:, state["keep_orig_idx"]].copy()
    if state["prepend"]:
        return pd.concat([df_new, base], axis=1)
    return pd.concat([base, df_new], axis=1)


def _fit_bagged_base_cat_encoders(
    df_train: pd.DataFrame,
    row_indices_per_member: list[np.ndarray],
    cat_cols: list[str],
    ref_base_encs: dict[str, _FittedCategoryEncoder],
    *,
    cat_mode: CatMode,
    svd_state: dict[str, Any] | None,
) -> list[dict[str, _FittedCategoryEncoder]]:
    """Fit per-slice category encoders while aligning ``add_count`` layout to the reference slice."""
    if not cat_cols:
        return [{} for _ in row_indices_per_member]
    member_base_cat_encs: list[dict[str, _FittedCategoryEncoder]] = [ref_base_encs]
    for m in range(1, len(row_indices_per_member)):
        df_m = df_train.iloc[row_indices_per_member[m]].reset_index(drop=True)
        fm_cat = _apply_svd_state(df_m, svd_state) if svd_state is not None else df_m
        b_encs = {c: _fit_base_category_column(fm_cat[c], cat_mode=cat_mode) for c in cat_cols}
        for c in cat_cols:
            want_cnt = ref_base_encs[c].add_count
            if b_encs[c].add_count != want_cnt:
                enc_c = b_encs[c]
                if want_cnt:
                    if enc_c.is_numeric_origin:
                        arr_c = pd.to_numeric(fm_cat[c], errors="coerce").to_numpy(dtype=np.float64, copy=False)
                        fin_c = arr_c[np.isfinite(arr_c)]
                        _, cnts_c = np.unique(fin_c, return_counts=True)
                        if cat_mode == "freq":
                            cnts_c = cnts_c[np.argsort(-cnts_c, kind="mergesort")]
                        lcnt = np.log1p(cnts_c.astype(np.float64))
                    else:
                        vc_c = fm_cat[c].astype("string").dropna().value_counts(dropna=True)
                        if cat_mode == "freq":
                            cnts_c = vc_c.to_numpy(dtype=np.int64)
                        else:
                            vc_map = {str(k): int(v) for k, v in vc_c.items()}
                            cnts_c = np.array([vc_map[k] for k in enc_c.ordered_cats], dtype=np.int64)
                        lcnt = np.log1p(cnts_c.astype(np.float64))
                else:
                    lcnt = None
                b_encs[c] = _FittedCategoryEncoder(
                    ordered_cats=enc_c.ordered_cats,
                    code_lut=enc_c.code_lut,
                    log_count_lut=lcnt,
                    missing_log_count=enc_c.missing_log_count,
                    add_count=want_cnt,
                    is_numeric_origin=enc_c.is_numeric_origin,
                    n_categories=enc_c.n_categories,
                    n_common=enc_c.n_common,
                    n_total_rows=enc_c.n_total_rows,
                )
        member_base_cat_encs.append(b_encs)
        del df_m, fm_cat
    return member_base_cat_encs


_SLOT_CLIP_CACHE_MAX_ELEMS = 10_000_000


def _build_group_member_transform(
    table: pd.DataFrame,
    *,
    num_cols: list[str],
    cat_cols: list[str],
    cat_encoders: dict[str, _FittedCategoryEncoder],
    keep_mask: np.ndarray,
    is_cat_kept: np.ndarray,
    flip_signs_full: np.ndarray,
    col_order: np.ndarray,
    slot: NumSlot,
    device: torch.device,
    svd_state: dict[str, Any] | None,
    kept_to_raw: np.ndarray | None,
    raw_base_kept: np.ndarray | None,
    slot_cache: dict[
        NumSlot, tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
    ],
) -> tuple[FittedMemberTransform, np.ndarray, np.ndarray, np.ndarray]:
    """Fit slot/clip stats, build a ``FittedMemberTransform``, and return transformed training arrays."""
    if kept_to_raw is not None:
        sel_raw = kept_to_raw[col_order]
        raw_m = _extract_selected_raw_matrix(table, num_cols, cat_cols, cat_encoders, sel_raw)
        mean0, std0, slot_params, clip_lo, clip_hi, x_clipped_f32 = _fit_slot_and_clip(
            raw_m, slot, device=device, return_clipped=True
        )
        assert x_clipped_f32 is not None
        flip_sel = flip_signs_full[col_order]
        is_cat_sel = is_cat_kept[col_order]
        id_order = np.arange(col_order.size, dtype=np.int64)
        fitted = FittedMemberTransform(
            num_cols=num_cols,
            cat_cols=cat_cols,
            cat_encoders=cat_encoders,
            keep_mask=keep_mask,
            is_cat_col=is_cat_sel,
            mean0=mean0,
            std0=std0,
            num_slot=slot,
            slot_params=slot_params,
            clip_lower=clip_lo,
            clip_upper=clip_hi,
            flip_signs=flip_sel,
            col_order=id_order,
            svd_state=svd_state,
            selected_raw_indices=sel_raw,
        )
        x_tr, preclip_tr, cat_mask = _finalize_member_arrays(
            raw_m, x_clipped_f32, flip_signs=flip_sel, col_order=id_order, is_cat_col=is_cat_sel
        )
        del raw_m, x_clipped_f32
        return fitted, x_tr, preclip_tr, cat_mask

    if raw_base_kept is not None:
        if slot not in slot_cache:
            mean0, std0, slot_params, clip_lo, clip_hi, x_clipped_f32 = _fit_slot_and_clip(
                raw_base_kept, slot, device=device, return_clipped=True
            )
            cached_x = x_clipped_f32 if raw_base_kept.size <= _SLOT_CLIP_CACHE_MAX_ELEMS else None
            slot_cache[slot] = (mean0, std0, slot_params, clip_lo, clip_hi, cached_x)
        else:
            mean0, std0, slot_params, clip_lo, clip_hi, x_clipped_f32 = slot_cache[slot]
        fitted = FittedMemberTransform(
            num_cols=num_cols,
            cat_cols=cat_cols,
            cat_encoders=cat_encoders,
            keep_mask=keep_mask,
            is_cat_col=is_cat_kept,
            mean0=mean0,
            std0=std0,
            num_slot=slot,
            slot_params=slot_params,
            clip_lower=clip_lo,
            clip_upper=clip_hi,
            flip_signs=flip_signs_full,
            col_order=col_order,
            svd_state=svd_state,
        )
        if x_clipped_f32 is not None:
            x_tr, preclip_tr, cat_mask = _finalize_member_arrays(
                raw_base_kept,
                x_clipped_f32,
                flip_signs=flip_signs_full,
                col_order=col_order,
                is_cat_col=is_cat_kept,
            )
        else:
            x_tr, preclip_tr, cat_mask = fitted._transform_raw(raw_base_kept)
        return fitted, x_tr, preclip_tr, cat_mask

    raw_full, _, _ = _extract_raw_matrix(table, num_cols, cat_cols, cat_encoders)
    raw_m = raw_full[:, keep_mask]
    del raw_full
    mean0, std0, slot_params, clip_lo, clip_hi, x_clipped_f32 = _fit_slot_and_clip(
        raw_m, slot, device=device, return_clipped=True
    )
    assert x_clipped_f32 is not None
    fitted = FittedMemberTransform(
        num_cols=num_cols,
        cat_cols=cat_cols,
        cat_encoders=cat_encoders,
        keep_mask=keep_mask,
        is_cat_col=is_cat_kept,
        mean0=mean0,
        std0=std0,
        num_slot=slot,
        slot_params=slot_params,
        clip_lower=clip_lo,
        clip_upper=clip_hi,
        flip_signs=flip_signs_full,
        col_order=col_order,
        svd_state=svd_state,
    )
    x_tr, preclip_tr, cat_mask = _finalize_member_arrays(
        raw_m, x_clipped_f32, flip_signs=flip_signs_full, col_order=col_order, is_cat_col=is_cat_kept
    )
    del raw_m, x_clipped_f32
    return fitted, x_tr, preclip_tr, cat_mask


def fit_group_transforms(
    df_train: pd.DataFrame,
    *,
    num_slots: list[NumSlot],
    cat_mode: CatMode,
    group_seed: int,
    device: torch.device,
    task_type: Literal["classification", "regression"],
    num_classes: int | None = None,
    max_features: int | None = 500,
    categorical_indices: list[int] | tuple[int, ...] | None = None,
    svd_state: dict[str, Any] | None = None,
    row_indices_per_member: list[np.ndarray] | None = None,
) -> tuple[
    list[tuple[FittedMemberTransform, np.ndarray, np.ndarray, np.ndarray]],
    list[int],
    list[bool],
]:
    """Fit a coupled group of ensemble members from a single deterministic ``torch.Generator`` stream."""
    n_members = len(num_slots)
    if row_indices_per_member is not None and len(row_indices_per_member) != n_members:
        raise ValueError(
            f"row_indices_per_member length ({len(row_indices_per_member)}) must match num_slots ({n_members})"
        )
    gen = torch.Generator(device=device).manual_seed(int(group_seed))
    # Apple MPS does not support float64; +/-1 Bernoulli flips are exact in float32.
    flip_dtype = torch.float32 if device.type == "mps" else torch.float64

    # 1. Target shift / target sign flip (coupled balanced across the entire group)
    class_shifts: list[int] = [0] * n_members
    flip_targets: list[bool] = [False] * n_members
    if task_type == "classification" and num_classes is not None and num_classes > 1:
        unused = torch.empty(0, dtype=torch.long, device=device)
        for m in range(n_members):
            if unused.numel() == 0:
                unused = torch.randperm(num_classes, generator=gen, device=device)
            class_shifts[m] = int(unused[0].item())
            unused = unused[1:]
    elif task_type == "regression":
        for m in range(n_members):
            s = torch.empty((1, 1), dtype=flip_dtype, device=device)
            s.bernoulli_(0.5, generator=gen).mul_(-2.0).add_(1.0)
            flip_targets[m] = bool(s.item() < 0.0)

    # Scan schema on the shared table (or first bagged slice when streaming N > max_context)
    is_bagged = row_indices_per_member is not None
    eff_cat_idx = categorical_indices if svd_state is None else None
    ref_raw = df_train.iloc[row_indices_per_member[0]].reset_index(drop=True) if is_bagged else df_train
    ref_table = _apply_svd_state(ref_raw, svd_state) if svd_state is not None else ref_raw
    num_cols, cat_cols = infer_column_types(ref_table, categorical_indices=eff_cat_idx)
    ref_base_encs = {c: _fit_base_category_column(ref_table[c], cat_mode=cat_mode) for c in cat_cols}
    keep_mask, is_cat_all, from_cat_all = _scan_raw_schema_and_keep_mask(
        ref_table, num_cols, cat_cols, ref_base_encs
    )
    is_cat_kept = is_cat_all[keep_mask]
    from_cat_kept = from_cat_all[keep_mask]
    n_kept = int(keep_mask.sum())
    n_num_kept = int((~from_cat_kept).sum())

    # 2. Numerical FlipSign per member (coupled group stream, exact float64 bernoulli order on CUDA/CPU)
    num_flip_per_member: list[np.ndarray] = []
    if len(num_cols) > 0:
        for _ in range(n_members):
            s = torch.empty((1, n_num_kept), dtype=flip_dtype, device=device)
            s.bernoulli_(0.5, generator=gen).mul_(-2.0).add_(1.0)
            num_flip_per_member.append(s.squeeze(0).cpu().numpy().astype(np.float64, copy=False))
    else:
        num_flip_per_member = [np.ones(0, dtype=np.float64) for _ in range(n_members)]

    member_base_cat_encs = (
        _fit_bagged_base_cat_encoders(
            df_train, row_indices_per_member, cat_cols, ref_base_encs, cat_mode=cat_mode, svd_state=svd_state
        )
        if is_bagged and row_indices_per_member is not None
        else [ref_base_encs] * n_members
    )

    # 3. Categorical CommonShuffleCategories per member & column (coupled group stream)
    cat_encs_per_member: list[dict[str, _FittedCategoryEncoder]] = []
    if len(cat_cols) > 0 and cat_mode == "common_rand":
        for m in range(n_members):
            m_encs: dict[str, _FittedCategoryEncoder] = {}
            for c in cat_cols:
                enc = member_base_cat_encs[m][c]
                max_cats = max(2, int(enc.n_total_rows * 0.1))
                if enc.n_categories > 1 and enc.n_categories < max_cats and enc.n_common >= 2:
                    perm_c = torch.randperm(enc.n_categories, generator=gen, device=device).cpu().numpy()
                    m_encs[c] = _with_code_lut(enc, perm_c)
                else:
                    m_encs[c] = enc
            cat_encs_per_member.append(m_encs)
    else:
        cat_encs_per_member = member_base_cat_encs

    # 4. Coupled randomized Latin-square column permutations across the group
    if n_kept <= 1:
        col_orders = [np.zeros(n_kept, dtype=np.int64) for _ in range(n_members)]
    else:
        base_rank = torch.randperm(n_kept, generator=gen, device=device).cpu().numpy()
        row_rank = torch.randperm(n_kept, generator=gen, device=device).cpu().numpy()
        col_orders = [base_rank[(m % n_kept - row_rank) % n_kept].astype(np.int64) for m in range(n_members)]
    if max_features is not None:
        col_orders = [o[:max_features] for o in col_orders]

    use_selected_cols = max_features is not None and n_kept > max_features
    kept_to_raw = np.flatnonzero(keep_mask) if use_selected_cols else None

    # Share raw matrix & slot stats across non-bagged members when categories are not per-member shuffled
    can_share_raw = (not is_bagged) and (not use_selected_cols) and not (len(cat_cols) > 0 and cat_mode == "common_rand")
    raw_base_kept: np.ndarray | None = None
    if can_share_raw:
        raw_base, _, _ = _extract_raw_matrix(ref_table, num_cols, cat_cols, ref_base_encs)
        raw_base_kept = raw_base[:, keep_mask]
        del raw_base
    slot_cache: dict[
        NumSlot, tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
    ] = {}

    results: list[tuple[FittedMemberTransform, np.ndarray, np.ndarray, np.ndarray]] = []
    for m in range(n_members):
        if is_bagged and row_indices_per_member is not None and m > 0:
            df_m = df_train.iloc[row_indices_per_member[m]].reset_index(drop=True)
            member_table = _apply_svd_state(df_m, svd_state) if svd_state is not None else df_m
        else:
            member_table = ref_table

        flip_signs_full = np.ones(n_kept, dtype=np.float64)
        if n_num_kept > 0:
            flip_signs_full[~from_cat_kept] = num_flip_per_member[m]

        results.append(
            _build_group_member_transform(
                member_table,
                num_cols=num_cols,
                cat_cols=cat_cols,
                cat_encoders=cat_encs_per_member[m],
                keep_mask=keep_mask,
                is_cat_kept=is_cat_kept,
                flip_signs_full=flip_signs_full,
                col_order=col_orders[m],
                slot=num_slots[m],
                device=device,
                svd_state=svd_state,
                kept_to_raw=kept_to_raw,
                raw_base_kept=raw_base_kept,
                slot_cache=slot_cache,
            )
        )
        if is_bagged and m > 0:
            del member_table

    return results, class_shifts, flip_targets
