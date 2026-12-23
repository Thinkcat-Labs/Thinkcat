"""Preprocessing, dirty-column handling, unseen categories, and SVD view tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from thinkcat.v1_0.processing import (
    clean_table,
    fit_group_transforms,
    fit_svd_state,
)


def test_dirty_columns_all_nan_constant_and_unseen_categories():
    df_tr = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0],
            "all_nan": [np.nan] * 8,
            "const": [3.14] * 8,
            "cat": pd.Series(["a", "b", None, "a", "c", "b", "a", "c"], dtype="category"),
            "obj_num": pd.Series(["1.5", "2.5", None, "4.5", "5.5", "6.5", "7.5", "8.5"], dtype="object"),
            "high_card": pd.Series([f"id_{i}" for i in range(8)], dtype="string"),
        }
    )
    df_te = pd.DataFrame(
        {
            "num": [2.5, np.nan, 1e9],
            "all_nan": [np.nan, 1.0, 2.0],
            "const": [3.14, 9.0, 3.14],
            "cat": pd.Series(["a", "UNSEEN_CAT", None], dtype="category"),
            "obj_num": pd.Series(["3.0", "bad_str", "7.0"], dtype="object"),
            "high_card": pd.Series(["id_0", "id_999", None], dtype="string"),
        }
    )
    tr_c = clean_table(df_tr)
    te_c = clean_table(df_te)
    slots = ["identity", "power", "robust", "asinh"]

    for cat_mode in ("common_rand", "val", "freq"):
        res, _, _ = fit_group_transforms(
            tr_c,
            num_slots=slots,  # type: ignore[arg-type]
            cat_mode=cat_mode,  # type: ignore[arg-type]
            group_seed=0,
            device=torch.device("cpu"),
            task_type="classification",
            num_classes=2,
        )
        for fitted, x_tr, m_tr, cm in res:
            # Verify fit-time precomputed arrays match fitted.transform(tr_c) bit-for-bit
            x_tr_ref, m_tr_ref, cm_ref = fitted.transform(tr_c)
            np.testing.assert_array_equal(x_tr, x_tr_ref)
            np.testing.assert_array_equal(m_tr, m_tr_ref)
            np.testing.assert_array_equal(cm, cm_ref)

            x_te, m_te, cm2 = fitted.transform(te_c)
            assert x_tr.shape[1] == x_te.shape[1] == cm.shape[0]
            assert np.array_equal(cm, cm2)
            assert m_tr.shape == x_tr.shape and m_te.shape == x_te.shape
            # Finite except intentional missing cells (NaN is handled natively by CellEmbedding)
            assert not np.isinf(x_tr).any() and not np.isinf(x_te).any()


def test_svd_view_appends_components_and_respects_max_features():
    rng = np.random.default_rng(7)
    df_tr = pd.DataFrame(rng.normal(size=(80, 16)), columns=[f"f_{i}" for i in range(16)])
    df_te = pd.DataFrame(rng.normal(size=(20, 16)), columns=[f"f_{i}" for i in range(16)])

    svd_state = fit_svd_state(df_tr, seed=77, max_features=500)
    assert svd_state is not None and svd_state["k_svd"] == 4
    res, _, _ = fit_group_transforms(
        df_tr,
        num_slots=["asinh"],
        cat_mode="common_rand",
        group_seed=1,
        device=torch.device("cpu"),
        task_type="classification",
        num_classes=2,
        svd_state=svd_state,
    )
    fitted, x_tr, m_tr, cm = res[0]
    x_tr_ref, m_tr_ref, cm_ref = fitted.transform(df_tr)
    np.testing.assert_array_equal(x_tr, x_tr_ref)
    np.testing.assert_array_equal(m_tr, m_tr_ref)
    np.testing.assert_array_equal(cm, cm_ref)

    x_te, _, _ = fitted.transform(df_te)
    assert x_tr.shape == (80, 20)
    assert x_te.shape == (20, 20)


def test_yeo_johnson_extreme_query_overflow_clamps_to_finite():
    """Extreme out-of-range test values in power slot must clamp +/-inf before ClipSigma (no inf in float32)."""
    rng = np.random.default_rng(42)
    # Tightly clustered positive train values yield a large positive Yeo-Johnson lambda
    tr_vals = np.concatenate([np.zeros(400), np.full(10, 1e-4), rng.uniform(0.0, 1e-5, size=90)])
    df_tr = pd.DataFrame({"skewed": tr_vals, "normal": rng.normal(size=len(tr_vals))})
    df_te = pd.DataFrame({"skewed": [0.0, 1e-4, 1e3, 1e9, -1e9, np.nan], "normal": [0.0, 1.0, 2.0, 3.0, -3.0, 0.5]})

    res, _, _ = fit_group_transforms(
        df_tr,
        num_slots=["power"],
        cat_mode="val",
        group_seed=0,
        device=torch.device("cpu"),
        task_type="regression",
    )
    fitted, x_tr, _, _ = res[0]
    x_te, _, _ = fitted.transform(df_te)
    assert np.isfinite(x_tr).all()
    assert not np.isinf(x_te).any(), f"Found inf in power slot output: {x_te}"
    assert np.isnan(x_te[5]).any()  # Intentional NaN is preserved


def test_infer_column_types_respects_min_rows_151_and_null_inclusive_uniqueness():
    """Numeric 2..3-value columns stay numerical when N < 151 or when nulls push nunique(dropna=False) > 3."""
    from thinkcat.v1_0.processing import infer_column_types

    # Small table (N=100 < 151): 0/1 binary numeric columns MUST stay numerical
    df_small = pd.DataFrame({"bin0": [0, 1] * 50, "tri": [0, 1, 2, 0] * 25, "cont": np.linspace(0.0, 1.0, 100)})
    num_s, cat_s = infer_column_types(df_small)
    assert cat_s == [] and len(num_s) == 3

    # Larger table (N=160 >= 151): 2..3 distinct values including nulls become categorical; 3 values + NaN (=4) stay numerical
    df_large = pd.DataFrame(
        {
            "bin0": [0, 1] * 80,
            "tri_no_nan": [0, 1, 2, 0] * 40,
            "tri_with_nan": [0.0, 1.0, 2.0, np.nan] * 40,
            "cont": np.linspace(0.0, 1.0, 160),
        }
    )
    num_l, cat_l = infer_column_types(df_large)
    assert set(cat_l) == {"bin0", "tri_no_nan"}
    assert set(num_l) == {"tri_with_nan", "cont"}


def test_svd_state_caps_wide_tables_at_500_even_when_max_features_none():
    rng = np.random.default_rng(13)
    df_wide = pd.DataFrame(rng.normal(size=(80, 600)), columns=[f"g_{i}" for i in range(600)])
    state = fit_svd_state(df_wide, seed=77, max_features=None)
    assert state is not None
    res, _, _ = fit_group_transforms(
        df_wide,
        num_slots=["identity"],
        cat_mode="common_rand",
        group_seed=0,
        device=torch.device("cpu"),
        task_type="classification",
        num_classes=2,
        max_features=None,
        svd_state=state,
    )
    _, x_tr, _, _ = res[0]
    assert x_tr.shape[1] == 500


def test_table_preprocessor_circular_datetime_and_optional_drop_id():
    from thinkcat.v1_0.processing import fit_table_preprocessor

    n = 30
    ts = pd.date_range("2024-01-01 08:00:00", periods=n, freq="19h")
    df_tr = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=np.int64),
            "ts_str": [t.strftime("%Y-%m-%d %H:%M:%S") for t in ts],
            "ts_native": ts,
            "not_date_num": [str(2020 + (i % 5)) for i in range(n)],
            "not_date_cat": [f"cat_{i % 3}" for i in range(n)],
            "x_num": np.linspace(0.0, 10.0, n),
        }
    )
    df_te = pd.DataFrame(
        {
            "row_id": np.arange(100, 105, dtype=np.int64),
            "ts_str": ["2024-03-10 12:30:00", "invalid_date", None, "2024-04-01 00:00:00", "2024-05-15 23:45:00"],
            "ts_native": pd.to_datetime(
                ["2024-03-10 12:30:00", pd.NaT, "2024-03-15 06:00:00", "2024-04-01 00:00:00", "2024-05-15 23:45:00"]
            ),
            "not_date_num": ["2021", "2022", "2023", "2024", "2020"],
            "not_date_cat": ["cat_0", "cat_1", "cat_2", "cat_0", "cat_1"],
            "x_num": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    tr_c = clean_table(df_tr)
    te_c = clean_table(df_te)

    # 1. Default: parse_datetime=True, drop_id_columns=False (row_id preserved, datetimes expanded)
    pp_def = fit_table_preprocessor(tr_c, parse_datetime=True, drop_id_columns=False, categorical_indices=[4])
    assert set(pp_def.datetime_specs.keys()) == {"ts_str", "ts_native"}
    assert not pp_def.dropped_id_cols
    # Year is constant (2024) on train -> omitted; month/day/weekday/tod vary -> sin/cos emitted
    assert "year" not in pp_def.datetime_specs["ts_str"].features
    assert "total_seconds" in pp_def.datetime_specs["ts_str"].features
    assert "weekday" in pp_def.datetime_specs["ts_str"].features
    assert "tod" in pp_def.datetime_specs["ts_str"].features

    out_tr, cat_tr = pp_def.transform(tr_c, categorical_indices=[4])
    out_te, _ = pp_def.transform(te_c)
    assert list(out_tr.columns) == list(out_te.columns)
    assert "row_id" in out_tr.columns
    assert "ts_str" not in out_tr.columns and "ts_str__total_seconds" in out_tr.columns
    assert "ts_str__weekday_sin" in out_tr.columns and "ts_str__tod_cos" in out_tr.columns
    assert cat_tr is not None and out_tr.columns[cat_tr[0]] == "not_date_cat"
    # Invalid & None dates in test map cleanly to NaN without crashing
    assert np.isnan(out_te.loc[1, "ts_str__total_seconds"])
    assert np.isnan(out_te.loc[2, "ts_str__total_seconds"])
    assert np.isfinite(out_te.loc[0, "ts_str__total_seconds"])

    # 2. Optional drop_id_columns=True drops row_id while keeping x_num and remapping categorical_indices
    pp_drop = fit_table_preprocessor(tr_c, parse_datetime=True, drop_id_columns=True, categorical_indices=[4])
    assert pp_drop.dropped_id_cols == frozenset({"row_id"})
    out_tr2, cat_tr2 = pp_drop.transform(tr_c, categorical_indices=[4])
    assert "row_id" not in out_tr2.columns and "x_num" in out_tr2.columns
    assert cat_tr2 is not None and out_tr2.columns[cat_tr2[0]] == "not_date_cat"

    # 3. Pure numeric/cat table without datetimes or IDs is a strict no-op
    plain = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
    pp_noop = fit_table_preprocessor(clean_table(plain), parse_datetime=True, drop_id_columns=False)
    assert pp_noop.is_noop


def test_wide_selected_columns_exact_parity_with_full_width():
    """Selected-column fast path (max_features < n_kept) must match full-width extraction bit-for-bit."""
    rng = np.random.default_rng(123)
    n_tr, n_te = 160, 40
    data_tr = {f"num_{i}": rng.normal(size=n_tr).astype(np.float32) for i in range(80)}
    data_te = {f"num_{i}": rng.normal(size=n_te).astype(np.float32) for i in range(80)}
    # Inject constant column and NaNs
    data_tr["const_col"] = np.full(n_tr, 7.0, dtype=np.float32)
    data_te["const_col"] = np.full(n_te, 7.0, dtype=np.float32)
    data_tr["num_0"][::17] = np.nan
    data_te["num_0"][::11] = np.nan
    # Low-card and high-card (>50 -> add_count=True) categorical columns
    data_tr["cat_lo"] = pd.Series([f"c_{i % 5}" for i in range(n_tr)], dtype="string")
    data_te["cat_lo"] = pd.Series([f"c_{i % 6}" for i in range(n_te)], dtype="string")
    data_tr["cat_hi"] = pd.Series([f"h_{i % 65}" for i in range(n_tr)], dtype="string")
    data_te["cat_hi"] = pd.Series([f"h_{(i * 3) % 70}" for i in range(n_te)], dtype="string")

    df_tr = clean_table(pd.DataFrame(data_tr))
    df_te = clean_table(pd.DataFrame(data_te))
    dev = torch.device("cpu")
    slots = ["identity", "power", "robust", "asinh"]

    for cat_mode in ("common_rand", "val", "freq"):
        res_full, sh_f, fl_f = fit_group_transforms(
            df_tr,
            num_slots=slots,  # type: ignore[arg-type]
            cat_mode=cat_mode,  # type: ignore[arg-type]
            group_seed=42,
            device=dev,
            task_type="classification",
            num_classes=4,
            max_features=None,
        )
        res_sel, sh_s, fl_s = fit_group_transforms(
            df_tr,
            num_slots=slots,  # type: ignore[arg-type]
            cat_mode=cat_mode,  # type: ignore[arg-type]
            group_seed=42,
            device=dev,
            task_type="classification",
            num_classes=4,
            max_features=32,
        )
        assert sh_f == sh_s and fl_f == fl_s
        for (tf_f, x_f, m_f, cm_f), (tf_s, x_s, m_s, cm_s) in zip(res_full, res_sel, strict=True):
            assert tf_f.selected_raw_indices is None
            assert tf_s.selected_raw_indices is not None and len(tf_s.selected_raw_indices) == 32
            assert x_f.shape[1] == 83  # 80 num + 1 cat_hi_cnt + 2 cat_code (const dropped)
            assert x_s.shape[1] == 32
            # Bit-exact parity with fitted.transform(df_tr) on both full and selected paths
            xf_ref, mf_ref, cmf_ref = tf_f.transform(df_tr)
            xs_ref, ms_ref, cms_ref = tf_s.transform(df_tr)
            np.testing.assert_array_equal(x_f, xf_ref)
            np.testing.assert_array_equal(m_f, mf_ref)
            np.testing.assert_array_equal(cm_f, cmf_ref)
            np.testing.assert_array_equal(x_s, xs_ref)
            np.testing.assert_array_equal(m_s, ms_ref)
            np.testing.assert_array_equal(cm_s, cms_ref)

            np.testing.assert_allclose(x_s, x_f[:, :32], rtol=1e-5, atol=1e-6, equal_nan=True)
            np.testing.assert_array_equal(m_s, m_f[:, :32])
            np.testing.assert_array_equal(cm_s, cm_f[:32])
            xq_f, mq_f, cmq_f = tf_f.transform(df_te)
            xq_s, mq_s, cmq_s = tf_s.transform(df_te)
            np.testing.assert_allclose(xq_s, xq_f[:, :32], rtol=1e-5, atol=1e-6, equal_nan=True)
            np.testing.assert_array_equal(mq_s, mq_f[:, :32])
            np.testing.assert_array_equal(cmq_s, cmq_f[:32])


def test_fit_svd_state_caps_view_at_500_for_wide_max_features():
    """SVD fits on all input columns, but the emitted SVD view stays capped at <= 500 cols."""
    from thinkcat.v1_0.processing.transforms import _apply_svd_state, fit_svd_state

    rng = np.random.default_rng(7)
    n_rows, n_cols = 40, 700
    df = pd.DataFrame(rng.normal(size=(n_rows, n_cols)).astype(np.float32), columns=[f"f{i}" for i in range(n_cols)])

    st_wide = fit_svd_state(df, seed=0, max_features=2000)
    st_none = fit_svd_state(df, seed=0, max_features=None)
    st_small = fit_svd_state(df, seed=0, max_features=200)
    assert st_wide is not None and st_none is not None and st_small is not None

    out_wide = _apply_svd_state(df, st_wide)
    out_none = _apply_svd_state(df, st_none)
    out_small = _apply_svd_state(df, st_small)

    assert len(st_wide["num_keep_cols"]) == n_cols
    assert out_wide.shape[1] == 500
    assert out_none.shape[1] == 500
    assert out_small.shape[1] == 200
    assert list(out_wide.columns) == list(out_none.columns)
