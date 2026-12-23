"""API contract tests for ThinkcatClassifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thinkcat import ThinkcatClassifier


def test_binary_and_multiclass_outputs(tiny_cls_model):
    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(40, 6))
    X_te = rng.normal(size=(15, 6))

    # Binary with string labels
    y_bin = np.where(X_tr[:, 0] > 0, "pos", "neg")
    clf = ThinkcatClassifier(model=tiny_cls_model, n_estimators=4, device="cpu", random_state=0)
    clf.fit(X_tr, y_bin)
    probs = clf.predict_proba(X_te)
    logits = clf.predict_logits(X_te)
    preds = clf.predict(X_te)

    assert probs.shape == (15, 2)
    assert logits.shape == (15, 2)
    assert preds.shape == (15,)
    assert np.isfinite(probs).all() and np.isfinite(logits).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert set(preds).issubset(set(clf.classes_))

    # Multi-class (5 classes)
    y_mc = np.arange(40) % 5
    clf.fit(X_tr, y_mc)
    probs_mc = clf.predict_proba(X_te)
    assert probs_mc.shape == (15, 5)
    assert np.allclose(probs_mc.sum(axis=1), 1.0, atol=1e-5)


def test_ecoc_more_than_ten_classes(tiny_cls_model):
    rng = np.random.default_rng(1)
    n_classes = 12
    X_tr = rng.normal(size=(48, 5))
    y_tr = np.tile(np.arange(n_classes), 4)
    X_te = rng.normal(size=(10, 5))

    clf = ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, device="cpu", random_state=3)
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    preds = clf.predict(X_te)
    assert probs.shape == (10, n_classes)
    assert preds.shape == (10,)
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_classifier_input_validation(tiny_cls_model):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 4))
    clf = ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, device="cpu")

    with pytest.raises(ValueError, match="at least 2"):
        clf.fit(X, np.zeros(20, dtype=int))

    with pytest.raises(ValueError, match="rows"):
        clf.fit(X, np.arange(10) % 2)

    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    clf.fit(df, np.arange(20) % 2)
    # Reordered columns should succeed cleanly
    p_orig = clf.predict_proba(df.iloc[:5])
    p_reord = clf.predict_proba(df.iloc[:5][["d", "b", "a", "c"]])
    assert np.allclose(p_orig, p_reord, atol=1e-5)

    # Missing or extra feature count must raise ValueError
    with pytest.raises(ValueError, match="Expected 4 features"):
        clf.predict_proba(df.iloc[:5][["a", "b", "c"]])
    with pytest.raises(ValueError, match="Expected 2D tabular input"):
        clf.predict_proba(X[0])


def test_numpy_categorical_indices_and_non_contiguous_labels(tiny_cls_model):
    rng = np.random.default_rng(4)
    X_tr = np.column_stack(
        [
            rng.normal(size=40),
            rng.integers(0, 4, size=40).astype(float),
            rng.normal(size=40),
            rng.integers(0, 6, size=40).astype(float),
        ]
    )
    X_te = np.column_stack(
        [
            rng.normal(size=8),
            np.array([0, 1, 2, 3, 99, 1, 0, 2], dtype=float),  # includes unseen category code 99
            rng.normal(size=8),
            rng.integers(0, 6, size=8).astype(float),
        ]
    )
    y_tr = np.array([10, 25, 40, 10] * 10)

    clf = ThinkcatClassifier(
        model=tiny_cls_model,
        n_estimators=4,
        categorical_indices=[1, 3],
        device="cpu",
        random_state=0,
    )
    clf.fit(X_tr, y_tr)
    assert any(bool(m.cat_mask.any()) for m in clf._members_)

    probs = clf.predict_proba(X_te)
    preds = clf.predict(X_te)
    assert probs.shape == (8, 3)
    assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert set(preds).issubset({10, 25, 40})


def test_ecoc_boundary_10_vs_11_classes_and_kv_cache_parity(tiny_cls_model):
    rng = np.random.default_rng(5)

    # 10 classes -> native head; 11 classes -> ECOC with string labels
    for n_classes in (10, 11):
        X_tr = rng.normal(size=(n_classes * 4, 5))
        y_tr = np.array([f"cls_{c:02d}" for c in np.tile(np.arange(n_classes), 4)])
        X_te = rng.normal(size=(7, 5))

        clf_kv = ThinkcatClassifier(
            model=tiny_cls_model, n_estimators=2, use_kv_cache=True, device="cpu", random_state=1
        )
        clf_no = ThinkcatClassifier(
            model=tiny_cls_model, n_estimators=2, use_kv_cache=False, device="cpu", random_state=1
        )
        p_kv = clf_kv.fit(X_tr, y_tr).predict_proba(X_te)
        p_no = clf_no.fit(X_tr, y_tr).predict_proba(X_te)
        logits = clf_kv.predict_logits(X_te)
        preds = clf_kv.predict(X_te)

        assert p_kv.shape == (7, n_classes)
        assert logits.shape == (7, n_classes)
        assert np.isfinite(p_kv).all() and np.isfinite(logits).all()
        assert np.allclose(p_kv.sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(p_kv, p_no, atol=1e-4)
        assert set(preds).issubset(set(clf_kv.classes_))


def test_single_row_single_feature_and_extreme_dirty_queries(tiny_cls_model):
    rng = np.random.default_rng(6)
    # 1. Single feature + single query row
    X_1d = rng.normal(size=(24, 1))
    y_1d = (X_1d[:, 0] > 0).astype(int)
    clf1 = ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, device="cpu", random_state=0)
    clf1.fit(X_1d, y_1d)
    p1 = clf1.predict_proba(np.array([[0.5]]))
    assert p1.shape == (1, 2) and np.isfinite(p1).all() and np.allclose(p1.sum(axis=1), 1.0, atol=1e-5)

    # 2. Mixed bool + +/-inf + all-NaN query row
    df_tr = pd.DataFrame(
        {
            "x_num": rng.normal(size=30),
            "x_bool": (np.arange(30) % 2 == 0),
            "x_cat": pd.Series(["a", "b", "c"] * 10, dtype="category"),
        }
    )
    df_te = pd.DataFrame(
        {
            "x_num": [np.inf, -np.inf, np.nan],
            "x_bool": [True, False, True],
            "x_cat": pd.Series(["a", "UNSEEN", None], dtype="category"),
        }
    )
    clf2 = ThinkcatClassifier(model=tiny_cls_model, n_estimators=4, device="cpu", random_state=0)
    clf2.fit(df_tr, np.arange(30) % 2)
    p2 = clf2.predict_proba(df_te)
    assert p2.shape == (3, 2) and np.isfinite(p2).all() and np.allclose(p2.sum(axis=1), 1.0, atol=1e-5)


def test_mode_default_fast_and_mutual_exclusion(tiny_cls_model, tiny_reg_model):
    from thinkcat import ThinkcatRegressor

    rng = np.random.default_rng(19)
    X_tr = rng.normal(size=(32, 5))
    y_cls = np.arange(32) % 2
    y_reg = rng.normal(size=32)

    # Default (mode=None) -> 16, mode="fast" -> 8, explicit n_estimators works when mode is None
    clf_def = ThinkcatClassifier(model=tiny_cls_model, device="cpu", random_state=0).fit(X_tr, y_cls)
    assert len(clf_def.ensemble_plan_.members) == 16

    clf_fast = ThinkcatClassifier(model=tiny_cls_model, mode="fast", device="cpu", random_state=0).fit(X_tr, y_cls)
    assert len(clf_fast.ensemble_plan_.members) == 8

    clf_custom = ThinkcatClassifier(model=tiny_cls_model, n_estimators=4, device="cpu", random_state=0).fit(
        X_tr, y_cls
    )
    assert len(clf_custom.ensemble_plan_.members) == 4

    reg_fast = ThinkcatRegressor(model=tiny_reg_model, mode="fast", device="cpu", random_state=0).fit(X_tr, y_reg)
    assert len(reg_fast.ensemble_plan_.members) == 8

    # Specifying both mode and n_estimators must raise ValueError
    with pytest.raises(ValueError, match="Specify either mode or n_estimators"):
        ThinkcatClassifier(model=tiny_cls_model, mode="fast", n_estimators=4, device="cpu").fit(X_tr, y_cls)

    with pytest.raises(ValueError, match="Unsupported mode"):
        ThinkcatClassifier(model=tiny_cls_model, mode="turbo", device="cpu").fit(X_tr, y_cls)  # type: ignore[arg-type]


def test_classifier_datetime_and_drop_id_columns_end_to_end(tiny_cls_model):
    rng = np.random.default_rng(23)
    n_tr, n_te = 36, 8
    ts_all = pd.date_range("2024-01-01 00:00:00", periods=n_tr + n_te, freq="17h")
    df = pd.DataFrame(
        {
            "row_id": np.arange(n_tr + n_te),
            "timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in ts_all],
            "f0": rng.normal(size=n_tr + n_te),
            "f1": rng.normal(size=n_tr + n_te),
        }
    )
    y_tr = np.arange(n_tr) % 2
    clf = ThinkcatClassifier(
        model=tiny_cls_model,
        n_estimators=2,
        parse_datetime=True,
        drop_id_columns=True,
        device="cpu",
        random_state=0,
    )
    clf.fit(df.iloc[:n_tr], y_tr)
    assert clf.n_features_in_ == 4
    assert "timestamp" in clf._table_preprocessor_.datetime_specs
    assert "row_id" in clf._table_preprocessor_.dropped_id_cols
    probs = clf.predict_proba(df.iloc[n_tr:])
    assert probs.shape == (n_te, 2) and np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_resolve_max_features_auto_coverage_and_vram_tiers(tiny_cls_model, monkeypatch):
    from thinkcat.v1_0.estimators import resolve_max_features

    # Narrow & medium-wide tables (p <= 2000 at E=16) keep 500 to preserve 4x+ bagging diversity
    assert resolve_max_features("auto", n_rows=2000, n_cols=100, n_estimators=16) == 500
    assert resolve_max_features("auto", n_rows=2000, n_cols=1024, n_estimators=16) == 500
    assert resolve_max_features("auto", n_rows=2000, n_cols=1776, n_estimators=16) == 500
    assert resolve_max_features("auto", n_rows=2000, n_cols=2000, n_estimators=16) == 500

    # E=8 widens earlier (p > 1000) to preserve the same 4x total Latin-square coverage
    assert resolve_max_features("auto", n_rows=2000, n_cols=1000, n_estimators=8) == 500
    assert resolve_max_features("auto", n_rows=2000, n_cols=1776, n_estimators=8) == 888
    assert resolve_max_features("auto", n_rows=200, n_cols=3000, n_estimators=4) == 3000

    # Ultra-wide tables widen under 36M/40B high-tier (CPU / >=36 GiB GPUs), capped by p//4 and 10k
    assert resolve_max_features("auto", n_rows=200, n_cols=20_000, n_estimators=16) == 5000
    assert resolve_max_features("auto", n_rows=2000, n_cols=30_000, n_estimators=16) == 4472
    assert resolve_max_features("auto", n_rows=100_000, n_cols=22_000, n_estimators=16) == 500

    # Explicit int / None / invalid inputs
    assert resolve_max_features(None, n_rows=100, n_cols=10_000, n_estimators=16) is None
    assert resolve_max_features(750, n_rows=100, n_cols=10_000, n_estimators=16) == 750
    with pytest.raises(ValueError):
        resolve_max_features("invalid", n_rows=100, n_cols=100, n_estimators=16)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_max_features(0, n_rows=100, n_cols=100, n_estimators=16)
    with pytest.raises(ValueError):
        resolve_max_features(True, n_rows=100, n_cols=100, n_estimators=16)  # type: ignore[arg-type]

    # End-to-end estimator default max_features="auto" records effective_max_features_ without mutating param
    rng = np.random.default_rng(24)
    X_tr = rng.normal(size=(24, 12))
    y_tr = np.arange(24) % 2
    clf = ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, device="cpu", random_state=0)
    assert clf.max_features == "auto"
    clf.fit(X_tr, y_tr)
    assert clf.max_features == "auto"
    assert clf.effective_max_features_ == 500
