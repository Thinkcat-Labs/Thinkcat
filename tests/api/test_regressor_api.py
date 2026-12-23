"""API contract tests for ThinkcatRegressor."""

from __future__ import annotations

import numpy as np
import pytest

from thinkcat import ThinkcatRegressor


def test_regression_output_types_and_monotonicity(tiny_reg_model):
    rng = np.random.default_rng(10)
    X_tr = rng.normal(size=(45, 5))
    y_tr = 50.0 + 12.0 * X_tr[:, 0] + rng.normal(scale=2.0, size=45)
    X_te = rng.normal(size=(12, 5))

    reg = ThinkcatRegressor(model=tiny_reg_model, n_estimators=4, device="cpu", random_state=0)
    reg.fit(X_tr, y_tr)

    mean_p = reg.predict(X_te)
    med_p = reg.predict(X_te, output_type="median")
    raw_q = reg.predict(X_te, output_type="raw")
    req_q = reg.predict(X_te, output_type="quantiles", quantiles=[0.05, 0.25, 0.5, 0.75, 0.95])

    assert mean_p.shape == (12,)
    assert med_p.shape == (12,)
    assert raw_q.shape == (12, 999)
    assert req_q.shape == (12, 5)
    assert np.isfinite(raw_q).all()
    # Strictly non-decreasing quantiles across all 999 levels (zero quantile crossing)
    assert np.all(np.diff(raw_q, axis=-1) >= -1e-6)
    assert np.all(np.diff(req_q, axis=-1) >= -1e-6)
    assert np.allclose(med_p, req_q[:, 2], atol=1e-6)


def test_regression_validation_errors(tiny_reg_model):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=20)
    reg = ThinkcatRegressor(model=tiny_reg_model, n_estimators=2, device="cpu")

    y_nan = y.copy()
    y_nan[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        reg.fit(X, y_nan)

    reg.fit(X, y)
    with pytest.raises(ValueError, match="quantiles"):
        reg.predict(X[:4], output_type="quantiles")
    with pytest.raises(ValueError, match="strictly in"):
        reg.predict(X[:4], output_type="quantiles", quantiles=[0.0, 0.5])
    with pytest.raises(ValueError, match="Unsupported output_type"):
        reg.predict(X[:4], output_type="invalid")  # type: ignore[arg-type]


def test_regression_constant_target_extreme_scale_and_categorical_indices(tiny_reg_model):
    rng = np.random.default_rng(12)
    X_tr = np.column_stack([rng.normal(size=30), rng.integers(0, 4, size=30).astype(float)])
    X_te = np.column_stack([rng.normal(size=6), np.array([0, 1, 2, 3, 99, 0], dtype=float)])

    # Constant target must not divide by zero or produce NaN
    reg_const = ThinkcatRegressor(
        model=tiny_reg_model, n_estimators=2, categorical_indices=[1], device="cpu", random_state=0
    )
    reg_const.fit(X_tr, np.full(30, 7.5))
    pred_c = reg_const.predict(X_te[:1])
    assert pred_c.shape == (1,) and np.isfinite(pred_c).all()
    assert any(bool(m.cat_mask.any()) for m in reg_const._members_)

    # Large target scale (1e6) preserves finiteness and quantile monotonicity
    y_big = (1e6 + 5e4 * X_tr[:, 0]).astype(np.float64)
    reg_big = ThinkcatRegressor(model=tiny_reg_model, n_estimators=2, device="cpu", random_state=0)
    reg_big.fit(X_tr, y_big)
    q_big = reg_big.predict(X_te, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
    assert q_big.shape == (6, 3) and np.isfinite(q_big).all()
    assert np.all(np.diff(q_big, axis=-1) >= -1e-2)


def test_regression_smooth_manifold_activates_svd_and_asinh_slots(tiny_reg_model):
    rng = np.random.default_rng(13)
    t_grid = np.linspace(0.0, 6.0, 80)
    z_tr = rng.normal(size=(70, 3))
    z_te = rng.normal(size=(10, 3))
    basis = np.stack([np.sin(t_grid), np.cos(t_grid), np.sin(2 * t_grid)])
    X_tr = z_tr @ basis + 0.01 * rng.normal(size=(70, 80))
    X_te = z_te @ basis + 0.01 * rng.normal(size=(10, 80))
    y_tr = 3.0 * z_tr[:, 0] - 2.0 * z_tr[:, 1] + rng.normal(scale=0.2, size=70)

    reg = ThinkcatRegressor(model=tiny_reg_model, n_estimators=8, device="cpu", random_state=0)
    reg.fit(X_tr, y_tr)
    assert reg.ensemble_plan_.regime == "smooth_manifold"
    assert any(m.group == "svd" for m in reg.ensemble_plan_.members)
    assert any(m.transform.svd_state is not None for m in reg._members_)
    assert {m.num_slot for m in reg.ensemble_plan_.members} <= {"identity", "power", "robust", "asinh"}

    raw_q = reg.predict(X_te, output_type="raw")
    assert raw_q.shape == (10, 999) and np.isfinite(raw_q).all()
    assert np.all(np.diff(raw_q, axis=-1) >= -1e-6)


def test_regression_modes_default_and_fast_global4(tiny_reg_model):
    from collections import Counter

    rng = np.random.default_rng(14)
    X_tr = rng.normal(size=(40, 6))
    y_tr = 5.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + rng.normal(scale=0.5, size=40)
    X_te = rng.normal(size=(8, 6))

    for mode, expected_e, per_slot in (("default", 16, 4), ("fast", 8, 2)):
        reg = ThinkcatRegressor(model=tiny_reg_model, mode=mode, device="cpu", random_state=0)
        reg.fit(X_tr, y_tr)
        assert len(reg._members_) == expected_e
        counts = Counter(m.num_slot for m in reg.ensemble_plan_.members)
        assert dict(counts) == {
            "identity": per_slot,
            "power": per_slot,
            "robust": per_slot,
            "asinh": per_slot,
        }
        p_mean = reg.predict(X_te, output_type="mean")
        p_q = reg.predict(X_te, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
        assert p_mean.shape == (8,) and np.isfinite(p_mean).all()
        assert p_q.shape == (8, 3) and np.all(np.diff(p_q, axis=-1) >= -1e-6)
