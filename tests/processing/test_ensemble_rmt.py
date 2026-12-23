"""MP-2D 3-state RMT spectral gate permutation invariance, ensemble planning, and aggregation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from thinkcat.v1_0.processing import (
    aggregate_classification,
    aggregate_regression_point,
    aggregate_regression_quantiles,
    build_classification_plan,
    build_regression_plan,
    compute_rmt_spectral_profile,
    rmt_spectral_strength,
)


def test_rmt_profile_is_column_permutation_invariant():
    rng = np.random.default_rng(0)
    t_grid = np.linspace(0.0, 6.0, 200)
    z = rng.normal(size=(150, 4))
    basis = np.stack([np.sin(t_grid), np.cos(t_grid), np.sin(2 * t_grid), np.exp(-0.5 * (t_grid - 3) ** 2)])
    mat = z @ basis + 0.02 * rng.normal(size=(150, 200))
    df = pd.DataFrame(mat, columns=[f"w_{i}" for i in range(200)])

    perm = rng.permutation(200)
    df_perm = df.iloc[:, perm]

    prof1 = compute_rmt_spectral_profile(df)
    prof2 = compute_rmt_spectral_profile(df_perm)
    assert abs(prof1["psi"] - prof2["psi"]) < 1e-6
    assert abs(prof1["eta_bbp"] - prof2["eta_bbp"]) < 1e-6
    assert rmt_spectral_strength(prof1) > 0.9


def test_mp2d_three_state_routing():
    rng = np.random.default_rng(42)
    # 1. Standard tabular (s == 0, gamma <= 1) -> 14 orig (8C+4V+2F) + 2 svd
    df_std = pd.DataFrame(rng.normal(size=(120, 12)), columns=[f"f_{i}" for i in range(12)])
    plan_std = build_classification_plan(df_std, n_estimators=16, random_state=0)
    assert plan_std.regime == "standard"
    assert len(plan_std.members) == 16
    assert sum(m.group == "orig" for m in plan_std.members) == 14
    assert sum(m.group == "svd" for m in plan_std.members) == 2
    assert abs(plan_std.w_svd - 0.125) < 1e-9

    # 2. High-dimensional isotropic wide table (s == 0, gamma > 1) -> 16 orig (8C+4V+4F) + 0 svd
    df_wide = pd.DataFrame(rng.normal(size=(60, 120)), columns=[f"g_{i}" for i in range(120)])
    plan_wide = build_classification_plan(df_wide, n_estimators=16, random_state=0)
    assert plan_wide.regime == "wide"
    assert len(plan_wide.members) == 16
    assert sum(m.group == "orig" for m in plan_wide.members) == 16
    assert sum(m.group == "svd" for m in plan_wide.members) == 0
    assert plan_wide.w_svd == 0.0

    # 3. Smooth low-rank manifold (s > 0) -> 8 orig (4C+2V+2F) + 8 svd
    t_grid = np.linspace(0.0, 6.0, 250)
    z = rng.normal(size=(150, 3))
    basis = np.stack([np.sin(t_grid), np.cos(t_grid), np.sin(2 * t_grid)])
    df_man = pd.DataFrame(z @ basis + 0.01 * rng.normal(size=(150, 250)), columns=[f"s_{i}" for i in range(250)])
    plan_man = build_classification_plan(df_man, n_estimators=16, random_state=0)
    assert plan_man.regime == "smooth_manifold"
    assert len(plan_man.members) == 16
    assert sum(m.group == "orig" for m in plan_man.members) == 8
    assert sum(m.group == "svd" for m in plan_man.members) == 8
    assert 0.65 < plan_man.w_svd <= 0.75


def test_trim_gibbs_mackay_jsd_aggregation():
    rng = np.random.default_rng(3)
    df_std = pd.DataFrame(rng.normal(size=(60, 6)), columns=[f"f_{i}" for i in range(6)])
    df_wide = pd.DataFrame(rng.normal(size=(60, 120)), columns=[f"g_{i}" for i in range(120)])
    t_grid = np.linspace(0.0, 6.0, 250)
    z = rng.normal(size=(150, 3))
    basis = np.stack([np.sin(t_grid), np.cos(t_grid), np.sin(2 * t_grid)])
    df_man = pd.DataFrame(z @ basis + 0.01 * rng.normal(size=(150, 250)), columns=[f"s_{i}" for i in range(250)])

    for df, n_cls in ((df_std, 2), (df_std, 4), (df_wide, 2), (df_man, 5)):
        plan = build_classification_plan(df, n_estimators=16, random_state=0)
        logits = rng.normal(size=(16, 20, n_cls))
        probs, comb = aggregate_classification(logits, plan)
        assert probs.shape == (20, n_cls) and comb.shape == (20, n_cls)
        assert np.isfinite(probs).all() and np.isfinite(comb).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Edge case: n_estimators=1 must not divide by zero in ddof=1 variance
    plan_1 = build_classification_plan(df_std, n_estimators=1, random_state=0)
    probs_1, comb_1 = aggregate_classification(rng.normal(size=(1, 10, 3)), plan_1)
    assert np.isfinite(probs_1).all() and np.isfinite(comb_1).all()
    assert np.allclose(probs_1.sum(axis=1), 1.0, atol=1e-6)

    # Arbitrary non-16 n_estimators must always sum to exact n_estimators
    for n_est in (1, 2, 3, 4, 5, 8, 12, 24):
        for df in (df_std, df_wide, df_man):
            p = build_classification_plan(df, n_estimators=n_est, random_state=0)
            assert len(p.members) == n_est


def test_svd_group_chunk_cap_is_four():
    from thinkcat.v1_0.estimators import _group_chunk_cap

    assert _group_chunk_cap(500, 1000, 3, 500, "common_rand", group="svd") == 4
    assert _group_chunk_cap(500, 1000, 3, 500, "common_rand", group="orig") == 8
    assert _group_chunk_cap(500, 1000, 3, 500, "freq", group="orig") == 4


def test_regression_mp2d_three_state_routing_and_aggregation():
    rng = np.random.default_rng(7)
    df_std = pd.DataFrame(rng.normal(size=(120, 12)), columns=[f"f_{i}" for i in range(12)])
    df_wide = pd.DataFrame(rng.normal(size=(60, 120)), columns=[f"g_{i}" for i in range(120)])
    t_grid = np.linspace(0.0, 6.0, 250)
    z = rng.normal(size=(150, 3))
    basis = np.stack([np.sin(t_grid), np.cos(t_grid), np.sin(2 * t_grid)])
    df_man = pd.DataFrame(z @ basis + 0.01 * rng.normal(size=(150, 250)), columns=[f"s_{i}" for i in range(250)])

    valid_slots = {"identity", "power", "robust", "asinh"}
    for df, expected_regime, expected_svd in (
        (df_std, "standard", 2),
        (df_wide, "wide", 0),
        (df_man, "smooth_manifold", 8),
    ):
        plan = build_regression_plan(df, n_estimators=16, random_state=0)
        assert plan.regime == expected_regime
        assert len(plan.members) == 16
        assert sum(m.group == "svd" for m in plan.members) == expected_svd
        assert {m.num_slot for m in plan.members} == valid_slots
        assert {"common_rand", "val", "freq"}.issubset({m.cat_mode for m in plan.members})

        # Monotonicity preserved under RMT-weighted Vertical Linear Pool quantile aggregation
        member_q = np.cumsum(np.abs(rng.normal(size=(16, 10, 999))), axis=-1)
        agg = aggregate_regression_quantiles(member_q, plan=plan)
        assert agg.shape == (10, 999)
        assert np.isfinite(agg).all()
        assert np.all(np.diff(agg, axis=-1) >= -1e-9)

        # Point prediction path matches shape & finiteness
        pt = aggregate_regression_point(member_q, plan=plan)
        assert pt.shape == (10,) and np.isfinite(pt).all()


def test_regression_global4_balance_and_scheme_a_precision_weighting():
    from collections import Counter

    rng = np.random.default_rng(19)
    df_std = pd.DataFrame(rng.normal(size=(120, 12)), columns=[f"f_{i}" for i in range(12)])
    df_wide = pd.DataFrame(rng.normal(size=(60, 120)), columns=[f"g_{i}" for i in range(120)])
    t_grid = np.linspace(0.0, 6.0, 250)
    z = rng.normal(size=(150, 3))
    basis = np.stack([np.sin(t_grid), np.cos(t_grid), np.sin(2 * t_grid)])
    df_man = pd.DataFrame(z @ basis + 0.01 * rng.normal(size=(150, 250)), columns=[f"s_{i}" for i in range(250)])

    # Global 4-slot balanced cycling: exact 4:4:4:4 for E=16 and 2:2:2:2 for E=8 in EVERY regime
    for n_est, per_slot in ((16, 4), (8, 2)):
        for df in (df_std, df_wide, df_man):
            plan = build_regression_plan(df, n_estimators=n_est, random_state=0)
            counts = Counter(m.num_slot for m in plan.members)
            assert dict(counts) == {
                "identity": per_slot,
                "power": per_slot,
                "robust": per_slot,
                "asinh": per_slot,
            }

    # Scheme A precision weighting: sharper (lower-std) member receives strictly higher weight
    taus = np.linspace(-1.0, 1.0, 999)
    q_sharp = 10.0 + 0.2 * taus  # mean=10, narrow std
    q_noisy = 0.0 + 4.0 * taus   # mean=0, wide std
    stacked = np.stack([q_sharp[None, :], q_noisy[None, :]], axis=0)  # [2, 1, 999]
    pt_prec = aggregate_regression_point(stacked, plan=None, prec_beta=0.75, trim_fraction=0.0)
    pt_unif = aggregate_regression_point(stacked, plan=None, prec_beta=0.0, trim_fraction=0.0)
    assert abs(pt_unif[0] - 5.0) < 1e-9
    assert pt_prec[0] > 7.5  # pulled strongly toward sharper member (10.0)

    # Vertical Linear Pool preserves monotonicity and matches weighted mixture expectation when trim=0
    q_vpool = aggregate_regression_quantiles(stacked, plan=None, prec_beta=0.75)
    assert q_vpool.shape == (1, 999)
    assert np.all(np.diff(q_vpool, axis=-1) >= -1e-9)
    assert abs(q_vpool.mean() - pt_prec[0]) < 0.05
