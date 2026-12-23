"""MP-2D 3-state RMT spectral gating, ensemble member planning, and classification/regression aggregation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from .transforms import CatMode, NumSlot

NATIVE_QUANTILE_LEVELS = np.arange(1, 1000, dtype=np.float64) / 1000.0
_ENSEMBLE_SLOTS: tuple[NumSlot, ...] = ("identity", "power", "robust", "asinh")


@dataclass(frozen=True)
class MemberSpec:
    """Declarative specification for one ensemble member."""

    index: int
    group: str  # "orig" or "svd"
    cat_mode: CatMode
    num_slot: NumSlot
    seed: int


@dataclass(frozen=True)
class EnsemblePlan:
    """Complete label-free ensemble execution plan."""

    members: tuple[MemberSpec, ...]
    regime: str
    spectral_s: float
    w_svd: float


def compute_rmt_spectral_profile(df: pd.DataFrame) -> dict[str, float]:
    """Compute column-permutation-invariant RMT BBP spiked variance & effective-rank spectral profile."""
    n_orig, p_total = df.shape
    num_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    p_num_raw = len(num_cols)
    frac_num = p_num_raw / max(p_total, 1)
    gamma_orig = p_total / max(n_orig, 1)
    base = {
        "n_rows": float(n_orig),
        "n_cols": float(p_total),
        "n_num": float(p_num_raw),
        "frac_num": float(frac_num),
        "gamma": float(gamma_orig),
        "eta_bbp": 0.0,
        "c_spec": 0.0,
        "psi": 0.0,
    }
    if p_num_raw < 8 or n_orig < 10:
        return base

    if n_orig > 3000:
        rng = np.random.default_rng(0)
        idx = rng.choice(n_orig, size=3000, replace=False)
        xn = df.iloc[idx][num_cols].to_numpy(dtype=np.float32, copy=True)
    else:
        xn = df[num_cols].to_numpy(dtype=np.float32, copy=True)

    bad = ~np.isfinite(xn)
    if bad.any():
        xn[bad] = np.nan
        med = np.nanmedian(xn, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        r_idx, c_idx = np.where(bad)
        xn[r_idx, c_idx] = med[c_idx]

    mu = xn.mean(axis=0)
    sd = xn.std(axis=0)
    keep = sd > 1e-8
    xn = xn[:, keep]
    n, p = xn.shape
    base["n_num"] = float(p)
    if n < 5 or p < 4:
        return base

    xz = (xn - mu[keep]) / sd[keep]
    m = min(n, p)
    if m <= 350:
        sv = np.linalg.svd(xz, full_matrices=False, compute_uv=False).astype(np.float64)
    else:
        sv = TruncatedSVD(n_components=min(32, m - 1), random_state=0).fit(xz).singular_values_.astype(np.float64)

    lam = (sv**2) / n
    gamma_num = p / n
    lam_plus = (1.0 + math.sqrt(gamma_num)) ** 2
    sqrt_g = math.sqrt(gamma_num)
    bbp_var = 0.0
    for lj in lam:
        if lj > lam_plus:
            b = lj - 1.0 - gamma_num
            ell = 0.5 * (b + math.sqrt(max(0.0, b * b - 4.0 * gamma_num)))
            if ell > sqrt_g:
                c2 = max(0.0, (1.0 - gamma_num / (ell * ell)) / (1.0 + gamma_num / ell))
                bbp_var += c2 * lj

    eta_bbp = float(min(1.0, bbp_var / p))
    rem = max(0.0, p - float(lam.sum()))
    if len(lam) < m and rem > 1e-12:
        q = np.concatenate([lam, np.full(m - len(lam), rem / (m - len(lam)))]) / p
    else:
        q = lam / max(float(lam.sum()), 1e-12)
    q_pos = q[q > 1e-15]
    r_eff = math.exp(-float(np.sum(q_pos * np.log(q_pos))))
    c_spec = float(max(0.0, min(1.0, 1.0 - math.log(max(1.0, r_eff)) / math.log(max(2.0, m)))))
    psi = float(math.sqrt(max(0.0, eta_bbp * c_spec)) * frac_num)
    base["eta_bbp"] = eta_bbp
    base["c_spec"] = c_spec
    base["psi"] = psi
    return base


def rmt_spectral_strength(
    profile: dict[str, float],
    *,
    psi_lo: float = 0.65,
    psi_hi: float = 0.75,
    min_num_cols: int = 64,
) -> float:
    """Continuous RMT low-rank manifold strength s in [0, 1]."""
    if profile.get("n_num", 0.0) < float(min_num_cols):
        return 0.0
    return float(np.clip((profile.get("psi", 0.0) - psi_lo) / max(psi_hi - psi_lo, 1e-6), 0.0, 1.0))


def _plan_mp2d_allocation(
    df_train: pd.DataFrame,
    *,
    n_estimators: int = 16,
    w_svd_max: float = 0.75,
    gamma0: float = 1.0,
) -> tuple[int, int, int, int, str, float, float]:
    """Compute 3-state MP-2D RMT group counts ``(n_rand_cat, n_val_cat, n_freq_cat, n_svd, regime, spectral_strength, w_svd)``."""
    if n_estimators < 1:
        raise ValueError("n_estimators must be >= 1")
    profile = compute_rmt_spectral_profile(df_train)
    spectral_strength = rmt_spectral_strength(profile)
    gamma = float(profile.get("gamma", 0.0))
    base_svd_weight = 2.0 / 16.0
    damped_svd_weight = base_svd_weight / (1.0 + (gamma / max(gamma0, 1e-6)) ** 2)

    if n_estimators == 16:
        if spectral_strength > 1e-6:
            n_rand_cat, n_val_cat, n_freq_cat, n_svd = 4, 2, 2, 8
            regime = "smooth_manifold"
            w_svd = damped_svd_weight * (1.0 - spectral_strength) + w_svd_max * spectral_strength
        elif gamma > gamma0:
            n_rand_cat, n_val_cat, n_freq_cat, n_svd = 8, 4, 4, 0
            regime = "wide"
            w_svd = 0.0
        else:
            n_rand_cat, n_val_cat, n_freq_cat, n_svd = 8, 4, 2, 2
            regime = "standard"
            w_svd = base_svd_weight
    elif n_estimators < 4:
        n_rand_cat, n_val_cat, n_freq_cat, n_svd = n_estimators, 0, 0, 0
        regime = "wide" if (spectral_strength <= 1e-6 and gamma > gamma0) else "standard"
        w_svd = 0.0
    else:
        if spectral_strength > 1e-6:
            n_svd = max(1, round(n_estimators * 8 / 16))
            n_orig = n_estimators - n_svd
            n_rand_cat = max(1, round(n_orig * 4 / 8))
            n_val_cat = min(n_orig - n_rand_cat, max(0, round(n_orig * 2 / 8)))
            n_freq_cat = max(0, n_orig - n_rand_cat - n_val_cat)
            regime = "smooth_manifold"
            w_svd = damped_svd_weight * (1.0 - spectral_strength) + w_svd_max * spectral_strength
        elif gamma > gamma0:
            n_svd = 0
            n_rand_cat = max(1, round(n_estimators * 8 / 16))
            n_val_cat = min(n_estimators - n_rand_cat, max(0, round(n_estimators * 4 / 16)))
            n_freq_cat = max(0, n_estimators - n_rand_cat - n_val_cat)
            regime = "wide"
            w_svd = 0.0
        else:
            n_svd = max(0, round(n_estimators * 2 / 16))
            n_orig = n_estimators - n_svd
            n_rand_cat = max(1, round(n_orig * 8 / 14))
            n_val_cat = min(n_orig - n_rand_cat, max(0, round(n_orig * 4 / 14)))
            n_freq_cat = max(0, n_orig - n_rand_cat - n_val_cat)
            regime = "standard"
            w_svd = n_svd / n_estimators

    return n_rand_cat, n_val_cat, n_freq_cat, n_svd, regime, spectral_strength, w_svd


def build_classification_plan(
    df_train: pd.DataFrame,
    *,
    n_estimators: int = 16,
    random_state: int = 0,
    w_svd_max: float = 0.75,
    gamma0: float = 1.0,
) -> EnsemblePlan:
    """Build Thinkcat's 3-state MP-2D RMT spectral-gated classification ensemble plan (default 16 members).

    Uses per-group ``local_i % 4`` slot cycling (intentionally prioritizing ``identity`` and ``power``
    in smaller ``freq``/``svd`` groups, e.g. ``5:5:3:3`` for ``E=16`` standard regime), unlike
    :func:`build_regression_plan` which uses global ``idx % 4`` cycling (strict ``4:4:4:4``).
    """
    n_rand_cat, n_val_cat, n_freq_cat, n_svd, regime, spectral_strength, w_svd = _plan_mp2d_allocation(
        df_train, n_estimators=n_estimators, w_svd_max=w_svd_max, gamma0=gamma0
    )

    members: list[MemberSpec] = []
    idx = 0
    for group_name, cat_mode, count, seed_offset in (
        ("orig", "common_rand", n_rand_cat, 0),
        ("orig", "val", n_val_cat, 3001),
        ("orig", "freq", n_freq_cat, 4001),
        ("svd", "common_rand", n_svd, 9001),
    ):
        for local_i in range(count):
            members.append(
                MemberSpec(
                    index=idx,
                    group=group_name,
                    cat_mode=cat_mode,  # type: ignore[arg-type]
                    num_slot=_ENSEMBLE_SLOTS[local_i % len(_ENSEMBLE_SLOTS)],
                    seed=int(random_state) + seed_offset + local_i * 17,
                )
            )
            idx += 1

    return EnsemblePlan(members=tuple(members), regime=regime, spectral_s=spectral_strength, w_svd=w_svd)


def build_regression_plan(
    df_train: pd.DataFrame,
    *,
    n_estimators: int = 16,
    random_state: int = 0,
    w_svd_max: float = 0.75,
    gamma0: float = 1.0,
) -> EnsemblePlan:
    """Build Thinkcat's 3-state MP-2D RMT spectral-gated regression ensemble plan (default 16 members).

    Uses global 4-slot balanced cycling across all groups (exact ``4:4:4:4`` for ``E=16`` and
    ``2:2:2:2`` for ``E=8`` across ``identity``/``power``/``robust``/``asinh`` in every regime).
    """
    n_rand_cat, n_val_cat, n_freq_cat, n_svd, regime, spectral_strength, w_svd = _plan_mp2d_allocation(
        df_train, n_estimators=n_estimators, w_svd_max=w_svd_max, gamma0=gamma0
    )

    members: list[MemberSpec] = []
    idx = 0
    for group_name, cat_mode, count, seed_offset in (
        ("orig", "common_rand", n_rand_cat, 0),
        ("orig", "val", n_val_cat, 3001),
        ("orig", "freq", n_freq_cat, 4001),
        ("svd", "common_rand", n_svd, 9001),
    ):
        for local_i in range(count):
            members.append(
                MemberSpec(
                    index=idx,
                    group=group_name,
                    cat_mode=cat_mode,  # type: ignore[arg-type]
                    num_slot=_ENSEMBLE_SLOTS[idx % len(_ENSEMBLE_SLOTS)],
                    seed=int(random_state) + seed_offset + local_i * 17,
                )
            )
            idx += 1

    return EnsemblePlan(members=tuple(members), regime=regime, spectral_s=spectral_strength, w_svd=w_svd)


def _softmax_np(z: np.ndarray) -> np.ndarray:
    z64 = z.astype(np.float64, copy=False)
    z_shift = z64 - np.max(z64, axis=-1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-30)


def _clip_renorm(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1.0)
    return p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)


def _jsd_norm(probs_all: np.ndarray) -> np.ndarray:
    """Normalized Jensen-Shannon divergence across ensemble members [E, N, K] -> [N] in [0, 1]."""
    k = probs_all.shape[-1]
    if k <= 1 or probs_all.shape[0] <= 1:
        return np.zeros(probs_all.shape[1], dtype=np.float64)
    p_bar = _clip_renorm(probs_all.mean(axis=0))
    h_bar = -np.sum(p_bar * np.log(p_bar), axis=-1)
    p = np.clip(probs_all, 1e-15, 1.0)
    h_each = -np.sum(p * np.log(p), axis=-1).mean(axis=0)
    return np.clip((h_bar - h_each) / max(math.log(k), 1e-6), 0.0, 1.0)


def _member_logit_var(arr: np.ndarray) -> np.ndarray:
    """Per-sample ensemble variance of centered logits ``[E, N, K] -> [N, 1]`` for MacKay tempering."""
    c = arr - arr.mean(axis=-1, keepdims=True)
    if c.shape[0] <= 1:
        return np.zeros((c.shape[1], 1), dtype=np.float64)
    if c.shape[2] == 2:
        margin = c[:, :, 1] - c[:, :, 0]
        return np.var(margin, axis=0, ddof=1)[:, None]
    return np.var(c, axis=0, ddof=1).mean(axis=-1, keepdims=True)


def _weighted_trimmed_centered(
    arr: np.ndarray,
    trim_frac: float,
    *,
    gibbs_beta: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Order-statistic trimmed centered logits & probabilities with Gibbs entropy precision weights."""
    c = arr - arr.mean(axis=-1, keepdims=True)
    e, n, k_cls = c.shape
    probs = _clip_renorm(_softmax_np(c))

    if abs(gibbs_beta) < 1e-12 or e <= 1:
        k = int(e * trim_frac) if trim_frac > 0.0 else 0
        if 0 < 2 * k < e:
            z_agg = np.sort(c, axis=0)[k : e - k].mean(axis=0)
        else:
            z_agg = c.mean(axis=0)
        return z_agg, _clip_renorm(probs.mean(axis=0))

    entropy_nats = -np.sum(probs * np.log(probs), axis=-1)  # [E, N] in [0, log K]
    log_w = -gibbs_beta * entropy_nats
    log_w -= np.max(log_w, axis=0, keepdims=True)
    w_full = np.exp(log_w)
    w_full /= np.maximum(w_full.sum(axis=0, keepdims=True), 1e-12)

    k = int(e * trim_frac) if trim_frac > 0.0 else 0
    if 0 < 2 * k < e:
        order = np.argsort(c, axis=0)
        keep_ord = order[k : e - k]
        c_keep = np.take_along_axis(c, keep_ord, axis=0)
        w_bcast = np.broadcast_to(w_full[:, :, None], (e, n, k_cls))
        w_keep = np.take_along_axis(w_bcast, keep_ord, axis=0)
        agg_logits = np.sum(w_keep * c_keep, axis=0) / np.maximum(np.sum(w_keep, axis=0), 1e-12)
    else:
        agg_logits = np.sum(w_full[:, :, None] * c, axis=0)

    pooled_probs = _clip_renorm(np.sum(w_full[:, :, None] * probs, axis=0))
    return agg_logits, pooled_probs


def aggregate_classification(
    member_logits: np.ndarray,
    plan: EnsemblePlan,
    *,
    tau_lo: float = 0.15,
    tau_hi: float = 0.35,
    gibbs_beta: float = 0.50,
    mackay_lam: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-member logits ``[E, N, K]`` into ``(probabilities, combined_logits)``."""
    logits64 = member_logits.astype(np.float64, copy=False)
    n_cls = logits64.shape[-1]
    trim_frac = 0.10 if n_cls >= 3 else 0.0

    orig_idx = [m.index for m in plan.members if m.group == "orig"]
    svd_idx = [m.index for m in plan.members if m.group == "svd"]
    orig_l = logits64[orig_idx]

    if not svd_idx or plan.w_svd <= 1e-9:
        comb_logits, pooled_probs = _weighted_trimmed_centered(orig_l, trim_frac, gibbs_beta=gibbs_beta)
        var_ref = _member_logit_var(orig_l) if mackay_lam > 0.0 else None
    elif plan.regime == "standard":
        comb_logits, pooled_probs = _weighted_trimmed_centered(logits64, trim_frac, gibbs_beta=gibbs_beta)
        var_ref = _member_logit_var(logits64) if mackay_lam > 0.0 else None
    else:
        svd_l = logits64[svd_idx]
        w_svd = plan.w_svd
        orig_logits, orig_probs = _weighted_trimmed_centered(orig_l, trim_frac, gibbs_beta=gibbs_beta)
        svd_trim = 0.125 if (n_cls >= 3 and len(svd_idx) >= 8) else 0.0
        svd_logits, svd_probs = _weighted_trimmed_centered(svd_l, svd_trim, gibbs_beta=gibbs_beta)
        comb_logits = (1.0 - w_svd) * orig_logits + w_svd * svd_logits
        pooled_probs = _clip_renorm((1.0 - w_svd) * orig_probs + w_svd * svd_probs)
        var_ref = (
            (1.0 - w_svd) * _member_logit_var(orig_l) + w_svd * _member_logit_var(svd_l)
            if mackay_lam > 0.0
            else None
        )

    if mackay_lam > 0.0 and var_ref is not None:
        comb_logits = comb_logits / np.sqrt(1.0 + mackay_lam * np.maximum(var_ref, 0.0))

    logit_probs = _clip_renorm(_softmax_np(comb_logits))
    jsd = _jsd_norm(_softmax_np(orig_l))
    alpha = np.clip((jsd - tau_lo) / max(tau_hi - tau_lo, 1e-6), 0.0, 1.0)[:, None]
    probs = _clip_renorm((1.0 - alpha) * logit_probs + alpha * pooled_probs)
    return probs.astype(np.float64), comb_logits.astype(np.float64)


def _regression_precision_weights(q_sub: np.ndarray, prec_beta: float) -> np.ndarray:
    """Per-sample inverse-dispersion precision weights ``[E, N]`` from each member's quantile std."""
    e, n = q_sub.shape[0], q_sub.shape[1]
    if abs(prec_beta) < 1e-12 or e <= 1:
        return np.full((e, n), 1.0 / max(e, 1), dtype=np.float64)
    sp = np.maximum(np.std(q_sub, axis=-1), 1e-8)
    mean_sp = np.maximum(np.mean(sp, axis=0, keepdims=True), 1e-8)
    ratio = np.clip(sp / mean_sp, 0.1, 10.0)
    log_w = -prec_beta * np.log(ratio)
    log_w -= np.max(log_w, axis=0, keepdims=True)
    w = np.exp(log_w)
    return w / np.maximum(np.sum(w, axis=0, keepdims=True), 1e-12)


def _weighted_trimmed_1d(vals: np.ndarray, weights: np.ndarray, trim_fraction: float) -> np.ndarray:
    """Weighted order-statistic trimmed mean over axis=0 for ``vals [E, N]``, ``weights [E, N]``."""
    e = vals.shape[0]
    k = int(math.floor(e * trim_fraction / 2.0)) if trim_fraction > 0.0 else 0
    if 0 < 2 * k < e:
        order = np.argsort(vals, axis=0)
        keep = order[k : e - k]
        v_k = np.take_along_axis(vals, keep, axis=0)
        w_k = np.take_along_axis(weights, keep, axis=0)
        return np.sum(v_k * w_k, axis=0) / np.maximum(np.sum(w_k, axis=0), 1e-12)
    return np.sum(vals * weights, axis=0) / np.maximum(np.sum(weights, axis=0), 1e-12)


def _vertical_linear_pool_quantiles(q_sub: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact Vertical Linear Pool CDF inversion ``[E, N, Q] -> [N, Q]``.

    Inverts the mixture CDF ``F_mix(y) = sum_m w_{m,i} F_m(y)`` on the native quantile grid,
    guaranteeing strict monotonicity and proper epistemic uncertainty calibration.
    """
    e, n, nq = q_sub.shape
    if e <= 1:
        return q_sub[0].copy()
    p_grid = np.arange(1, nq + 1, dtype=np.float64) / float(nq + 1)
    out = np.empty((n, nq), dtype=np.float64)
    for i in range(n):
        vals = q_sub[:, i, :].reshape(-1)
        w = np.repeat(weights[:, i], nq)
        order = np.argsort(vals)
        v_s = vals[order]
        cdf = np.cumsum(w[order])
        cdf /= max(float(cdf[-1]), 1e-12)
        out[i] = np.interp(p_grid, cdf, v_s)
    return out


def _effective_regression_trim(n_total: int, trim_fraction: float | None) -> float:
    if trim_fraction is not None:
        return float(trim_fraction)
    return 0.2 if n_total >= 10 else 0.0


def aggregate_regression_point(
    member_quantiles: np.ndarray,
    plan: EnsemblePlan | None = None,
    *,
    prec_beta: float = 0.75,
    trim_fraction: float | None = None,
) -> np.ndarray:
    """Aggregate per-member quantiles ``[E, N, 999]`` into precision-weighted trimmed point means ``[N]``."""
    q = np.sort(member_quantiles.astype(np.float64, copy=False), axis=-1)
    means = q.mean(axis=-1)  # [E, N]
    eff_trim = _effective_regression_trim(q.shape[0], trim_fraction)

    if plan is None:
        w = _regression_precision_weights(q, prec_beta)
        return _weighted_trimmed_1d(means, w, eff_trim)

    orig_idx = [m.index for m in plan.members if m.group == "orig"]
    svd_idx = [m.index for m in plan.members if m.group == "svd"]
    if not svd_idx or plan.w_svd <= 1e-9:
        idx = orig_idx if orig_idx else list(range(q.shape[0]))
        w = _regression_precision_weights(q[idx], prec_beta)
        return _weighted_trimmed_1d(means[idx], w, eff_trim)
    if plan.regime == "standard":
        w = _regression_precision_weights(q, prec_beta)
        return _weighted_trimmed_1d(means, w, eff_trim)

    w_o = _regression_precision_weights(q[orig_idx], prec_beta)
    w_s = _regression_precision_weights(q[svd_idx], prec_beta)
    p_o = _weighted_trimmed_1d(means[orig_idx], w_o, eff_trim)
    p_s = _weighted_trimmed_1d(means[svd_idx], w_s, eff_trim)
    return (1.0 - plan.w_svd) * p_o + plan.w_svd * p_s


def aggregate_regression_quantiles(
    member_quantiles: np.ndarray,
    plan: EnsemblePlan | None = None,
    *,
    prec_beta: float = 0.75,
) -> np.ndarray:
    """Aggregate per-member native quantiles via precision-weighted Vertical Linear Pool CDF inversion."""
    q = np.sort(member_quantiles.astype(np.float64, copy=False), axis=-1)

    def _agg_single(q_sub: np.ndarray) -> np.ndarray:
        w = _regression_precision_weights(q_sub, prec_beta)
        return _vertical_linear_pool_quantiles(q_sub, w)

    if plan is None:
        return _agg_single(q)

    orig_idx = [m.index for m in plan.members if m.group == "orig"]
    svd_idx = [m.index for m in plan.members if m.group == "svd"]
    if not svd_idx or plan.w_svd <= 1e-9:
        return _agg_single(q[orig_idx] if orig_idx else q)
    if plan.regime == "standard":
        return _agg_single(q)

    w_o = _regression_precision_weights(q[orig_idx], prec_beta)
    w_s = _regression_precision_weights(q[svd_idx], prec_beta)
    q_comb = np.concatenate([q[orig_idx], q[svd_idx]], axis=0)
    w_comb = np.concatenate([(1.0 - plan.w_svd) * w_o, plan.w_svd * w_s], axis=0)
    return _vertical_linear_pool_quantiles(q_comb, w_comb)


def interpolate_quantiles(
    native_quantiles: np.ndarray,
    requested: list[float] | np.ndarray,
) -> np.ndarray:
    """Interpolate ``[N, Q]`` native quantiles (``1/(Q+1)..Q/(Q+1)``) to requested probabilities."""
    probs = np.asarray(requested, dtype=np.float64).reshape(-1)
    if probs.size == 0 or not np.isfinite(probs).all() or np.any((probs <= 0.0) | (probs >= 1.0)):
        raise ValueError("Requested quantiles must be finite values strictly in (0, 1)")
    nq = native_quantiles.shape[-1]
    levels = (
        NATIVE_QUANTILE_LEVELS
        if nq == NATIVE_QUANTILE_LEVELS.size
        else np.arange(1, nq + 1, dtype=np.float64) / float(nq + 1)
    )
    out = np.empty((native_quantiles.shape[0], probs.size), dtype=np.float64)
    for i in range(native_quantiles.shape[0]):
        out[i] = np.interp(probs, levels, native_quantiles[i])
    return out
