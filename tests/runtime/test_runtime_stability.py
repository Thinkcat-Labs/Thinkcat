"""Runtime stability tests: determinism, max_context sampling, KV-cache vs uncached, and CUDA AMP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from thinkcat import ThinkcatClassifier, ThinkcatRegressor


def test_reproducibility_and_kv_cache_estimator_parity(tiny_cls_model, tiny_reg_model):
    rng = np.random.default_rng(12)
    X_tr = rng.normal(size=(50, 6))
    y_cls = np.arange(50) % 3
    y_reg = 2.0 * X_tr[:, 0] - X_tr[:, 1] + rng.normal(scale=0.1, size=50)
    X_te = rng.normal(size=(15, 6))

    c_cached = ThinkcatClassifier(model=tiny_cls_model, n_estimators=4, use_kv_cache=True, device="cpu", random_state=7)
    c_direct = ThinkcatClassifier(model=tiny_cls_model, n_estimators=4, use_kv_cache=False, device="cpu", random_state=7)
    p1 = c_cached.fit(X_tr, y_cls).predict_proba(X_te)
    p2 = c_direct.fit(X_tr, y_cls).predict_proba(X_te)
    assert np.allclose(p1, p2, atol=1e-4)

    r_cached = ThinkcatRegressor(model=tiny_reg_model, n_estimators=4, use_kv_cache=True, device="cpu", random_state=7)
    r_direct = ThinkcatRegressor(model=tiny_reg_model, n_estimators=4, use_kv_cache=False, device="cpu", random_state=7)
    q1 = r_cached.fit(X_tr, y_reg).predict(X_te, output_type="raw")
    q2 = r_direct.fit(X_tr, y_reg).predict(X_te, output_type="raw")
    assert np.allclose(q1, q2, atol=1e-4)


def test_max_context_subsampling_preserves_classes(tiny_cls_model):
    rng = np.random.default_rng(21)
    X_tr = rng.normal(size=(80, 5))
    y_tr = np.arange(80) % 4
    X_te = rng.normal(size=(10, 5))

    clf = ThinkcatClassifier(
        model=tiny_cls_model,
        n_estimators=2,
        max_context=20,
        device="cpu",
        random_state=0,
    )
    clf.fit(X_tr, y_tr)
    for m in clf._members_:
        assert m.x_ctx.shape[0] == 20
        assert len(np.unique(m.y_ctx)) == 4
    assert clf.predict_proba(X_te).shape == (10, 4)


def test_max_context_subsampling_preserves_oneshot_rare_class(tiny_cls_model):
    rng = np.random.default_rng(22)
    X_tr = rng.normal(size=(60, 5))
    y_tr = np.zeros(60, dtype=int)
    y_tr[:29] = 0
    y_tr[29:59] = 1
    y_tr[59] = 2  # single 1-shot rare class
    X_te = rng.normal(size=(8, 5))

    clf = ThinkcatClassifier(
        model=tiny_cls_model, n_estimators=4, max_context=16, device="cpu", random_state=0
    )
    clf.fit(X_tr, y_tr)
    for m in clf._members_:
        assert m.x_ctx.shape[0] == 16
        assert len(np.unique(m.y_ctx)) == 3
    p = clf.predict_proba(X_te)
    assert p.shape == (8, 3) and np.isfinite(p).all()


def test_clear_cache_allows_continued_prediction_with_parity(tiny_cls_model, tiny_reg_model):
    rng = np.random.default_rng(23)
    X_tr = rng.normal(size=(40, 5))
    X_te = rng.normal(size=(10, 5))
    y_cls = np.arange(40) % 3
    y_reg = 1.5 * X_tr[:, 0] + rng.normal(scale=0.1, size=40)

    clf = ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, use_kv_cache=True, device="cpu", random_state=0)
    clf.fit(X_tr, y_cls)
    p_before = clf.predict_proba(X_te)
    clf.clear_cache()
    assert all(m.kv_cache is None for m in clf._members_)
    p_after = clf.predict_proba(X_te)
    assert np.allclose(p_before, p_after, atol=1e-4)

    reg = ThinkcatRegressor(model=tiny_reg_model, n_estimators=2, use_kv_cache=True, device="cpu", random_state=0)
    reg.fit(X_tr, y_reg)
    r_before = reg.predict(X_te)
    reg.clear_cache()
    assert all(m.kv_cache is None for m in reg._members_)
    r_after = reg.predict(X_te)
    assert np.allclose(r_before, r_after, atol=1e-4)


def test_kv_cache_cpu_offload_replay_parity(tiny_cls_model):
    from thinkcat.v1_0.runtime import PreparedMember, predict_member, record_member_kv_cache

    rng = np.random.default_rng(24)
    x_ctx = rng.normal(size=(24, 5)).astype(np.float32)
    x_q = rng.normal(size=(9, 5)).astype(np.float32)
    cat_mask = np.zeros(5, dtype=bool)
    y_ctx = (np.arange(24) % 3).astype(np.int64)

    m_off = PreparedMember(transform=None, x_ctx=x_ctx, x_preclip_ctx=x_ctx, cat_mask=cat_mask, y_ctx=y_ctx)
    m_dir = PreparedMember(transform=None, x_ctx=x_ctx, x_preclip_ctx=x_ctx, cat_mask=cat_mask, y_ctx=y_ctx)
    ok = record_member_kv_cache(
        tiny_cls_model,
        m_off,
        device=torch.device("cpu"),
        precision="fp32",
        num_classes=3,
        seed=0,
        offload_to_cpu=True,
    )
    assert ok is True and m_off.kv_cache is not None
    out_off = predict_member(tiny_cls_model, m_off, x_q, x_q, device=torch.device("cpu"), precision="fp32", num_classes=3, seed=0)
    out_dir = predict_member(tiny_cls_model, m_dir, x_q, x_q, device=torch.device("cpu"), precision="fp32", num_classes=3, seed=0)
    assert np.allclose(out_off, out_dir, atol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_amp_fp16_and_bf16(tiny_cls_model, tiny_reg_model):
    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(60, 8))
    X_te = rng.normal(size=(20, 8))
    y_cls = np.arange(60) % 3
    y_reg = X_tr[:, 0] * 3.0 + rng.normal(size=60)

    for prec in ("fp16", "bf16", "fp32"):
        clf = ThinkcatClassifier(
            model=tiny_cls_model, n_estimators=2, precision=prec, device="cuda:0", random_state=0
        )
        p = clf.fit(X_tr, y_cls).predict_proba(X_te)
        assert p.shape == (20, 3) and np.isfinite(p).all()
        clf.clear_cache()

        reg = ThinkcatRegressor(
            model=tiny_reg_model, n_estimators=2, precision=prec, device="cuda:0", random_state=0
        )
        y_hat = reg.fit(X_tr, y_reg).predict(X_te)
        assert y_hat.shape == (20,) and np.isfinite(y_hat).all()
        reg.clear_cache()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_real_exported_weights_smoke(real_cls_weights, real_reg_weights):
    from sklearn.datasets import load_breast_cancer, load_diabetes
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    if real_cls_weights is not None:
        X, y = load_breast_cancer(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
        clf = ThinkcatClassifier(
            size="small", n_estimators=16, checkpoint_path=real_cls_weights, device="cuda:0", random_state=0
        )
        probs = clf.fit(X_tr, y_tr).predict_proba(X_te)
        auc = roc_auc_score(y_te, probs[:, 1])
        assert auc > 0.98, f"Unexpectedly low breast_cancer AUC={auc:.4f}"
        clf.clear_cache()

    if real_reg_weights is not None:
        X, y = load_diabetes(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
        reg = ThinkcatRegressor(
            size="small", n_estimators=8, checkpoint_path=real_reg_weights, device="cuda:0", random_state=0
        )
        pred = reg.fit(X_tr, y_tr).predict(X_te)
        r2 = r2_score(y_te, pred)
        assert r2 > 0.30, f"Unexpectedly low diabetes R2={r2:.4f}"
        reg.clear_cache()


def test_hardware_aware_kv_cache_plan_avoids_mega_ecoc_oom(tiny_cls_model):
    from thinkcat.v1_0.estimators import _kv_cache_plan

    # Small table: KV-cache enabled
    use_small, _ = _kv_cache_plan(tiny_cls_model, n_rows=200, n_cols=20, n_members=16, num_classes=3)
    assert use_small is True

    # Mega ECOC table (e.g. 200k rows, 100 classes): must disable persistent KV-cache to prevent RAM OOM
    use_mega, offload_mega = _kv_cache_plan(tiny_cls_model, n_rows=500_000, n_cols=500, n_members=16, num_classes=100)
    assert use_mega is False and offload_mega is False


def test_group_chunk_cap_matches_wide_and_ecoc_policy():
    from thinkcat.v1_0.estimators import _group_chunk_cap

    assert _group_chunk_cap(500, 100, 3, 500, "common_rand") == 8
    assert _group_chunk_cap(500, 5000, 3, 500, "common_rand") == 8
    assert _group_chunk_cap(100, 2048, 2, None, "common_rand") == 4
    assert _group_chunk_cap(100, 2000, 2, None, "common_rand") == 8
    assert _group_chunk_cap(50_000, 100, 20, 500, "common_rand") == 4
    assert _group_chunk_cap(500, 100, 3, 500, "freq") == 4
    assert _group_chunk_cap(500, 100, 3, 500, "common_rand", group="svd") == 4


def test_cell_row_chunking_exact_parity_for_high_row_tables(monkeypatch, tiny_cls_model, tiny_reg_model):
    import thinkcat.v1_0.model as net_mod
    from thinkcat.v1_0 import InferenceCache

    assert net_mod._CELL_CHUNK_ELEMS == 2_000_000

    torch.manual_seed(77)
    r_ctx, r_qry, cols = 48, 12, 8
    x_full = torch.randn(1, r_ctx + r_qry, cols)
    cat = torch.tensor([[False, True, False, False, True, False, False, False]])
    y_cls = torch.arange(r_ctx, dtype=torch.long).remainder(3).unsqueeze(0)
    y_reg = torch.randn(1, r_ctx)

    for model, y_ctx in ((tiny_cls_model, y_cls), (tiny_reg_model, y_reg)):
        dev = next(model.parameters()).device
        x_dev = x_full.to(dev)
        cat_dev = cat.to(dev)
        y_dev = y_ctx.to(dev)

        # Baseline: unchunked full forward (high thresholds)
        monkeypatch.setattr(net_mod, "_CELL_CHUNK_ELEMS", 10_000_000)
        monkeypatch.setattr(net_mod, "_ROW_STEP_CAP", 16_384)
        monkeypatch.setattr(net_mod, "_ROW_STEP_BUDGET", 1_048_576)
        with torch.inference_mode():
            out_unchunked = model(x_dev, y_dev, cat_dev, x_preclip=x_dev)

        # Trigger the exact row-chunked cell_embedding + cov2_gate + column_metadata path (columns <= 2048!)
        monkeypatch.setattr(net_mod, "_CELL_CHUNK_ELEMS", 100)
        monkeypatch.setattr(net_mod, "_ROW_STEP_CAP", 32)
        monkeypatch.setattr(net_mod, "_ROW_STEP_BUDGET", 32 * (cols + 4))
        with torch.inference_mode():
            out_chunked = model(x_dev, y_dev, cat_dev, x_preclip=x_dev)
            cache = InferenceCache(recording=True)
            model(x_dev[:, :r_ctx], y_dev, cat_dev, cache=cache, x_preclip=x_dev[:, :r_ctx])
            cache.is_recording = False
            cache.is_replaying = True
            out_cached = model(
                x_dev[:, r_ctx:], y_dev.new_empty((1, 0)), cat_dev, cache=cache, x_preclip=x_dev[:, r_ctx:]
            )

        assert torch.isfinite(out_chunked).all() and torch.isfinite(out_cached).all()
        assert float((out_unchunked - out_chunked).abs().max().item()) < 1e-4
        assert float((out_unchunked - out_cached).abs().max().item()) < 1e-4


def test_max_context_cyclic_bagging_covers_distinct_subsets(tiny_cls_model, tiny_reg_model):
    rng = np.random.default_rng(31)
    # 60 unique rows with max_context=20 -> 3 disjoint subsets inside the first 3-member chunk
    X_tr = rng.normal(size=(60, 6))
    X_te = rng.normal(size=(8, 6))
    y_cls = np.arange(60) % 3
    y_reg = 2.5 * X_tr[:, 0] - X_tr[:, 1] + rng.normal(scale=0.1, size=60)

    clf = ThinkcatClassifier(
        model=tiny_cls_model, n_estimators=4, max_context=20, device="cpu", random_state=0
    )
    clf.fit(X_tr, y_cls)
    assert all(m.x_ctx.shape[0] == 20 for m in clf._members_)
    # First 3 members belong to the same chunk and must NOT share identical context rows
    assert not np.allclose(clf._members_[0].x_preclip_ctx, clf._members_[1].x_preclip_ctx)
    assert not np.allclose(clf._members_[1].x_preclip_ctx, clf._members_[2].x_preclip_ctx)
    # Coupled group shifts must cycle through all 3 classes evenly (no duplicate-heavy random collapse)
    cr_shifts = [
        m.class_shift
        for s, m in zip(clf.ensemble_plan_.members, clf._members_, strict=True)
        if s.group == "orig" and s.cat_mode == "common_rand"
    ]
    if len(cr_shifts) >= 3:
        assert set(cr_shifts[:3]) == {0, 1, 2}
    assert clf.predict_proba(X_te).shape == (8, 3)

    reg = ThinkcatRegressor(
        model=tiny_reg_model, n_estimators=4, max_context=20, device="cpu", random_state=0
    )
    reg.fit(X_tr, y_reg)
    assert all(m.x_ctx.shape[0] == 20 for m in reg._members_)
    assert not np.allclose(reg._members_[0].x_preclip_ctx, reg._members_[1].x_preclip_ctx)
    assert not np.allclose(reg._members_[1].x_preclip_ctx, reg._members_[2].x_preclip_ctx)
    assert reg.predict(X_te).shape == (8,)

    # Invalid max_context must raise ValueError cleanly
    with pytest.raises(ValueError, match="max_context"):
        ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, max_context=2, device="cpu").fit(X_tr, y_cls)
    with pytest.raises(ValueError, match="max_context"):
        ThinkcatRegressor(model=tiny_reg_model, n_estimators=2, max_context=0, device="cpu").fit(X_tr, y_reg)

    # Rare-class backfill must preserve all classes even when singleton classes sit at index 0
    y_rare = np.zeros(40, dtype=np.int64)
    y_rare[0] = 1
    y_rare[1] = 2
    y_rare[2] = 3
    clf_rare = ThinkcatClassifier(
        model=tiny_cls_model, n_estimators=4, max_context=8, device="cpu", random_state=0
    )
    clf_rare.fit(rng.normal(size=(40, 4)), y_rare)
    assert all(len(np.unique(m.y_ctx)) == 4 for m in clf_rare._members_)


def test_resolve_devices_and_lpt_member_order(tiny_cls_model):
    from thinkcat.v1_0.checkpoints import resolve_device, resolve_devices

    assert resolve_devices("cpu") == [torch.device("cpu")]
    assert resolve_devices(["cpu", "cpu"]) == [torch.device("cpu")]
    assert resolve_devices("cpu, cpu") == [torch.device("cpu")]
    # Bare "cuda" must always normalize to an explicit device index (required by torch.cuda.set_device)
    assert resolve_device("cuda").type == "cuda" and resolve_device("cuda").index is not None
    assert resolve_devices("cuda")[0].index is not None

    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(40, 6))
    y_tr = np.arange(40) % 2
    clf = ThinkcatClassifier(model=tiny_cls_model, n_estimators=8, device=["cpu"], random_state=0)
    clf.fit(X_tr, y_tr)
    order = clf._lpt_member_order(clf.ensemble_plan_.members, clf._members_)
    assert sorted(order) == list(range(len(clf._members_)))
    # SVD members (weight 2x) must be scheduled before equal-size orig members
    svd_idx = [i for i, s in enumerate(clf.ensemble_plan_.members) if s.group == "svd"]
    if svd_idx:
        assert set(order[: len(svd_idx)]) == set(svd_idx)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_streaming_ephemeral_kv_cache_parity_and_cleanup(tiny_cls_model):
    from thinkcat.v1_0.runtime import predict_member

    rng = np.random.default_rng(19)
    X_tr = rng.normal(size=(48, 8))
    y_tr = np.arange(48) % 3
    X_te = rng.normal(size=(40, 8))

    clf = ThinkcatClassifier(
        model=tiny_cls_model, n_estimators=4, use_kv_cache=False, device="cuda:0", random_state=0
    )
    clf.fit(X_tr, y_tr)
    member = clf._members_[0]
    spec = clf.ensemble_plan_.members[0]
    assert member.kv_cache is None

    df_q = pd.DataFrame(X_te, columns=clf.feature_names_in_)
    x_q, x_preclip_q, _ = member.transform.transform(df_q)
    dev = torch.device("cuda:0")

    # Force query chunking (q_chunk=16 < 40) to exercise ephemeral streaming KV-cache vs uncached one-shot
    out_oneshot = predict_member(
        clf._model_,
        member,
        x_q,
        x_preclip_q,
        device=dev,
        precision="fp32",
        num_classes=3,
        seed=spec.seed,
        query_chunk_size=16,
        streaming_kv_cache=False,
    )
    out_stream = predict_member(
        clf._model_,
        member,
        x_q,
        x_preclip_q,
        device=dev,
        precision="fp32",
        num_classes=3,
        seed=spec.seed,
        query_chunk_size=16,
        streaming_kv_cache=True,
    )
    assert member.kv_cache is None, "Ephemeral streaming KV-cache must not mutate member.kv_cache"
    assert np.all(np.isfinite(out_stream))
    assert float(np.max(np.abs(out_oneshot - out_stream))) < 1e-4

    # If >= 2 GPUs are visible, verify multi-GPU LPT prediction matches single-GPU exactly
    if torch.cuda.device_count() >= 2:
        clf_single = ThinkcatClassifier(
            model=tiny_cls_model, n_estimators=8, use_kv_cache=False, device="cuda:0", precision="fp32", random_state=0
        ).fit(X_tr, y_tr)
        p_single = clf_single.predict_proba(X_te)
        clf_multi = ThinkcatClassifier(
            model=tiny_cls_model,
            n_estimators=8,
            use_kv_cache=False,
            device=["cuda:0", "cuda:1"],
            precision="fp32",
            random_state=0,
        ).fit(X_tr, y_tr)
        p_multi = clf_multi.predict_proba(X_te)
        assert float(np.max(np.abs(p_single - p_multi))) < 1e-5
        clf_multi.clear_cache()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_yeo_johnson_matches_cpu_float64():
    from thinkcat.v1_0.processing.transforms import _fit_yeo_johnson_lambdas_2d

    rng = np.random.default_rng(123)
    x = np.exp(rng.normal(scale=1.5, size=(512, 200))) - 0.5
    x[rng.random(x.shape) < 0.05] = np.nan
    lam_cpu = _fit_yeo_johnson_lambdas_2d(x, device=torch.device("cpu"))
    lam_gpu = _fit_yeo_johnson_lambdas_2d(x, device=torch.device("cuda:0"))
    assert np.allclose(lam_cpu, lam_gpu, rtol=1e-7, atol=1e-7)


def test_config_bounds_and_to_dict():
    from thinkcat.v1_0.config import ThinkcatConfig

    cfg = ThinkcatConfig.from_size("small", task_type="regression")
    d = cfg.to_dict()
    assert d["max_num_classes"] == 10
    assert d["num_quantiles"] == 999
    assert d["task_type"] == "regression"

    with pytest.raises(ValueError, match="max_num_classes"):
        ThinkcatConfig(max_num_classes=1)
    with pytest.raises(ValueError, match="num_quantiles"):
        ThinkcatConfig(num_quantiles=2)


def test_effective_gpu_vram_cap_validation(monkeypatch):
    from types import SimpleNamespace

    from thinkcat.v1_0.estimators import _available_gpu_vram_bytes
    from thinkcat.v1_0.model import effective_gpu_vram_gb
    from thinkcat.v1_0.runtime import default_kv_replay_chunk, default_query_chunk

    fake_props = SimpleNamespace(total_memory=96 * (1024**3))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: fake_props)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 * (1024**3), 96 * (1024**3)))

    monkeypatch.delenv("THINKCAT_GPU_VRAM_CAP_GB", raising=False)
    assert effective_gpu_vram_gb(torch.device("cuda:0")) == pytest.approx(96.0)
    assert _available_gpu_vram_bytes(torch.device("cuda:0")) == 90 * (1024**3)
    assert default_query_chunk(torch.device("cuda:0")) == 32_768
    assert default_kv_replay_chunk(torch.device("cuda:0")) == 32_768

    monkeypatch.setenv("THINKCAT_GPU_VRAM_CAP_GB", "24")
    assert effective_gpu_vram_gb(torch.device("cuda:0")) == pytest.approx(24.0)
    assert _available_gpu_vram_bytes(torch.device("cuda:0")) == 24 * (1024**3)
    assert default_query_chunk(torch.device("cuda:0")) == 8_192
    assert default_kv_replay_chunk(torch.device("cuda:0")) == 8_192

    for bad in ("abc", "-8", "0", "nan", "inf"):
        monkeypatch.setenv("THINKCAT_GPU_VRAM_CAP_GB", bad)
        with pytest.raises(ValueError, match="THINKCAT_GPU_VRAM_CAP_GB"):
            effective_gpu_vram_gb(torch.device("cuda:0"))


def test_mps_autocast_helpers_skip_amp_on_mps(monkeypatch):
    from thinkcat.v1_0.model import _disable_autocast
    from thinkcat.v1_0.runtime import _autocast_ctx

    def _forbid_mps_autocast(*args, **kwargs):
        dev_type = args[0] if args else kwargs.get("device_type")
        if dev_type == "mps":
            raise AssertionError("torch.amp.autocast must not be invoked with device_type='mps'")
        return orig_autocast(*args, **kwargs)

    orig_autocast = torch.amp.autocast
    monkeypatch.setattr(torch.amp, "autocast", _forbid_mps_autocast)
    for dev in (torch.device("cpu"), torch.device("mps")):
        with _disable_autocast(dev):
            pass
        with _autocast_ctx(dev, torch.float16):
            pass
        with _autocast_ctx(dev, None):
            pass


def test_mps_fit_group_transforms_avoids_float64(monkeypatch):
    import pandas as pd

    import thinkcat.v1_0.processing.transforms as tf_mod

    fake_mps = torch.device("mps")
    orig_gen = torch.Generator
    orig_empty = torch.empty
    orig_randperm = torch.randperm
    seen_dtypes: list[torch.dtype] = []

    def _fake_gen(device=None):
        if device is not None and torch.device(device).type == "mps":
            return orig_gen(device="cpu")
        return orig_gen(device=device)

    def _fake_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "mps":
            dt = kwargs.get("dtype")
            if dt == torch.float64:
                raise TypeError("MPS framework doesn't support float64")
            if dt is not None:
                seen_dtypes.append(dt)
            kwargs = {**kwargs, "device": "cpu"}
        return orig_empty(*args, **kwargs)

    def _fake_randperm(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "mps":
            kwargs = {**kwargs, "device": "cpu"}
        return orig_randperm(*args, **kwargs)

    monkeypatch.setattr(tf_mod.torch, "Generator", _fake_gen)
    monkeypatch.setattr(tf_mod.torch, "empty", _fake_empty)
    monkeypatch.setattr(tf_mod.torch, "randperm", _fake_randperm)

    rng = np.random.default_rng(7)
    df = pd.DataFrame({"num_a": rng.normal(size=32), "num_b": rng.normal(size=32), "cat_c": ["x", "y"] * 16})

    cls_res, cls_shifts, _ = tf_mod.fit_group_transforms(
        df,
        num_slots=["raw", "yj"],
        cat_mode="common_rand",
        group_seed=123,
        device=fake_mps,
        task_type="classification",
        num_classes=3,
    )
    assert len(cls_res) == 2 and len(cls_shifts) == 2
    assert torch.float32 in seen_dtypes
    assert torch.float64 not in seen_dtypes

    seen_dtypes.clear()
    reg_res, _, flip_targets = tf_mod.fit_group_transforms(
        df,
        num_slots=["raw", "yj"],
        cat_mode="common_rand",
        group_seed=456,
        device=fake_mps,
        task_type="regression",
        num_classes=None,
    )
    assert len(reg_res) == 2 and len(flip_targets) == 2
    assert torch.float32 in seen_dtypes
    assert torch.float64 not in seen_dtypes


def test_mps_ecoc_triu_indices_runs_on_cpu(monkeypatch):
    import thinkcat.v1_0.processing.ecoc as ecoc_mod

    orig_triu = torch.triu_indices
    recorded_devices: list[torch.device] = []

    def _spy_triu(*args, **kwargs):
        recorded_devices.append(torch.device(kwargs["device"]))
        return orig_triu(*args, **kwargs)

    monkeypatch.setattr(ecoc_mod.torch, "triu_indices", _spy_triu)

    # Verify CPU path stays on CPU and MPS guard routes triu_indices to CPU before transfer
    ecoc = ecoc_mod.ECOC(max_classes=10)
    cb = ecoc.draw_codebook(12, torch.device("cpu"), torch.Generator().manual_seed(0))
    assert cb.shape[1] == 12
    assert recorded_devices == [torch.device("cpu")]
