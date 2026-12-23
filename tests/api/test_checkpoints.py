"""Checkpoint safetensors loading, metadata guard, and offline directory resolution tests."""

from __future__ import annotations

import pytest
from safetensors.torch import save_file

from thinkcat import ThinkcatClassifier, ThinkcatRegressor, load_pretrained_model
from thinkcat.v1_0 import ThinkcatConfig, ThinkcatModel


def test_safetensors_local_load_and_guards(tmp_path):
    cfg = ThinkcatConfig.from_size(size="small", task_type="classification")
    model = ThinkcatModel(cfg).eval()
    ckpt_dir = tmp_path / "weights"
    cls_file = ckpt_dir / "small" / "classifier.safetensors"
    cls_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        model.state_dict(),
        str(cls_file),
        metadata={"model": "thinkcat", "size": "small", "task": "classification"},
    )

    # Load by root directory or explicit file
    loaded_dir = load_pretrained_model("classification", size="small", device="cpu", checkpoint_path=ckpt_dir)
    loaded_file = load_pretrained_model("classification", size="small", device="cpu", checkpoint_path=cls_file)
    assert sum(p.numel() for p in loaded_dir.parameters()) == sum(p.numel() for p in model.parameters())
    assert sum(p.numel() for p in loaded_file.parameters()) == sum(p.numel() for p in model.parameters())

    # Mismatched task, unknown size, or tampered metadata size must be rejected
    with pytest.raises(ValueError, match="task="):
        load_pretrained_model("regression", size="small", device="cpu", checkpoint_path=cls_file)
    with pytest.raises(ValueError, match="Unknown size"):
        load_pretrained_model("classification", size="medium", device="cpu", checkpoint_path=cls_file)  # type: ignore[arg-type]

    bad_meta_file = tmp_path / "bad_meta.safetensors"
    save_file(
        model.state_dict(),
        str(bad_meta_file),
        metadata={"model": "thinkcat", "size": "other", "task": "classification"},
    )
    with pytest.raises(ValueError, match="size="):
        load_pretrained_model("classification", size="small", device="cpu", checkpoint_path=bad_meta_file)

    # Estimator offline loading smoke test
    import numpy as np

    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 4))
    y = np.arange(24) % 2
    clf = ThinkcatClassifier(size="small", n_estimators=1, device="cpu", checkpoint_path=cls_file)
    clf.fit(X, y)
    assert clf.predict_proba(X[:5]).shape == (5, 2)


def test_safetensors_regression_local_load_and_guards(tmp_path):
    import numpy as np

    cfg = ThinkcatConfig.from_size(size="small", task_type="regression")
    model = ThinkcatModel(cfg).eval()
    ckpt_dir = tmp_path / "weights_reg"
    reg_file = ckpt_dir / "small" / "regressor.safetensors"
    reg_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        model.state_dict(),
        str(reg_file),
        metadata={"model": "thinkcat", "size": "small", "task": "regression"},
    )

    loaded_dir = load_pretrained_model("regression", size="small", device="cpu", checkpoint_path=ckpt_dir)
    loaded_file = load_pretrained_model("regression", size="small", device="cpu", checkpoint_path=reg_file)
    assert sum(p.numel() for p in loaded_dir.parameters()) == sum(p.numel() for p in model.parameters())
    assert sum(p.numel() for p in loaded_file.parameters()) == sum(p.numel() for p in model.parameters())

    with pytest.raises(ValueError, match="task="):
        load_pretrained_model("classification", size="small", device="cpu", checkpoint_path=reg_file)

    rng = np.random.default_rng(1)
    X = rng.normal(size=(24, 4))
    y = 3.0 * X[:, 0] + rng.normal(scale=0.5, size=24)
    reg = ThinkcatRegressor(size="small", n_estimators=1, device="cpu", checkpoint_path=reg_file)
    reg.fit(X, y)
    pred = reg.predict(X[:5])
    q_raw = reg.predict(X[:5], output_type="raw")
    assert pred.shape == (5,) and np.isfinite(pred).all()
    assert q_raw.shape == (5, 999) and np.all(np.diff(q_raw, axis=-1) >= -1e-6)
