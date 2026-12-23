"""Scikit-learn ecosystem compatibility tests (clone, Pipeline, GridSearchCV, unfitted guard)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from thinkcat import ThinkcatClassifier, ThinkcatRegressor


def test_unfitted_raises_not_fitted(tiny_cls_model, tiny_reg_model):
    X = np.zeros((4, 3))
    with pytest.raises(NotFittedError):
        ThinkcatClassifier(model=tiny_cls_model, device="cpu").predict(X)
    with pytest.raises(NotFittedError):
        ThinkcatRegressor(model=tiny_reg_model, device="cpu").predict(X)


def test_clone_and_grid_search_with_pipeline(tiny_cls_model):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(36, 4))
    y = np.arange(36) % 2

    est = ThinkcatClassifier(model=tiny_cls_model, n_estimators=2, device="cpu", random_state=0)
    cloned = clone(est)
    assert cloned.get_params()["n_estimators"] == 2
    assert cloned.get_params()["size"] == "small"

    pipe = Pipeline([("clf", est)])
    gs = GridSearchCV(pipe, {"clf__n_estimators": [1, 2]}, cv=2, scoring="accuracy", n_jobs=1)
    gs.fit(X, y)
    assert gs.predict(X[:5]).shape == (5,)


def test_regressor_clone_and_grid_search_with_pipeline(tiny_reg_model):
    rng = np.random.default_rng(8)
    X = rng.normal(size=(36, 4))
    y = 2.0 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.2, size=36)

    reg = ThinkcatRegressor(model=tiny_reg_model, n_estimators=2, device="cpu", random_state=0)
    cloned = clone(reg)
    assert cloned.get_params()["n_estimators"] == 2
    assert cloned.get_params()["size"] == "small"

    pipe = Pipeline([("reg", reg)])
    gs = GridSearchCV(pipe, {"reg__n_estimators": [1, 2]}, cv=2, scoring="neg_mean_squared_error", n_jobs=1)
    gs.fit(X, y)
    preds = gs.predict(X[:5])
    assert preds.shape == (5,) and np.isfinite(preds).all()
