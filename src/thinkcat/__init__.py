"""Thinkcat: Tabular Foundation Models for zero-shot classification and regression."""

from .v1_0 import ThinkcatClassifier, ThinkcatRegressor, load_pretrained_model

__version__ = "1.0.0"

__all__ = [
    "ThinkcatClassifier",
    "ThinkcatRegressor",
    "load_pretrained_model",
    "__version__",
]
