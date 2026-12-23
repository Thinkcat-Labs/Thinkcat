"""Internal preprocessing, ECOC, and ensemble logic for Thinkcat."""

from .ecoc import ECOC
from .ensemble import (
    NATIVE_QUANTILE_LEVELS,
    EnsemblePlan,
    MemberSpec,
    aggregate_classification,
    aggregate_regression_point,
    aggregate_regression_quantiles,
    build_classification_plan,
    build_regression_plan,
    compute_rmt_spectral_profile,
    interpolate_quantiles,
    rmt_spectral_strength,
)
from .transforms import (
    FittedMemberTransform,
    TablePreprocessor,
    as_dataframe,
    clean_table,
    fit_group_transforms,
    fit_svd_state,
    fit_table_preprocessor,
    infer_column_types,
)

__all__ = [
    "ECOC",
    "EnsemblePlan",
    "FittedMemberTransform",
    "MemberSpec",
    "NATIVE_QUANTILE_LEVELS",
    "TablePreprocessor",
    "aggregate_classification",
    "aggregate_regression_point",
    "aggregate_regression_quantiles",
    "as_dataframe",
    "build_classification_plan",
    "build_regression_plan",
    "clean_table",
    "compute_rmt_spectral_profile",
    "fit_group_transforms",
    "fit_svd_state",
    "fit_table_preprocessor",
    "infer_column_types",
    "interpolate_quantiles",
    "rmt_spectral_strength",
]
