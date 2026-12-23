# Inference Details

`ThinkcatClassifier` and `ThinkcatRegressor` default to `size="small"` and `mode="default"` (`16` ensemble members). Pass `mode="fast"` (`8` members, ~2× faster), or pass `n_estimators=<int>` instead of `mode` for a custom ensemble size (specify either `mode` or `n_estimators`, not both).

`fit(X, y)` fits context-only preprocessing and, when `use_kv_cache=True`, records reusable attention Key-Value (KV) caches. `predict` / `predict_proba` then runs query-only forward passes against fixed pretrained weights.

## 1. Context and Feature Bounds

- **`max_context`** (default `200_000`): Tables at or below `max_context` use all training rows. For larger tables, each ensemble member samples `max_context` rows without replacement using cyclic bagging (preserving every observed class for classification).
- **`max_features`** (default `"auto"`): Each original-space ensemble member selects up to `effective_max_features_` (fitted attribute) columns after randomized Latin-square column permutation. Under `"auto"`, tables with `<= 500` columns keep all columns; wider tables scale the per-member column cap adaptively while preserving at least `4×` ensemble feature coverage (`floor(4 * n_cols / n_estimators)`, widening above `2,000` columns for `mode="default"` and above `1,000` for `mode="fast"`) within memory and row-attention compute budgets (with automatic safe downshifting on GPUs with `< 36 GiB` VRAM). Pass a positive integer for a fixed cap, or `max_features=None` to retain all columns on original-space members. SVD views always fit `TruncatedSVD` across **all** input columns without truncation, while capping the concatenated SVD+strided view fed to the backbone at `min(500, max_features)` (`500` when `max_features=None`) so global principal components are not diluted on ultra-wide tables.

## 2. Input Columns

- Accepts NumPy arrays or pandas DataFrames with mixed numerical, categorical, boolean, string, datetime, and missing (`NaN` / `None`) values.
- DataFrame queries are aligned by column name, so query column order may differ from `fit`.
- For NumPy arrays containing integer-encoded categorical columns, pass `categorical_indices=[...]`.
- **Datetime columns** (`parse_datetime=True` by default): Native `datetime64` and date/timestamp string columns are expanded into continuous elapsed time and cyclical calendar components (year, month, day, weekday, and time of day).
- **Row-ID filtering** (`drop_id_columns=False` by default): Set `drop_id_columns=True` to automatically drop pure row-identifier columns (zero nulls, 100% unique values, and ID-like names or monotonic integer sequences).

## 3. Adaptive Ensembling

Both `ThinkcatClassifier` and `ThinkcatRegressor` build a diverse ensemble across multiple feature views:

- **Numerical views**: Members cycle across four context-fitted numerical transformations (`Identity`, Yeo-Johnson power transform, robust median/interquartile scaling with soft saturation, and `arcsinh` standardization), combined with outlier clipping and random sign flips.
- **Categorical views**: Members combine randomized category codes, value-ordered codes, and frequency-ordered codes, with log-frequency side features for high-cardinality columns.
- **Adaptive spectral routing**: Using only the unlabeled training features `X_train`, the estimator inspects the table's aspect ratio and correlation spectrum to adaptively allocate a subset of ensemble members with unsupervised Singular Value Decomposition (SVD) feature views:
  - *Standard tabular tables*: mostly original-space members plus a small SVD diversity subset (`14` original + `2` SVD for `mode="default"`).
  - *High-dimensional wide tables* (more columns than rows without low-rank structure): all members operate in the original feature space (`16` original + `0` SVD).
  - *Strongly correlated low-rank tables* (e.g., dense embeddings or spectral curves): balanced split (`8` original + `8` SVD) with higher weight on SVD views.
- **More than 10 classes**: The classification backbone natively predicts up to 10 classes in a single pass. Datasets with more than 10 classes are handled automatically via Error-Correcting Output Codes (ECOC), encoding the task into multiple `<=10`-class subproblems and decoding back into full `(n_samples, n_classes)` probabilities.

## 4. Classification Outputs

| Method | Output | Shape |
| :--- | :--- | :--- |
| `predict(X)` | Predicted class labels | `(n_samples,)` |
| `predict_proba(X)` | Calibrated class probabilities | `(n_samples, n_classes)` |
| `predict_logits(X)` | Combined centered ensemble logits | `(n_samples, n_classes)` |

## 5. Regression Outputs

Each regression member predicts 999 native quantiles (`0.001` through `0.999`). Predictions are aggregated across ensemble members with dispersion-based weighting:

- **Point prediction (`"mean"`)**: Trimmed weighted mean across ensemble members.
- **Distributional predictions (`"median"`, `"quantiles"`, `"raw"`)**: Monotone mixture Cumulative Distribution Function (CDF) aggregation, preserving quantile ordering and uncertainty calibration.

| `output_type` | Output | Shape |
| :--- | :--- | :--- |
| `"mean"` (default) | Weighted point estimate | `(n_samples,)` |
| `"median"` | `0.500` quantile of the combined predictive distribution | `(n_samples,)` |
| `"quantiles"` | Linearly interpolated quantiles at `quantiles=[...]` in `(0, 1)` | `(n_samples, len(quantiles))` |
| `"raw"` | All 999 native quantiles (`0.001` to `0.999`) | `(n_samples, 999)` |

## 6. Precision, KV Cache, and Multi-GPU Execution

- **Precision (`precision="auto"`)**: Uses `float16` on CUDA with automatic `bfloat16 -> float32` overflow fallback, and `float32` on CPU/MPS. Feature preprocessing always runs in `float64` / `float32`.
- **Key-Value (KV) cache (`use_kv_cache=True`)**: Encodes context rows once during `fit()` and reuses cached projections across repeated `predict()` calls, automatically selecting GPU-resident, CPU-offloaded, or streaming cache mode based on available memory. Call `estimator.clear_cache()` to release cached memory early.
- **Device & multi-GPU execution**: `device="auto"` (default) selects `cuda:0` when available and falls back to MPS or CPU. Pass `device="cuda:all"`, `"cuda:0,cuda:1"`, or `["cuda:0", "cuda:1"]` to distribute ensemble members across multiple GPUs in parallel.
- **Large query batches**: Automatically chunked on CUDA, halving query chunk size automatically if GPU memory runs low.
- **Optional VRAM ceiling (`THINKCAT_GPU_VRAM_CAP_GB`)**: Set this environment variable to a positive number (in GiB) to cap the effective GPU memory budget used by `max_features="auto"`, KV-cache memory planning, and internal row/column/query chunking (useful on shared GPUs or when simulating lower-VRAM hardware).
