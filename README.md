<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/thinkcat-banner-compact.svg" />
    <img src="docs/assets/thinkcat-banner.svg" alt="Thinkcat — Tabular Foundation Models" width="100%" />
  </picture>
</p>

<p align="center">Zero-shot tabular classification and regression with a scikit-learn API.</p>

<p align="center">
  <a href="https://pypi.org/project/thinkcat/"><img src="https://img.shields.io/pypi/v/thinkcat?color=brightgreen&amp;label=PyPI" alt="PyPI" /></a>
  <a href="https://huggingface.co/Thinkcat-Labs/Thinkcat"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&amp;logoColor=FFD21E&amp;style=flat" alt="Hugging Face Weights" /></a>
  <a href="https://modelscope.cn/models/Thinkcat-Labs/Thinkcat"><img src="https://img.shields.io/badge/ModelScope-Weights-624AFF?style=flat" alt="ModelScope Weights" /></a>
  <a href="docs/inference.md"><img src="https://img.shields.io/badge/Docs-Guide-blue?style=flat" alt="Documentation" /></a>
  <br />
  <a href="#license"><img src="https://img.shields.io/badge/License-Code%20%2F%20weights-646b73?style=flat" alt="Code and model weights licenses" /></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B-646b73?style=flat" alt="Python 3.10+" /></a>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-646b73?style=flat" alt="PyTorch 2.4+" /></a>
</p>

**Thinkcat** is a scikit-learn compatible tabular foundation model pretrained exclusively on synthetic tabular data for zero-shot classification and regression. It accepts NumPy arrays and pandas DataFrames with mixed numerical, categorical, datetime, and missing values. Pretrained weights stay fixed at inference time: `fit(X_train, y_train)` encodes your training table as in-context memory with zero gradient updates, and `predict(X_test)` generates predictions in a single forward pass with no hyperparameter tuning required.

| Task | Estimator | Output |
| :--- | :--- | :--- |
| Classification | `ThinkcatClassifier` | Class labels, calibrated probabilities, and logits (binary, multi-class, and `>10`-class tables automatically) |
| Regression | `ThinkcatRegressor` | Point estimates (`"mean"`, `"median"`) and calibrated prediction intervals (`"quantiles"`, `"raw"`) |

## Quick Start

### Installation

Install Thinkcat from PyPI (Python 3.10+, PyTorch 2.4+):

```bash
pip install thinkcat
```

The first `fit()` call automatically downloads and caches the [public Thinkcat checkpoint](https://huggingface.co/Thinkcat-Labs/Thinkcat) for your task (no Hugging Face account required).

> [!NOTE]
> An NVIDIA CUDA GPU is recommended for large tables (single-GPU and multi-GPU execution are supported out of the box), with automatic fallback to Apple Silicon (MPS) or CPU.

### Classification

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from thinkcat import ThinkcatClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = ThinkcatClassifier()                 # default: 16 members
# clf = ThinkcatClassifier(mode="fast")    # 2x faster: 8 members
clf.fit(X_train, y_train)
probs = clf.predict_proba(X_test)
preds = clf.predict(X_test)
print("Predictions (first 5):", preds[:5])
print(f"ROC-AUC: {roc_auc_score(y_test, probs[:, 1]):.4f}, Accuracy: {accuracy_score(y_test, preds):.4f}")
```

### Regression

```python
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from thinkcat import ThinkcatRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

reg = ThinkcatRegressor()                  # default: 16 members
# reg = ThinkcatRegressor(mode="fast")     # 2x faster: 8 members
reg.fit(X_train, y_train)
mean_pred = reg.predict(X_test)                                                      # default: "mean"
median_pred = reg.predict(X_test, output_type="median")                              # 0.500 quantile
intervals = reg.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])  # custom quantiles
# raw_999 = reg.predict(X_test, output_type="raw")                                   # full 999 quantiles (0.001..0.999)
print("Predictions (first 5):", mean_pred[:5].round(1))
print(f"R2 (mean): {r2_score(y_test, mean_pred):.4f}, R2 (median): {r2_score(y_test, median_pred):.4f}")
```

See [`examples/`](examples/) for more runnable scripts.

## Capabilities

- **Mixed tabular inputs out of the box**: Handles numerical, categorical, boolean, string, datetime (`parse_datetime=True`), and missing (`NaN` / `None`) values natively, aligning pandas DataFrame queries by column name.
- **Scales to large, wide, and many-class tables**: Supports up to `max_context=200_000` training rows (with automatic subsampling above), adaptive `max_features="auto"` for ultra-wide tables, and seamless classification beyond 10 classes.
- **Calibrated uncertainty & speed presets**: Regression outputs calibrated prediction intervals across 999 quantile levels (`0.001`–`0.999`); switch between `mode="default"` (`16` ensemble members) and `mode="fast"` (`8` members, ~2× faster) or pass custom `n_estimators`.
- **Fast repeated queries & multi-GPU**: Caches encoded training context during `fit()` for fast repeated `predict()` calls (`use_kv_cache=True`) with automatic memory management, plus parallel multi-GPU execution via `device="cuda:all"`.

## Checkpoints

Pretrained weights are hosted on Hugging Face Hub at [`Thinkcat-Labs/Thinkcat`](https://huggingface.co/Thinkcat-Labs/Thinkcat) and mirrored on ModelScope at [`Thinkcat-Labs/Thinkcat`](https://modelscope.cn/models/Thinkcat-Labs/Thinkcat) (pinned tag `v1.0.0`):

| Model | Parameters | `size` | Classification | Regression |
| :--- | ---: | :---: | :--- | :--- |
| **Thinkcat-Small** | 27.8M (cls) / 28.8M (reg) | `"small"` | `small/classifier.safetensors` | `small/regressor.safetensors` |

## Documentation

- **[Inference Details](docs/inference.md)** — `max_context` / `max_features` bounds, adaptive ensembling, precision, KV caching, and multi-GPU execution.
- **[Checkpoint Guide](docs/checkpoints.md)** — Hugging Face & ModelScope mirror layout, offline `.safetensors` loading (`checkpoint_path` / `local_files_only`), and direct PyTorch loading.
- **[Examples](examples/)** — runnable scripts for classification, probabilistic regression (`mean` / `median` / `quantiles` / `raw`), mixed DataFrames (`>10` classes), KV-cached batching, and scikit-learn `Pipeline` / `GridSearchCV`.

## License

- **Code**: Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party notices.
- **Model weights**: Released under the [Thinkcat Non-Commercial Model License v1.0](https://huggingface.co/Thinkcat-Labs/Thinkcat/blob/main/LICENSE) (free for academic research, benchmarking, and public data science competitions; commercial, production, and hosted API/SaaS use require a separate license).
- **Commercial licensing**: Contact Thinkcat Labs at `wenhaomin.whm@gmail.com`.

## Citation

If you use Thinkcat in your research or projects, please cite:

```bibtex
@misc{thinkcat2026,
  title  = {Thinkcat: Tabular Foundation Models for Zero-Shot Classification and Regression},
  author = {{Thinkcat Labs}},
  year   = {2026},
  url    = {https://github.com/Thinkcat-Labs/Thinkcat},
}
```
