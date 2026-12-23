# Checkpoints

Thinkcat stores pretrained weights as pure-parameter `.safetensors` files with zero training state.
All model sizes share the same architecture code (`ThinkcatModel`) and differ only in backbone width and depth configuration.

## Repository Layout

Hosted checkpoints live at [`Thinkcat-Labs/Thinkcat`](https://huggingface.co/Thinkcat-Labs/Thinkcat) on Hugging Face Hub (default pinned revision `v1.0.0`):

```text
Thinkcat-Labs/Thinkcat
├── config.json
├── LICENSE
└── small/
    ├── classifier.safetensors
    └── regressor.safetensors
```

## Loading Checkpoints

### Automatic download (Hugging Face Hub)

```python
from thinkcat import ThinkcatClassifier, ThinkcatRegressor

clf = ThinkcatClassifier(size="small")
reg = ThinkcatRegressor(size="small")
```

### Local / Offline Loading

Pass either a direct `.safetensors` file path or the root weights directory (or pass `local_files_only=True` to load strictly from an existing local Hugging Face cache without network access):

```python
clf = ThinkcatClassifier(size="small", checkpoint_path="/path/to/small/classifier.safetensors")
# or pass the root folder containing small/classifier.safetensors:
clf = ThinkcatClassifier(size="small", checkpoint_path="/path/to/thinkcat_weights")
```

### Direct PyTorch Model Loading

For custom integrations or sharing a single network instance across multiple estimators:

```python
from thinkcat import ThinkcatClassifier, load_pretrained_model

network = load_pretrained_model(
    "classification",
    size="small",
    device="cuda:0",
    checkpoint_path="/path/to/small/classifier.safetensors",
)
clf = ThinkcatClassifier(size="small", model=network, device="cuda:0")
```
