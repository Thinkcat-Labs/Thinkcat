# Checkpoints

Thinkcat stores pretrained weights as pure-parameter `.safetensors` files with zero training state.
All model sizes share the same architecture code (`ThinkcatModel`) and differ only in backbone width and depth configuration.

## Repository Layout

Hosted checkpoints live at [`Thinkcat-Labs/Thinkcat`](https://huggingface.co/Thinkcat-Labs/Thinkcat) on Hugging Face Hub and are mirrored identically at [`Thinkcat-Labs/Thinkcat`](https://modelscope.cn/models/Thinkcat-Labs/Thinkcat) on ModelScope (default pinned revision `v1.0.0`):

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

### Local / Offline Loading (including ModelScope Mirror)

For offline environments or mainland China mirrors, download the weights from ModelScope first:

```bash
pip install modelscope
modelscope download --model Thinkcat-Labs/Thinkcat --revision v1.0.0 --local_dir ./thinkcat_weights
```

Then pass either a direct `.safetensors` file path or the root weights directory via `checkpoint_path` (or pass `local_files_only=True` to load strictly from an existing local Hugging Face cache without network access):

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
