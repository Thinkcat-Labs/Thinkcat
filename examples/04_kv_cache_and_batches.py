"""Reuse fitted KV-cache across multiple sequential query batches."""

from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from thinkcat import ThinkcatClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="KV-cache repeated query example")
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional local .safetensors file or root weights directory",
    )
    parser.add_argument(
        "--mode",
        default="fast",
        choices=("default", "fast"),
        help="Inference mode: 'default' (16 members) or 'fast' (8 members; default: fast)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device, e.g. 'auto', 'cpu', 'cuda:0', or 'cuda:all' (default: auto)",
    )
    args = parser.parse_args()

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.35, stratify=y, random_state=0)
    batches = np.array_split(X_te, 4)

    clf = ThinkcatClassifier(
        mode=args.mode,
        use_kv_cache=True,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        random_state=0,
    )
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    outputs = [clf.predict_proba(batch) for batch in batches]
    pred_s = time.perf_counter() - t1

    clf.clear_cache()
    stacked = np.vstack(outputs)
    print(f"[KV-cache] fit={fit_s:.2f}s predict_4_batches={pred_s:.2f}s total_rows={stacked.shape[0]}")


if __name__ == "__main__":
    main()
