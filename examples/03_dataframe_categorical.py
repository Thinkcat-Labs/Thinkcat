"""Mixed pandas DataFrame input with categorical columns, missing values, and >10-class ECOC.

How Thinkcat handles >10 classes (ECOC):
    The pretrained Thinkcat v1.0 classification backbone natively outputs up to 10 classes in a
    single forward pass. When a dataset has more than 10 classes (12 classes in this example),
    ThinkcatClassifier automatically activates Error-Correcting Output Codes (ECOC):
      1. During fit(), the K > 10 classes are encoded into multiple <=10-class subproblems using
         a base-10 error-correcting codebook.
      2. During predict_proba(), each subproblem is predicted independently and decoded back into
         a full (n_samples, K) probability matrix.
    No extra user configuration is required — just call fit() and predict_proba() as usual.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from thinkcat import ThinkcatClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Mixed DataFrame & >10-class ECOC example")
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

    rng = np.random.default_rng(42)
    # 12 classes > 10 native class slots -> automatically triggers internal ECOC encoding/decoding.
    n_train, n_test, n_classes = 240, 60, 12
    n_total = n_train + n_test

    y_int = np.tile(np.arange(n_classes), n_total // n_classes)
    rng.shuffle(y_int)
    y = np.array([f"class_{c:02d}" for c in y_int])

    num1 = y_int * 0.5 + rng.normal(scale=0.3, size=n_total)
    num1[rng.random(n_total) < 0.1] = np.nan  # Missing numerical entries
    cat1 = pd.Series(
        [None if rng.random() < 0.08 else f"grp_{int(c % 4)}" for c in y_int],
        dtype="category",
    )
    cat2 = pd.Series([f"tok_{int((c * 3 + i) % 15)}" for i, c in enumerate(y_int)], dtype="string")

    df = pd.DataFrame({"signal": num1, "group": cat1, "tag": cat2, "noise": rng.normal(size=n_total)})
    X_tr, X_te = df.iloc[:n_train], df.iloc[n_train:]
    # Column order can differ at prediction time; Thinkcat aligns DataFrame columns by name.
    X_te_reordered = X_te[["tag", "noise", "signal", "group"]]

    clf = ThinkcatClassifier(
        mode=args.mode,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        random_state=0,
    )
    clf.fit(X_tr, y[:n_train])
    probs = clf.predict_proba(X_te_reordered)  # Decoded back to shape (n_test, 12)
    preds = clf.predict(X_te_reordered)
    print(f"[ECOC 12-class] probs_shape={probs.shape} Acc={accuracy_score(y[n_train:], preds):.4f}")


if __name__ == "__main__":
    main()
