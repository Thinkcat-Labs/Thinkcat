"""Zero-shot classification with ThinkcatClassifier."""

from __future__ import annotations

import argparse

from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from thinkcat import ThinkcatClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Thinkcat classification example")
    parser.add_argument("--size", default="small", choices=("small",), help="Model size (default: small)")
    parser.add_argument(
        "--mode",
        default=None,
        choices=("default", "fast"),
        help="Inference mode: 'default' (16 members) or 'fast' (8 members)",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional local .safetensors file or root weights directory",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device, e.g. 'auto', 'cpu', 'cuda:0', or 'cuda:all' (default: auto)",
    )
    args = parser.parse_args()

    # 1. Binary classification
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    # Defaults to 16 ensemble members (mode="default"); use mode="fast" (8 members) for ~2x speedup,
    # or pass n_estimators=<int> instead of mode for a custom ensemble size.
    clf = ThinkcatClassifier(
        size=args.size,
        mode=args.mode,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        random_state=0,
    )
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    preds = clf.predict(X_te)
    print(f"[Binary] ROC-AUC={roc_auc_score(y_te, probs[:, 1]):.4f} Acc={accuracy_score(y_te, preds):.4f}")

    # 2. Multi-class classification
    Xw, yw = load_wine(return_X_y=True)
    Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.25, stratify=yw, random_state=0)
    clf.fit(Xw_tr, yw_tr)
    logits = clf.predict_logits(Xw_te)
    preds_w = clf.predict(Xw_te)
    print(f"[Multi-class] Acc={accuracy_score(yw_te, preds_w):.4f} logits_shape={logits.shape}")


if __name__ == "__main__":
    main()
