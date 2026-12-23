"""Using ThinkcatClassifier inside scikit-learn Pipeline and GridSearchCV."""

from __future__ import annotations

import argparse

from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from thinkcat import ThinkcatClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="scikit-learn Pipeline & GridSearchCV example")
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

    X, y = load_wine(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    pipe = Pipeline(
        [
            (
                "clf",
                ThinkcatClassifier(
                    checkpoint_path=args.checkpoint_path,
                    device=args.device,
                    random_state=0,
                ),
            )
        ]
    )
    search = GridSearchCV(
        pipe,
        param_grid={"clf__n_estimators": [4, 8]},
        scoring="accuracy",
        cv=2,
        n_jobs=1,
    )
    search.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, search.predict(X_te))
    print(f"[GridSearchCV] best_params={search.best_params_} cv_acc={search.best_score_:.4f} test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
