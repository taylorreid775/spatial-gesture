"""Train a MediaPipe hand pointing vs. non-pointing classifier on Zenodo 16420298 (CC-BY 4.0)."""

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "zenodo_16420298" / "pointing.csv"
OUT_MODEL = ROOT / "models" / "hand_pointing_clf.joblib"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing dataset at {CSV_PATH}")

    X_list: list[list[float]] = []
    y_list: list[int] = []
    with CSV_PATH.open() as f:
        for row in csv.reader(f):
            if len(row) != 22:
                continue
            y_list.append(int(row[0]))
            X_list.append([float(v) for v in row[1:]])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    clf = RandomForestClassifier(n_estimators=150, max_depth=16, random_state=42, n_jobs=-1)
    scores = cross_val_score(clf, X, y, cv=5)
    print(f"5-fold CV accuracy on {len(X)} samples: {scores.mean():.4f} (+/- {scores.std():.4f})")

    clf.fit(X, y)
    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, OUT_MODEL)
    print(f"Saved {OUT_MODEL}")


if __name__ == "__main__":
    main()
