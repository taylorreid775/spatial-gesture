"""Reusable skeleton-only gesture classifier trainer (zero RGB pixel inputs)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from backend.features import augment_pose_sequence, extract_clip_poses, extract_sequence_features


def train_gesture_classifier(
    clips_dir: Path,
    out_model: Path,
    include_auto: bool = False,
) -> dict[str, Any]:
    """Train RandomForestClassifier on body-normalized skeleton clips in `clips_dir`."""
    X: list[np.ndarray] = []
    y: list[str] = []
    clips_used = 0

    if clips_dir.exists():
        for p in sorted(clips_dir.glob("*.json")):
            if p.name.startswith("auto_") and not include_auto:
                continue
            try:
                data = json.loads(p.read_text())
            except Exception:
                continue
            label = str(data.get("label") or p.stem).strip()
            poses = extract_clip_poses(data)
            augs = augment_pose_sequence(poses)
            if not augs:
                continue
            clips_used += 1
            for seq in augs:
                X.append(extract_sequence_features(seq))
                y.append(label)

    classes = sorted(set(y))
    counts = dict(Counter(y))
    if len(classes) < 2:
        return {
            "ok": False,
            "error": (
                f"Need verified clips from at least 2 gesture classes to train "
                f"(currently {clips_used} verified clips across classes: {classes or ['none']}). "
                f"Relabel at least 2 clips in the Clip Inspector first!"
            ),
            "clips_used": clips_used,
            "classes": classes,
            "sample_counts": counts,
        }

    X_arr = np.stack(X)
    y_arr = np.array(y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    min_per_class = min(counts.values())
    cv_acc = None
    cv_std = None
    if min_per_class >= 2 and len(X_arr) >= 6:
        folds = min(5, min_per_class)
        scores = cross_val_score(clf, X_arr, y_arr, cv=folds)
        cv_acc = round(float(scores.mean()), 4)
        cv_std = round(float(scores.std()), 4)

    clf.fit(X_arr, y_arr)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_model)

    return {
        "ok": True,
        "clips_used": clips_used,
        "augmented_samples": int(len(X_arr)),
        "classes": list(clf.classes_),
        "sample_counts": counts,
        "cv_accuracy": cv_acc,
        "cv_std": cv_std,
        "model_path": str(out_model),
    }
