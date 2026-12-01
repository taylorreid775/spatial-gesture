"""Train a body-normalized 3D gesture classifier from verified clips + optional NTU RGB+D skeletons."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.features import augment_pose_sequence, extract_sequence_features, load_ntu_skeleton_file

# NTU RGB+D action codes relevant to spatial smart-home gestures
# A023: hand waving, A031: point to something with finger, A008/A009: sit/stand (negative)
NTU_ACTION_MAP = {
    "A031": "point_blinds",
    "A023": "swipe_up",
    "A008": "not_pointing",
    "A009": "not_pointing",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D gesture classifier")
    parser.add_argument("--include-auto", action="store_true", help="Include unverified auto_* clips (not recommended)")
    args = parser.parse_args()

    clips_dir = ROOT / "data" / "clips"
    ntu_dir = ROOT / "data" / "ntu"
    out_model = ROOT / "models" / "gesture_clf.joblib"

    X: list[np.ndarray] = []
    y: list[str] = []

    if clips_dir.exists():
        for p in sorted(clips_dir.glob("*.json")):
            if p.name.startswith("auto_") and not args.include_auto:
                continue
            data = json.loads(p.read_text())
            label = data.get("label", p.stem)
            frames_3d = [f.get("pose_3d") for f in data.get("frames", []) if f.get("pose_3d")]
            for seq in augment_pose_sequence(frames_3d):
                X.append(extract_sequence_features(seq))
                y.append(label)

    if ntu_dir.exists():
        for p in sorted(ntu_dir.glob("*.skeleton")):
            action_code = next((code for code in NTU_ACTION_MAP if code in p.name), None)
            if not action_code:
                continue
            label = NTU_ACTION_MAP[action_code]
            frames_3d = load_ntu_skeleton_file(p)
            for seq in augment_pose_sequence(frames_3d):
                X.append(extract_sequence_features(seq))
                y.append(label)

    if len(set(y)) < 2:
        print(f"Need at least 2 distinct gesture classes to train (found {len(X)} samples, classes={set(y)}).")
        print("Tip: Save ~10 verified clips per class in the UI, or drop NTU .skeleton files into data/ntu/.")
        sys.exit(1)

    X_arr = np.stack(X)
    y_arr = np.array(y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    if len(X_arr) >= 10:
        scores = cross_val_score(clf, X_arr, y_arr, cv=min(5, len(X_arr) // len(set(y))))
        print(f"Cross-val accuracy: {scores.mean():.3f} (+/- {scores.std():.3f}) on {len(X_arr)} augmented samples")

    clf.fit(X_arr, y_arr)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_model)
    print(f"Saved trained model to {out_model} (classes: {list(clf.classes_)})")


if __name__ == "__main__":
    main()
