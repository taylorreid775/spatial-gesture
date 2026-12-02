"""CLI entrypoint for training the body-normalized skeleton gesture classifier."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.trainer import train_gesture_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skeleton gesture classifier")
    parser.add_argument("--include-auto", action="store_true", help="Include unverified auto_* clips")
    args = parser.parse_args()

    res = train_gesture_classifier(
        clips_dir=ROOT / "data" / "clips",
        out_model=ROOT / "models" / "gesture_clf.joblib",
        include_auto=args.include_auto,
    )
    if not res["ok"]:
        print(res["error"])
        sys.exit(1)

    if res["cv_accuracy"] is not None:
        print(
            f"Cross-val accuracy: {res['cv_accuracy']:.3f} (+/- {res['cv_std']:.3f}) "
            f"on {res['augmented_samples']} augmented samples ({res['clips_used']} clips)"
        )
    print(f"Saved trained model to {res['model_path']} (classes: {res['classes']})")


if __name__ == "__main__":
    main()
