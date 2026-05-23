from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import build_model


SPLITS_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "validation.csv")

    model = build_model()
    model.fit(train_df["sequence"], train_df["label"])

    predictions = model.predict(val_df["sequence"])
    metrics = {
        "validation_accuracy": accuracy_score(val_df["label"], predictions),
        "validation_macro_f1": f1_score(val_df["label"], predictions, average="macro"),
        "classification_report": classification_report(
            val_df["label"],
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

    joblib.dump(model, MODELS_DIR / "best_model.joblib")
    (RESULTS_DIR / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
