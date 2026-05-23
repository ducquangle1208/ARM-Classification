from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPLITS_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    model = joblib.load(MODELS_DIR / "best_model.joblib")

    predictions = model.predict(test_df["sequence"])
    labels = sorted(test_df["label"].unique())
    metrics = {
        "test_accuracy": accuracy_score(test_df["label"], predictions),
        "test_macro_f1": f1_score(test_df["label"], predictions, average="macro"),
        "labels": labels,
        "confusion_matrix": confusion_matrix(
            test_df["label"],
            predictions,
            labels=labels,
        ).tolist(),
        "classification_report": classification_report(
            test_df["label"],
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

    (RESULTS_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
