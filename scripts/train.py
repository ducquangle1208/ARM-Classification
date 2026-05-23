from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import available_models, build_model


SPLITS_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "validation.csv")

    comparison = {}
    best_model_name = None
    best_macro_f1 = -1.0

    for model_name in available_models():
        print(f"Training {model_name}...")
        model = build_model(model_name)
        model.fit(train_df["sequence"], train_df["label"])

        predictions = model.predict(val_df["sequence"])
        metrics = {
            "validation_accuracy": accuracy_score(val_df["label"], predictions),
            "validation_macro_f1": f1_score(
                val_df["label"],
                predictions,
                average="macro",
            ),
            "classification_report": classification_report(
                val_df["label"],
                predictions,
                output_dict=True,
                zero_division=0,
            ),
        }

        model_path = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(model, model_path)
        comparison[model_name] = metrics

        if metrics["validation_macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["validation_macro_f1"]
            best_model_name = model_name

    if best_model_name is None:
        raise RuntimeError("No model was trained.")

    shutil.copyfile(MODELS_DIR / f"{best_model_name}.joblib", MODELS_DIR / "best_model.joblib")

    metrics = {
        "best_model": best_model_name,
        "selection_metric": "validation_macro_f1",
        "models": comparison,
    }
    (RESULTS_DIR / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "model_comparison.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
