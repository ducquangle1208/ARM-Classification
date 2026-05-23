from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.card_data import build_dataset_rows


DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    rows = build_dataset_rows(
        metadata_path=DATA_DIR / "aro_categories_index.tsv",
        fasta_path=DATA_DIR / "protein_fasta_protein_homolog_model.fasta",
    )
    dataset = pd.DataFrame(rows)

    dataset_path = PROCESSED_DIR / "dataset.csv"
    dataset.to_csv(dataset_path, index=False)

    train_df, temp_df = train_test_split(
        dataset,
        test_size=0.30,
        random_state=42,
        stratify=dataset["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["label"],
    )

    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "validation.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)

    summary = {
        "dataset_rows": int(len(dataset)),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "label_counts": dict(Counter(dataset["label"])),
    }
    (PROCESSED_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
