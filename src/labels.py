from __future__ import annotations


TARGET_LABELS = {
    "antibiotic inactivation": "antibiotic_inactivation",
    "antibiotic efflux": "antibiotic_efflux",
    "antibiotic target alteration": "target_modification",
    "antibiotic target protection": "target_modification",
    "antibiotic target replacement": "target_modification",
}


def normalize_label(resistance_mechanism: str) -> str | None:
    """Map CARD resistance mechanism text to the project label set."""
    mechanism = resistance_mechanism.strip().lower()
    if not mechanism or mechanism == "n/a":
        return None

    parts = [part.strip() for part in mechanism.split(";")]
    mapped = {TARGET_LABELS[part] for part in parts if part in TARGET_LABELS}

    if len(mapped) == 1:
        return mapped.pop()

    # Drop multi-mechanism rows for the first multiclass baseline.
    return None
