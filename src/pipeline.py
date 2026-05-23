from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


def build_model(model_name: str = "logistic_regression") -> Pipeline:
    classifiers = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
        "linear_svm": LinearSVC(
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced",
            max_depth=None,
            n_estimators=200,
            n_jobs=1,
            random_state=42,
        ),
    }
    if model_name not in classifiers:
        choices = ", ".join(sorted(classifiers))
        raise ValueError(f"Unknown model '{model_name}'. Choices: {choices}")

    return Pipeline(
        steps=[
            (
                "features",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    lowercase=False,
                    min_df=2,
                ),
            ),
            (
                "classifier",
                classifiers[model_name],
            ),
        ]
    )


def available_models() -> list[str]:
    return ["logistic_regression", "linear_svm", "random_forest"]
