"""Machine-learning detectors for LSB steganography.

Each detector is one scikit-learn pipeline (scaling, then classifier), so scaling
is always learned from training images only, inside every cross-validation fold.

Train the detector used by the app, after building the train and val features::

    python -m src.detector
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.dataset_preparation import load_splits
from src.feature_extraction import extract_features, feature_group_names, feature_table_path

FEATURE_GROUPS = feature_group_names()
ALL_FEATURES = [name for names in FEATURE_GROUPS.values() for name in names]
RATE_ESTIMATORS = ["sample_pairs_rate", "rs_rate", "weighted_stego_rate"]
FEATURE_SETS = {
    "all": ALL_FEATURES,
    "general": [name for name in ALL_FEATURES if name not in RATE_ESTIMATORS],
}

MODEL_NAMES = ("Logistic Regression", "Random Forest", "SVM")
DETECTOR_PATH = config.MODELS_DIR / "detector.joblib"


def _estimator(name: str) -> tuple[Pipeline, dict]:
    """Return an untrained pipeline and its hyperparameter grid."""
    if name == "Logistic Regression":
        return (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5_000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10, 100, 1_000, 10_000]},
        )
    if name == "Random Forest":
        # Trees ignore scaling; it is kept so that every pipeline is alike.
        return (
            make_pipeline(
                StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=config.SEED)
            ),
            {
                "randomforestclassifier__max_features": ["sqrt", 0.4, 0.8],
                "randomforestclassifier__min_samples_leaf": [1, 4, 12],
            },
        )
    if name == "SVM":
        return (
            make_pipeline(StandardScaler(), SVC(kernel="rbf")),
            {"svc__C": [1, 10, 100, 1_000, 10_000], "svc__gamma": [0.001, 0.01, 0.1]},
        )
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


# --- Data ----------------------------------------------------------------------------
def load_features(split: str) -> pd.DataFrame:
    """Load one split's feature table, with the scene group of every image."""
    path = feature_table_path(split)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.feature_extraction {split}")
    table = pd.read_csv(path)
    return table.merge(load_splits("main")[["image_id", "scene_group"]], on="image_id")


def balanced_pairs(table: pd.DataFrame, rate: float, method: str = "replacement") -> pd.DataFrame:
    """Return every cover and its stego version at one rate (equal class sizes)."""
    chosen = (table["method"] == method) & np.isclose(table["rate"], rate)
    if not chosen.any():
        raise ValueError(f"No {method} images at rate {rate}")
    return pd.concat([table[table["label"] == config.LABEL_COVER], table[chosen]], ignore_index=True)


def mixed_rate_pairs(table: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Return every cover and one stego version each, with rates shared out evenly.

    This suits a detector that cannot know the rate in advance.
    """
    covers = table[table["label"] == config.LABEL_COVER]
    image_ids = np.random.default_rng(seed).permutation(np.sort(covers["image_id"].unique()))
    rates = np.resize(config.DETECTION_RATES, len(image_ids))
    wanted = pd.DataFrame({"image_id": image_ids, "rate": rates})
    stego = table[table["method"] == "replacement"].merge(wanted, on=["image_id", "rate"])
    return pd.concat([covers, stego], ignore_index=True)


# --- Training and scoring ----------------------------------------------------------------
@dataclass
class Detector:
    """A tuned model together with the features it expects."""

    model_name: str
    features: list[str]
    pipeline: Pipeline
    best_params: dict = field(default_factory=dict)
    cv_auc: float = float("nan")

    def score(self, table: pd.DataFrame) -> np.ndarray:
        """Return a score per row; above 0 means the model predicts stego."""
        inputs = table[self.features].to_numpy()
        if hasattr(self.pipeline, "decision_function"):
            return self.pipeline.decision_function(inputs)
        return self.pipeline.predict_proba(inputs)[:, 1] - 0.5

    def score_image(self, pixels: np.ndarray) -> float:
        """Score one 8-bit grayscale image."""
        return float(self.score(pd.DataFrame([extract_features(pixels)]))[0])


def train_detector(
    table: pd.DataFrame, model_name: str, features: list[str] = ALL_FEATURES, n_jobs: int = 8
) -> Detector:
    """Tune by grouped 5-fold cross-validation, then refit on the whole table.

    A cover, its stego version and other shots of the same scene always share a
    fold. Otherwise the model could be validated on images it has nearly seen.
    """
    pipeline, grid = _estimator(model_name)
    search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=GroupKFold(5), n_jobs=n_jobs)
    search.fit(table[features].to_numpy(), table["label"].to_numpy(), groups=table["scene_group"])
    return Detector(model_name, list(features), search.best_estimator_, search.best_params_, search.best_score_)


def train_single_feature_baseline(table: pd.DataFrame) -> Detector:
    """Use only the feature with the best training AUC, with a learned threshold."""
    labels = table["label"]
    auc = {name: roc_auc_score(labels, table[name]) for name in ALL_FEATURES}
    best = max(auc, key=lambda name: abs(auc[name] - 0.5))
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=100)).fit(table[[best]].to_numpy(), labels)
    return Detector("Best single feature", [best], pipeline)


def evaluate(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Return the standard metrics; stego is the positive class."""
    predicted = scores > 0
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
    }


def scene_bootstrap(groups: np.ndarray, repeats: int = 1_000, seed: int = config.SEED) -> list[np.ndarray]:
    """Return row indices for bootstrap samples that resample whole scenes.

    A cover and its stego version are not independent, so resampling single rows
    would give confidence intervals that are wrong.
    """
    _, codes = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        for _ in range(repeats)
    ]


# --- Saved detector ------------------------------------------------------------------------
def save_detector(detector: Detector, path: Path = DETECTOR_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, path)


def load_detector(path: Path = DETECTOR_PATH) -> Detector:
    """Load a detector saved by this project.

    Only load files you created: joblib files can run code when opened.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.detector")
    return joblib.load(path)


def main() -> None:
    """Train each model on mixed rates and save the best on validation images."""
    # Import under the module's real name, so the saved file can be opened elsewhere.
    from src import detector as module

    train, val = module.load_features("train"), module.load_features("val")
    candidates = {}
    for name in MODEL_NAMES:
        candidate = module.train_detector(module.mixed_rate_pairs(train), name)
        rows = module.mixed_rate_pairs(val)
        auc = roc_auc_score(rows["label"], candidate.score(rows))
        candidates[auc] = candidate
        print(f"{name}: validation AUC {auc:.4f}, {candidate.best_params}")
    best = candidates[max(candidates)]
    module.save_detector(best)
    print(f"Saved {best.model_name} to {DETECTOR_PATH}")


if __name__ == "__main__":
    main()
