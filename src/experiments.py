"""Long-running experiments. Each writes one CSV to ``results/`` for the notebooks.

Run from the project root::

    python -m src.experiments quality     # capacity against image quality
    python -m src.experiments recovery    # which edits a hidden message survives

Detection (build the feature tables of all three splits first)::

    python -m src.experiments detection_models   # tune and train on training images
    python -m src.experiments detection_val      # score those models on validation
    python -m src.experiments importance         # feature importance, on validation
    python -m src.experiments detection_test     # final scores on test images

Only ``detection_test`` reads test images, and it can only score models that
``detection_models`` has already saved.
"""

from __future__ import annotations

import argparse
import io

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from sklearn.metrics import roc_auc_score

from src import config
from src.dataset_preparation import load_cover, load_splits, make_stego
from src.decoder import decode
from src.detector import (
    ALL_FEATURES,
    FEATURE_GROUPS,
    FEATURE_SETS,
    MODEL_NAMES,
    balanced_pairs,
    load_features,
    mixed_rate_pairs,
    train_detector,
    train_single_feature_baseline,
)
from src.encoder import encode, max_message_bytes
from src.errors import MessageNotFoundError
from src.image_metrics import compare

RECOVERY_IMAGES = 50
SHORT_MESSAGE_BYTES = 100


def _training_ids() -> list[int]:
    return load_splits("main").query("split == 'train'")["image_id"].tolist()


def _cover(image_id: int) -> np.ndarray:
    return load_cover(config.COVER_DIR / f"{image_id}.pgm")


# --- Image quality -------------------------------------------------------------
def _quality(image_id: int) -> list[dict]:
    cover = _cover(image_id)
    return [
        {"image_id": image_id, "rate": rate, **compare(cover, make_stego(cover, image_id, rate))}
        for rate in config.EMBEDDING_RATES
    ]


def run_quality() -> pd.DataFrame:
    """Measure MSE, PSNR and SSIM for every training image at every rate."""
    results = Parallel(n_jobs=-1)(delayed(_quality)(image_id) for image_id in _training_ids())
    return pd.DataFrame([row for rows in results for row in rows])


# --- Message recovery ------------------------------------------------------------
def _reopen(pixels: np.ndarray, file_format: str, **options) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=file_format, **options)
    return np.array(Image.open(buffer))


def _change_one_pixel(pixels: np.ndarray, image_id: int) -> np.ndarray:
    edited = pixels.copy()
    edited.flat[np.random.default_rng([config.SEED, image_id]).integers(pixels.size)] ^= 1
    return edited


def _resize_and_back(pixels: np.ndarray) -> np.ndarray:
    height, width = pixels.shape
    small = Image.fromarray(pixels).resize((width // 2, height // 2), Image.Resampling.BICUBIC)
    return np.array(small.resize((width, height), Image.Resampling.BICUBIC))


EDITS = {
    "None (saved as PNG)": lambda pixels, _: _reopen(pixels, "PNG"),
    "One random pixel changed by 1": _change_one_pixel,
    "Brightened by 1 level": lambda pixels, _: np.minimum(pixels, 254) + np.uint8(1),
    "One row cropped": lambda pixels, _: pixels[1:],
    "Halved in size, then restored": lambda pixels, _: _resize_and_back(pixels),
    "Saved as JPEG, quality 100": lambda pixels, _: _reopen(pixels, "JPEG", quality=100),
    "Saved as JPEG, quality 90": lambda pixels, _: _reopen(pixels, "JPEG", quality=90),
}


def _recovery(image_id: int) -> list[dict]:
    cover = _cover(image_id)
    rows = []
    for size, count in (("short", SHORT_MESSAGE_BYTES), ("full", max_message_bytes(cover))):
        message = ("StegoLab " * (count // 9 + 1))[:count]
        passphrase = f"experiment {image_id}"
        stego = encode(cover, message, passphrase)
        for edit, apply in EDITS.items():
            edited = apply(stego, image_id)
            try:
                recovered = decode(edited, passphrase) == message
            except MessageNotFoundError:
                recovered = False
            same_size = edited.shape == stego.shape
            flipped = np.mean((edited ^ stego) & 1) if same_size else np.nan
            rows.append(
                {"image_id": image_id, "message": size, "edit": edit,
                 "recovered": recovered, "lsbs_flipped": flipped}
            )
    return rows


def run_recovery() -> pd.DataFrame:
    """Hide real encrypted messages, edit the image, then try to recover them."""
    image_ids = _training_ids()[:RECOVERY_IMAGES]
    results = Parallel(n_jobs=8)(delayed(_recovery)(image_id) for image_id in image_ids)
    return pd.DataFrame([row for rows in results for row in rows])


# --- Detection ----------------------------------------------------------------------
# A trained model is identified by (model, features, trained_on, train_rate), where
# train_rate 0 means "one detector for all rates".
MODELS_PATH = config.MODELS_DIR / "experiment_models.joblib"
MIXED = 0.0


def run_detection_models() -> pd.DataFrame:
    """Tune and train every model on training images, and save them all."""
    table = load_features("train")
    models = {}

    def train(features: str, trained_on: str, rate: float, rows: pd.DataFrame) -> None:
        for name in MODEL_NAMES:
            models[name, features, trained_on, rate] = train_detector(rows, name, FEATURE_SETS[features])

    for rate in config.DETECTION_RATES:
        rows = balanced_pairs(table, rate)
        models["Best single feature", "single", "replacement", rate] = train_single_feature_baseline(rows)
        for features in FEATURE_SETS:
            train(features, "replacement", rate, rows)
    for features in FEATURE_SETS:
        train(features, "replacement", MIXED, mixed_rate_pairs(table))
    for rate in config.MATCHING_RATES:
        train("all", "matching", rate, balanced_pairs(table, rate, "matching"))

    MODELS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(models, MODELS_PATH)
    return pd.DataFrame(
        [
            {"model": key[0], "features": key[1], "trained_on": key[2], "train_rate": key[3],
             "cv_auc": model.cv_auc, "params": str(model.best_params or model.features)}
            for key, model in models.items()
        ]
    )


def _test_conditions(features: str, trained_on: str, train_rate: float) -> list[tuple[str, float]]:
    """List the (method, rate) conditions each trained model is scored on."""
    if trained_on == "matching":
        return [("matching", train_rate)]
    if features == "single":
        rates = [train_rate]
    else:  # also score at other rates, to see how well the model transfers
        rates = config.DETECTION_RATES
    conditions = [("replacement", rate) for rate in rates]
    if train_rate == MIXED:
        conditions += [("matching", rate) for rate in config.MATCHING_RATES]
    elif train_rate in config.MATCHING_RATES:
        conditions.append(("matching", train_rate))
    return conditions


def _run_detection(split: str) -> pd.DataFrame:
    table = load_features(split)
    parts = []
    for (name, features, trained_on, train_rate), model in joblib.load(MODELS_PATH).items():
        covers = table[table["label"] == config.LABEL_COVER]
        conditions = [("none", 0.0, covers)]
        for method, rate in _test_conditions(features, trained_on, train_rate):
            rows = balanced_pairs(table, rate, method)
            conditions.append((method, rate, rows[rows["label"] == config.LABEL_STEGO]))
        for method, rate, rows in conditions:
            parts.append(
                rows[["image_id", "scene_group", "label"]].assign(
                    model=name, features=features, trained_on=trained_on, train_rate=train_rate,
                    method=method, rate=rate, score=model.score(rows),
                )
            )
    return pd.concat(parts, ignore_index=True)


def run_detection_val() -> pd.DataFrame:
    return _run_detection("val")


def run_detection_test() -> pd.DataFrame:
    return _run_detection("test")


def run_importance(repeats: int = 20) -> pd.DataFrame:
    """Measure what each feature and feature group contributes, on validation images.

    * "shuffle": AUC lost when one feature (or group) is shuffled between images.
    * "only": AUC of a model retrained on one group alone.
    * "without": AUC of a model retrained without that group.

    All use the detectors trained on mixed rates.
    """
    train, val = mixed_rate_pairs(load_features("train")), mixed_rate_pairs(load_features("val"))
    models = joblib.load(MODELS_PATH)
    rng = np.random.default_rng(config.SEED)
    labels, rows = val["label"], []
    for name in MODEL_NAMES:
        model = models[name, "all", "replacement", MIXED]
        full = roc_auc_score(labels, model.score(val))
        rows.append({"model": name, "kind": "full", "name": "all", "value": full})
        targets = {**{feature: [feature] for feature in ALL_FEATURES}, **FEATURE_GROUPS}
        for target, columns in targets.items():
            drops = []
            for _ in range(repeats):
                shuffled = val.copy()
                shuffled[columns] = val[columns].to_numpy()[rng.permutation(len(val))]
                drops.append(full - roc_auc_score(labels, model.score(shuffled)))
            kind = "shuffle group" if target in FEATURE_GROUPS else "shuffle"
            rows.append({"model": name, "kind": kind, "name": target, "value": np.mean(drops)})
        for group, columns in FEATURE_GROUPS.items():
            rest = [feature for feature in ALL_FEATURES if feature not in columns]
            for kind, chosen in (("only", columns), ("without", rest)):
                auc = roc_auc_score(labels, train_detector(train, name, chosen).score(val))
                rows.append({"model": name, "kind": kind, "name": group, "value": auc})
    return pd.DataFrame(rows)


# --- Command line ------------------------------------------------------------------
EXPERIMENTS = {
    "quality": run_quality,
    "recovery": run_recovery,
    "detection_models": run_detection_models,
    "detection_val": run_detection_val,
    "importance": run_importance,
    "detection_test": run_detection_test,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a StegoLab experiment.")
    parser.add_argument("name", choices=EXPERIMENTS)
    name = parser.parse_args().name
    results = EXPERIMENTS[name]()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    # Per-image detection scores are long, so they are stored compressed.
    compress = name in ("detection_val", "detection_test")
    path = config.RESULTS_DIR / (f"{name}.csv.gz" if compress else f"{name}.csv")
    results.to_csv(
        path, index=False, float_format="%.8g", lineterminator="\n",
        compression={"method": "gzip", "mtime": 1} if compress else None,
    )
    print(f"Saved {len(results):,} rows to {path}")


if __name__ == "__main__":
    main()
