"""Long-running experiments. Each writes one CSV to ``results/`` for the notebooks.

Run from the project root::

    python -m src.experiments quality     # capacity against image quality
    python -m src.experiments recovery    # which edits a hidden message survives

Both use training images only, so the test set stays unseen.
"""

from __future__ import annotations

import argparse
import io

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from src import config
from src.dataset_preparation import load_cover, load_splits, make_stego
from src.decoder import decode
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


# --- Command line ------------------------------------------------------------------
EXPERIMENTS = {"quality": run_quality, "recovery": run_recovery}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a StegoLab experiment.")
    parser.add_argument("name", choices=EXPERIMENTS)
    name = parser.parse_args().name
    results = EXPERIMENTS[name]()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.csv"
    results.to_csv(path, index=False, float_format="%.8g", lineterminator="\n")
    print(f"Saved {len(results):,} rows to {path}")


if __name__ == "__main__":
    main()
