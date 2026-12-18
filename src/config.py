"""Central project settings: paths, seeds and experiment constants.

Images and the dataset archive go in the project's ``data`` folder, which Git
ignores. Set the ``STEGOLAB_DATA_DIR`` environment variable to keep them
somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DATA_DIR = Path(os.environ.get("STEGOLAB_DATA_DIR") or PROJECT_ROOT / "data")
ARCHIVE_PATH = DATA_DIR / "download" / "BOSSbase_1.01.zip"
COVER_DIR = DATA_DIR / "cover"

INVENTORY_CSV = METADATA_DIR / "inventory.csv"
SPLITS_CSV = METADATA_DIR / "splits.csv"
NEAR_DUPLICATES_CSV = METADATA_DIR / "near_duplicates.csv"

# --- Dataset ---------------------------------------------------------------
DATASET_URL = "https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"
# Computed from our own download; the source page publishes no checksum.
ARCHIVE_SHA256 = "9823e888d4cfa36e94a58676416ea840de3edf1eb663f605451abae3ba8c8524"
EXPECTED_IMAGE_COUNT = 10_000
IMAGE_SHAPE = (512, 512)

# --- Reproducibility and experiment design ----------------------------------
SEED = 20261216
SPLIT_FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}
SUBSET_SIZES = {"dev": 200, "main": 2_000}  # "full" means every usable image

# Thumbnails correlating at or above this are kept in the same split. Chosen by
# viewing candidate pairs: repeat shots of one scene are still common at 0.97-0.99.
# Grouping two merely similar scenes is harmless; separating a true pair is not.
NEAR_DUPLICATE_THRESHOLD = 0.97

LABEL_COVER = 0
LABEL_STEGO = 1
EMBEDDING_RATES = (0.05, 0.1, 0.2, 0.4, 0.6, 1.0)  # bits per pixel
# Detection is nearly perfect above 0.1, so lower rates are added to find its limit.
DETECTION_RATES = (0.01, 0.02, *EMBEDDING_RATES)
MATCHING_RATES = (0.1, 0.4, 1.0)  # rates at which LSB matching is also tested
