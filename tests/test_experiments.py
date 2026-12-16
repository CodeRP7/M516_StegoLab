"""Tests for the experiment helpers."""

import numpy as np

from src import experiments
from src.dataset_preparation import load_splits


def test_experiments_use_only_training_images():
    splits = load_splits("full").set_index("image_id")["split"]
    image_ids = experiments._training_ids()
    assert len(image_ids) == 1_200
    assert set(splits[image_ids]) == {"train"}


def test_edits_do_what_their_names_say():
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    edited = {name: edit(pixels, 1) for name, edit in experiments.EDITS.items()}
    np.testing.assert_array_equal(edited["None (saved as PNG)"], pixels)
    assert (edited["One random pixel changed by 1"] != pixels).sum() == 1
    assert edited["Brightened by 1 level"].min() == pixels.min() + 1
    assert edited["One row cropped"].shape == (63, 64)
    assert edited["Saved as JPEG, quality 90"].shape == pixels.shape
