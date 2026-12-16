"""Tests for the steganalysis features."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src import feature_extraction as fe
from src.dataset_preparation import make_stego


@pytest.fixture(scope="module")
def cover():
    """A smooth synthetic scene with mild noise, resembling a photograph."""
    rng = np.random.default_rng(0)
    scene = gaussian_filter(rng.normal(size=(512, 512)), 12)
    scene = 120 + 45 * scene / scene.std() + rng.normal(scale=1.5, size=scene.shape)
    return np.clip(np.round(scene), 0, 255).astype(np.uint8)


def test_features_are_deterministic_and_do_not_modify_input(cover):
    original = cover.copy()
    assert fe.extract_features(cover) == fe.extract_features(cover)
    np.testing.assert_array_equal(cover, original)


def test_group_names_match_extracted_features(cover):
    names = [name for group in fe.feature_group_names().values() for name in group]
    assert names == list(fe.extract_features(cover))
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((64, 64), np.uint8),
        np.full((64, 64), 255, np.uint8),
        np.tile(np.array([0, 255], np.uint8), (64, 32)),
        np.random.default_rng(0).integers(0, 256, (64, 65), dtype=np.uint8),
        np.arange(64, dtype=np.uint8).reshape(8, 8),
    ],
    ids=["black", "white", "stripes", "noise", "tiny ramp"],
)
def test_extreme_images_give_finite_features(image):
    assert np.isfinite(list(fe.extract_features(image).values())).all()


def test_invalid_input_is_rejected(cover):
    for bad in (cover.astype(float), np.zeros((64, 64, 3), np.uint8), np.zeros((4, 4), np.uint8), [[1]]):
        with pytest.raises(ValueError):
            fe.extract_features(bad)


def test_simple_features_have_known_values():
    stripes = np.tile(np.array([10, 11], np.uint8), (64, 32))  # columns alternate 10, 11
    features = fe.extract_features(stripes)
    assert features["mean"] == 10.5
    assert features["std"] == 0.5
    assert features["entropy"] == pytest.approx(1)
    assert features["lsb_imbalance"] == 0
    assert features["pov_gap"] == 0  # levels 10 and 11 are equally common
    assert features["difference_0"] == features["difference_1"] == 0.5  # vertical, horizontal
    assert features["lsb_agreement"] == 0.5
    assert features["second_difference_0"] == features["second_difference_2"] == 0.5


@pytest.mark.parametrize("detector", [fe.sample_pairs_rate, fe.rs_rate, fe.weighted_stego_rate])
@pytest.mark.parametrize("rate", [0.0, 0.1, 0.2, 0.4, 0.6])
def test_detectors_estimate_the_true_rate(cover, detector, rate):
    image = make_stego(cover, 1, rate) if rate else cover
    assert detector(image) == pytest.approx(rate, abs=0.05)


def test_matching_evades_the_replacement_detectors(cover):
    """LSB matching is exactly what these detectors are not designed for."""
    stego = make_stego(cover, 1, 0.6, method="matching")
    assert abs(fe.weighted_stego_rate(stego)) < 0.1
    assert abs(fe.sample_pairs_rate(stego)) < 0.1


def test_embedding_evens_out_pairs_of_values():
    image = (np.random.default_rng(0).integers(0, 128, (256, 256)) * 2).astype(np.uint8)  # even only
    before = fe.histogram_features(image)
    after = fe.histogram_features(make_stego(image, 1, 1.0))
    assert before["pov_gap"] == 1
    assert after["pov_gap"] < 0.1
    assert after["pov_chi_square"] < before["pov_chi_square"]


def test_feature_table_pairs_each_cover_with_every_rate(monkeypatch, cover):
    monkeypatch.setattr(fe, "load_cover", lambda path: cover)
    table = fe.build_feature_table([1, 2], n_jobs=1)
    variants = len(fe.config.DETECTION_RATES) + len(fe.config.MATCHING_RATES)
    assert len(table) == 2 * (1 + variants)
    assert (table["label"] == (table["rate"] > 0)).all()
    assert (table.groupby("image_id")["label"].sum() == variants).all()
