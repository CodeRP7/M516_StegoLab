"""Tests for the quality metrics, against hand-computed values where possible."""

import numpy as np
import pytest

from src import config
from src.dataset_preparation import make_stego
from src.image_metrics import compare, expected_mse, expected_psnr, mse, psnr, ssim


def noise(shape=(64, 64)):
    return np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)


@pytest.mark.parametrize("shape", [(64, 64), (64, 64, 3)])
def test_identical_images(shape):
    assert compare(noise(shape), noise(shape)) == {"mse": 0, "psnr": np.inf, "ssim": 1, "changed": 0}


def test_known_values():
    black = np.zeros((64, 64), dtype=np.uint8)
    white = np.full((64, 64), 255, dtype=np.uint8)
    assert mse(black, white) == 255**2  # would be 1 if uint8 subtraction wrapped around
    assert mse(white, black) == 255**2
    assert psnr(black, white) == 0
    one_off = black.copy()
    one_off[:32] = 1
    assert mse(black, one_off) == 0.5
    assert psnr(black, one_off) == pytest.approx(51.1411, abs=1e-4)


def test_ssim_matches_formula_for_flat_images():
    # For flat images SSIM reduces to (2ab + C1) / (a^2 + b^2 + C1), C1 = (0.01 * 255)^2.
    a, b, c1 = 100, 120, 2.55**2
    result = ssim(np.full((64, 64), a, np.uint8), np.full((64, 64), b, np.uint8))
    assert result == pytest.approx((2 * a * b + c1) / (a**2 + b**2 + c1), abs=1e-9)


def test_ssim_is_symmetric_and_falls_with_damage():
    cover = noise()
    light, heavy = (make_stego(cover, 1, rate) for rate in (0.1, 1.0))
    assert ssim(cover, light) == pytest.approx(ssim(light, cover))
    assert 1 > ssim(cover, light) > ssim(cover, heavy)


@pytest.mark.parametrize("rate", config.EMBEDDING_RATES)
def test_lsb_embedding_matches_expected_error(rate):
    cover = noise((512, 512))
    measured = compare(cover, make_stego(cover, 1, rate))
    assert measured["mse"] == pytest.approx(expected_mse(rate), rel=0.05)
    assert measured["psnr"] == pytest.approx(expected_psnr(rate), abs=0.25)
    assert measured["mse"] == measured["changed"]  # every change is exactly one level


def test_ssim_is_undefined_below_its_window_size():
    small = compare(noise((8, 200)), make_stego(noise((8, 200)), 1, 1.0))
    assert np.isnan(small["ssim"]) and small["mse"] > 0
    assert ssim(noise((11, 11)), noise((11, 11))) == 1


def test_mismatched_inputs_are_rejected():
    for other in (noise((32, 32)), noise().astype(float)):
        for metric in (mse, psnr, ssim):
            with pytest.raises(ValueError):
                metric(noise(), other)
