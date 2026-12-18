"""Full-reference quality metrics for comparing a cover with its stego image."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

PEAK = 255.0  # largest value of an 8-bit sample
SSIM_WINDOW = 11  # side of the Gaussian window, in pixels


def _check_pair(cover: np.ndarray, stego: np.ndarray) -> None:
    if cover.dtype != np.uint8 or stego.dtype != np.uint8:
        raise ValueError("Both images must be uint8 arrays")
    if cover.shape != stego.shape:
        raise ValueError(f"Image shapes differ: {cover.shape} and {stego.shape}")


def mse(cover: np.ndarray, stego: np.ndarray) -> float:
    """Mean squared error. 0 means identical."""
    _check_pair(cover, stego)
    # Convert first: subtracting uint8 arrays would wrap around.
    return float(np.mean((cover.astype(np.float64) - stego) ** 2))


def psnr(cover: np.ndarray, stego: np.ndarray) -> float:
    """Peak signal-to-noise ratio in decibels. Infinite for identical images."""
    error = mse(cover, stego)
    return float("inf") if error == 0 else float(10 * np.log10(PEAK**2 / error))


def ssim(cover: np.ndarray, stego: np.ndarray) -> float:
    """Structural similarity index. 1 means identical.

    Uses the settings of Wang et al. (2004): an 11 x 11 Gaussian window with
    sigma 1.5, K1 = 0.01 and K2 = 0.03. Returns NaN if the image is smaller than
    the window, where SSIM is not defined.
    """
    _check_pair(cover, stego)
    if min(cover.shape[:2]) < SSIM_WINDOW:
        return float("nan")
    return float(
        structural_similarity(
            cover, stego, data_range=PEAK, gaussian_weights=True, sigma=1.5,
            use_sample_covariance=False, channel_axis=2 if cover.ndim == 3 else None,
        )
    )


def compare(cover: np.ndarray, stego: np.ndarray) -> dict[str, float]:
    """Return all three metrics plus the fraction of samples that changed."""
    return {
        "mse": mse(cover, stego),
        "psnr": psnr(cover, stego),
        "ssim": ssim(cover, stego),
        "changed": float(np.mean(cover != stego)),
    }


def expected_mse(rate: float) -> float:
    """Expected MSE of LSB replacement with random bits at ``rate`` bits per sample.

    A used sample already holds the right bit half the time. Otherwise it changes
    by exactly 1, so the expected squared error is ``rate / 2`` for any image.
    """
    return rate / 2


def expected_psnr(rate: float) -> float:
    """PSNR in decibels corresponding to :func:`expected_mse`."""
    return float(10 * np.log10(PEAK**2 / expected_mse(rate)))
