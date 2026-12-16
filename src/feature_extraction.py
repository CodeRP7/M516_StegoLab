"""Statistical features that may reveal LSB embedding in a grayscale image.

Features are grouped by what they measure, so whole groups can be compared:

=============  ==============================================================
intensity      First-order statistics of pixel values
histogram      Histogram shape, above all pairs of values (2k, 2k + 1)
pairs          Relationships between neighbouring pixels
variance       Local variance in 3 x 3 windows
residual       What remains after predicting a pixel from its neighbours
=============  ==============================================================

Three features are published LSB-replacement detectors that estimate the
embedding rate directly: RS analysis (Fridrich, Goljan and Du, 2001), sample
pairs (Dumitrescu, Wu and Wang, 2003) and weighted stego (Fridrich and Goljan,
2004). They are targeted at LSB *replacement* and are not expected to work on
other embedding methods.

Build a feature table from the project root with::

    python -m src.feature_extraction train
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.ndimage import convolve, uniform_filter

from src import config
from src.dataset_preparation import load_cover, load_splits, make_stego

_TINY = 1e-12
# Rate estimates far outside [0, 1] carry no extra meaning; limiting them keeps
# a few unusual images from dominating feature scaling.
_ESTIMATE_LIMITS = (-0.5, 1.5)

# Predicts a pixel from its eight neighbours (the "KB" filter).
_PREDICTOR = np.array([[-1, 2, -1], [2, 0, 2], [-1, 2, -1]]) / 4


def _limit(estimate: float) -> float:
    return float(np.clip(np.nan_to_num(estimate), *_ESTIMATE_LIMITS))


def _smaller_root(a: float, b: float, c: float) -> float:
    """Return the root of ax^2 + bx + c nearest zero (real part if complex)."""
    if abs(a) < _TINY:
        return 0.0 if abs(b) < _TINY else -c / b
    root = np.sqrt(complex(b * b - 4 * a * c))
    return min(((-b + root) / (2 * a)).real, ((-b - root) / (2 * a)).real, key=abs)


# --- Published detectors ---------------------------------------------------------
def sample_pairs_rate(pixels: np.ndarray) -> float:
    """Estimate the embedding rate with sample pairs analysis."""
    image = pixels.astype(np.int16)
    u = np.concatenate([image[:, :-1].ravel(), image[:-1].ravel()])
    v = np.concatenate([image[:, 1:].ravel(), image[1:].ravel()])
    even = v % 2 == 0
    x = np.sum(np.where(even, u < v, u > v))
    y = np.sum(np.where(even, u > v, u < v))
    same_pair = np.sum(u // 2 == v // 2)
    change_rate = _smaller_root(2.0 * same_pair, 2.0 * (2.0 * x - u.size), float(y - x))
    return _limit(2 * change_rate)


def _regular_minus_singular(image: np.ndarray) -> tuple[float, float]:
    """Return R - S under the RS mask [0, 1, 1, 0] and under its negative."""
    width = image.shape[1] // 4 * 4
    groups = image[:, :width].reshape(-1, 4)

    def roughness(g: np.ndarray) -> np.ndarray:
        return np.abs(np.diff(g, axis=1)).sum(axis=1)

    before = roughness(groups)
    positive, negative = groups.copy(), groups.copy()
    positive[:, 1:3] ^= 1  # swaps 2k and 2k + 1
    negative[:, 1:3] = ((negative[:, 1:3] + 1) ^ 1) - 1  # swaps 2k - 1 and 2k
    return tuple(np.mean(np.sign(roughness(g) - before)) for g in (positive, negative))


def rs_rate(pixels: np.ndarray) -> float:
    """Estimate the embedding rate with RS analysis.

    Near full capacity the estimate becomes unstable: regular and singular groups
    are then almost equally common, and the equation is close to degenerate.
    """
    image = pixels.astype(np.int16)
    d0, d0_negative = _regular_minus_singular(image)
    d1, d1_negative = _regular_minus_singular(image ^ 1)
    z = _smaller_root(2 * (d1 + d0), d0_negative - d1_negative - d1 - 3 * d0, d0 - d0_negative)
    return _limit(z / (z - 0.5)) if abs(z - 0.5) > _TINY else _ESTIMATE_LIMITS[1]


def weighted_stego_rate(pixels: np.ndarray) -> float:
    """Estimate the embedding rate with weighted stego analysis.

    If a pixel was changed, its prediction error tends to point away from its
    LSB-flipped value. Smooth areas predict best, so they get more weight.
    """
    image = pixels.astype(np.float64)
    error = image - convolve(image, _PREDICTOR, mode="reflect")
    toward_flipped = 1.0 - 2.0 * (pixels & 1)  # +1 for even pixels, -1 for odd
    weights = 1 / (5 + _local_variance(image))
    return _limit(-2 * np.sum(weights * toward_flipped * error) / np.sum(weights))


# --- Feature groups ----------------------------------------------------------------
def _local_variance(image: np.ndarray) -> np.ndarray:
    mean = uniform_filter(image, 3, mode="reflect")
    return np.maximum(uniform_filter(image**2, 3, mode="reflect") - mean**2, 0)


def intensity_features(pixels: np.ndarray) -> dict[str, float]:
    values = pixels.ravel().astype(np.float64)
    spread = values.std()
    standard = (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)
    return {
        "mean": values.mean(),
        "std": spread,
        "skewness": np.mean(standard**3),
        "kurtosis": np.mean(standard**4),
    }


def histogram_features(pixels: np.ndarray) -> dict[str, float]:
    counts = np.bincount(pixels.ravel(), minlength=256).astype(np.float64)
    share = counts / counts.sum()
    even, odd = counts[0::2], counts[1::2]
    used = even + odd > 10  # usual minimum for a chi-square test
    chi_square = np.sum((even[used] - odd[used]) ** 2 / (even[used] + odd[used]))

    # Embedding evens out (2k, 2k+1) but not the shifted pairs (2k+1, 2k+2), which
    # therefore show how uneven this image's histogram naturally is.
    pair_gap = np.abs(share[0::2] - share[1::2]).sum()
    shifted_gap = np.abs(share[1:-1:2] - share[2::2]).sum()
    spectrum = np.abs(np.fft.fft(share))[:128]
    return {
        "entropy": stats.entropy(share, base=2),
        "lsb_imbalance": abs(float((pixels & 1).mean()) - 0.5),
        "pov_chi_square": np.log1p(chi_square / max(used.sum(), 1)),
        "pov_gap": pair_gap,
        "pov_gap_ratio": np.log((pair_gap + 1e-4) / (shifted_gap + 1e-4)),
        "histogram_smoothness": np.sum(np.arange(128) * spectrum) / spectrum.sum(),
    }


def pair_features(pixels: np.ndarray) -> dict[str, float]:
    image = pixels.astype(np.int16)
    horizontal = image[:, 1:] - image[:, :-1]
    vertical = image[1:] - image[:-1]
    differences = np.abs(np.concatenate([horizontal.ravel(), vertical.ravel()]))
    lsb = pixels & 1
    agreement = np.mean(np.concatenate([(lsb[:, 1:] == lsb[:, :-1]).ravel(), (lsb[1:] == lsb[:-1]).ravel()]))
    centred = image - image.mean()
    power = max(np.mean(centred**2), _TINY)
    return {
        "neighbour_correlation": np.mean(centred[:, 1:] * centred[:, :-1]) / power,
        **{f"difference_{size}": np.mean(differences == size) for size in range(4)},
        "lsb_agreement": agreement,
        "sample_pairs_rate": sample_pairs_rate(pixels),
        "rs_rate": rs_rate(pixels),
    }


def variance_features(pixels: np.ndarray) -> dict[str, float]:
    variance = _local_variance(pixels.astype(np.float64))
    low, middle, high = np.percentile(variance, [10, 50, 90])
    return {
        "local_variance_p10": np.log1p(low),
        "local_variance_p50": np.log1p(middle),
        "local_variance_p90": np.log1p(high),
        "flat_share": np.mean(variance < 1e-6),
    }


def residual_features(pixels: np.ndarray) -> dict[str, float]:
    image = pixels.astype(np.int16)
    second = np.concatenate(
        [(image[:, :-2] - 2 * image[:, 1:-1] + image[:, 2:]).ravel(),
         (image[:-2] - 2 * image[1:-1] + image[2:]).ravel()]
    )
    size = np.abs(second)
    error = image - convolve(image.astype(np.float64), _PREDICTOR, mode="reflect")
    return {
        "residual_mean_abs": np.log1p(np.abs(error).mean()),
        "residual_median_abs": np.median(np.abs(error)),
        **{f"second_difference_{value}": np.mean(size == value) for value in range(4)},
        # Parity of the second difference depends only on the two outer LSBs.
        "second_difference_odd": np.mean(second % 2),
        "weighted_stego_rate": weighted_stego_rate(pixels),
    }


FEATURE_GROUPS = {
    "intensity": intensity_features,
    "histogram": histogram_features,
    "pairs": pair_features,
    "variance": variance_features,
    "residual": residual_features,
}


def extract_features(pixels: np.ndarray) -> dict[str, float]:
    """Return all features of one 8-bit grayscale image, always finite."""
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 2:
        raise ValueError("Expected a two-dimensional uint8 array (grayscale image)")
    if min(pixels.shape) < 8:
        raise ValueError("The image must be at least 8 x 8 pixels")
    return {
        name: float(value)
        for group in FEATURE_GROUPS.values()
        for name, value in group(pixels).items()
    }


def feature_group_names() -> dict[str, list[str]]:
    """Map each group to its feature names."""
    sample = np.zeros((8, 8), dtype=np.uint8)
    return {name: list(group(sample)) for name, group in FEATURE_GROUPS.items()}


# --- Feature tables ------------------------------------------------------------------
def _image_rows(image_id: int) -> list[dict]:
    cover = load_cover(config.COVER_DIR / f"{image_id}.pgm")
    variants = [("none", 0.0, cover)]
    variants += [("replacement", rate, make_stego(cover, image_id, rate)) for rate in config.DETECTION_RATES]
    variants += [("matching", rate, make_stego(cover, image_id, rate, method="matching")) for rate in config.MATCHING_RATES]
    return [
        {
            "image_id": image_id,
            "method": method,
            "rate": rate,
            "label": config.LABEL_COVER if method == "none" else config.LABEL_STEGO,
            **extract_features(pixels),
        }
        for method, rate, pixels in variants
    ]


def build_feature_table(image_ids: list[int], n_jobs: int = 8) -> pd.DataFrame:
    """Extract features for each cover (rate 0) and all its stego variants."""
    results = Parallel(n_jobs=n_jobs)(delayed(_image_rows)(image_id) for image_id in image_ids)
    return pd.DataFrame([row for rows in results for row in rows])


def feature_table_path(split: str):
    return config.FEATURES_DIR / f"main_{split}.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the feature table for one split.")
    parser.add_argument("split", choices=list(config.SPLIT_FRACTIONS))
    split = parser.parse_args().split
    image_ids = load_splits("main").query("split == @split")["image_id"].tolist()
    table = build_feature_table(image_ids)
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(feature_table_path(split), index=False, float_format="%.10g", lineterminator="\n")
    print(f"Saved {len(table):,} rows to {feature_table_path(split)}")


if __name__ == "__main__":
    main()
