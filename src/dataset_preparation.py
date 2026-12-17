"""Prepare BOSSBase 1.01: verify, extract, inventory and split cover images.

Run the steps in order from the project root::

    python -m src.dataset_preparation extract
    python -m src.dataset_preparation inventory
    python -m src.dataset_preparation split

or all of them with ``python -m src.dataset_preparation all``.

Splitting happens on *cover* images, before any stego image exists. Every stego
variant later inherits its cover's split, so a pair can never straddle two sets.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image, UnidentifiedImageError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src import config
from src.encoder import embed_bits, keyed_positions

_MEMBER_PATTERN = re.compile(r"^\d+\.pgm$")
_THUMBNAIL_SIZE = 32


class DatasetError(RuntimeError):
    """Raised when the dataset is missing, damaged or not as expected."""


# --- Acquisition -------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def extract_archive(
    archive: Path = config.ARCHIVE_PATH,
    destination: Path = config.COVER_DIR,
    expected_sha256: str | None = config.ARCHIVE_SHA256,
) -> int:
    """Verify the archive and extract its PGM images into a flat folder.

    Only members named ``<number>.pgm`` are written, always directly inside
    ``destination``, so a malicious path in the archive cannot escape it.
    Images already extracted at the right size are skipped.

    Returns the number of images in the archive.
    """
    if not archive.is_file():
        raise DatasetError(f"Archive not found: {archive}. Download it from {config.DATASET_URL}")
    if expected_sha256 is not None and (actual := sha256_file(archive)) != expected_sha256:
        raise DatasetError(f"Archive checksum mismatch: expected {expected_sha256}, got {actual}")

    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = PurePosixPath(member.filename).name
            if member.is_dir() or not _MEMBER_PATTERN.match(name):
                continue
            count += 1
            target = destination / name
            if target.exists() and target.stat().st_size == member.file_size:
                continue
            with bundle.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
    if count == 0:
        raise DatasetError(f"No PGM images found in {archive}")
    return count


# --- Loading and inventory ---------------------------------------------------
def load_cover(path: Path, expected_shape: tuple[int, int] = config.IMAGE_SHAPE) -> np.ndarray:
    """Load one cover as a ``uint8`` array, rejecting anything unexpected."""
    try:
        with Image.open(path) as image:
            if image.mode != "L":
                raise DatasetError(f"{path.name}: expected 8-bit grayscale, got mode {image.mode}")
            pixels = np.array(image)
    except (UnidentifiedImageError, OSError, ValueError) as error:  # ValueError: truncated PGM
        raise DatasetError(f"{path.name}: cannot be read as an image ({error})") from error
    if pixels.shape != expected_shape:
        raise DatasetError(f"{path.name}: expected shape {expected_shape}, got {pixels.shape}")
    return pixels


def describe_image(pixels: np.ndarray) -> dict[str, float | int | str]:
    """Summarise one image with the properties that matter for LSB embedding."""
    values = pixels.astype(np.int16)
    return {
        "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": int(values.min()),
        "max": int(values.max()),
        "n_levels": int(np.unique(pixels).size),
        "frac_black": float((pixels == 0).mean()),
        "frac_white": float((pixels == 255).mean()),
        "lsb_ones": float((pixels & 1).mean()),
        # Mean absolute horizontal difference: a simple measure of texture.
        "texture": float(np.abs(np.diff(values, axis=1)).mean()),
    }


def _thumbnail(pixels: np.ndarray) -> np.ndarray:
    """Return a zero-mean, unit-norm thumbnail (all zeros for a flat image)."""
    height, width = pixels.shape
    size = _THUMBNAIL_SIZE
    blocks = pixels.reshape(size, height // size, size, width // size)
    small = blocks.mean(axis=(1, 3)).ravel()
    small -= small.mean()
    norm = np.linalg.norm(small)
    return (small / norm if norm > 1e-6 else np.zeros_like(small)).astype(np.float32)


def _inspect(path: Path) -> tuple[dict, np.ndarray]:
    pixels = load_cover(path)
    return {"image_id": int(path.stem), **describe_image(pixels)}, _thumbnail(pixels)


def find_near_duplicates(
    image_ids: np.ndarray, thumbnails: np.ndarray, threshold: float, chunk: int = 1_000
) -> pd.DataFrame:
    """List image pairs whose normalised thumbnails correlate >= ``threshold``."""
    pairs = []
    for start in range(0, len(thumbnails), chunk):
        similarity = thumbnails[start : start + chunk] @ thumbnails.T
        rows, cols = np.nonzero(similarity >= threshold)
        keep = cols > rows + start  # each unordered pair once, no self-matches
        rows, cols = rows[keep], cols[keep]
        pairs.append(
            pd.DataFrame(
                {
                    "image_a": image_ids[rows + start],
                    "image_b": image_ids[cols],
                    "correlation": similarity[rows, cols],
                }
            )
        )
    return pd.concat(pairs, ignore_index=True)


def build_inventory(
    cover_dir: Path = config.COVER_DIR,
    threshold: float = config.NEAR_DUPLICATE_THRESHOLD,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and describe every cover; also find near-duplicate pairs."""
    paths = sorted(cover_dir.glob("*.pgm"), key=lambda path: int(path.stem))
    if not paths:
        raise DatasetError(f"No PGM images in {cover_dir}. Run the 'extract' step first.")
    records, thumbnails = zip(
        *Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_inspect)(path) for path in paths)
    )
    inventory = pd.DataFrame(records)
    duplicates = find_near_duplicates(
        inventory["image_id"].to_numpy(), np.stack(thumbnails), threshold
    )
    return inventory, duplicates


# --- Splitting ---------------------------------------------------------------
def assign_scene_groups(image_ids: np.ndarray, near_duplicates: pd.DataFrame) -> np.ndarray:
    """Give images linked by near-duplicate pairs (directly or in a chain) one id.

    Pairs that mention an image outside ``image_ids`` are ignored.
    """
    known = near_duplicates["image_a"].isin(image_ids) & near_duplicates["image_b"].isin(image_ids)
    links = near_duplicates[known]
    position = pd.Series(np.arange(len(image_ids)), index=image_ids)
    left, right = position[links["image_a"]], position[links["image_b"]]
    graph = coo_matrix((np.ones(len(links)), (left, right)), shape=(len(image_ids),) * 2)
    return connected_components(graph, directed=False)[1]


def create_splits(
    inventory: pd.DataFrame,
    near_duplicates: pd.DataFrame,
    fractions: dict[str, float] = config.SPLIT_FRACTIONS,
    subset_sizes: dict[str, int] = config.SUBSET_SIZES,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Assign every image to train, val or test, and to nested subsets.

    Exact copies are dropped (the lowest image id is kept). Whole scene groups
    are then shuffled and dealt out, so near duplicates stay together.
    Subsets are nested (dev inside main inside full) and an image keeps its
    split in all of them: enlarging the experiment never moves a test image
    into training.
    """
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {fractions}")

    unique = inventory.sort_values("image_id").drop_duplicates("pixel_sha256")
    table = unique[["image_id"]].copy()
    table["scene_group"] = assign_scene_groups(table["image_id"].to_numpy(), near_duplicates)

    groups = np.unique(table["scene_group"])
    shuffled = np.random.default_rng(seed).permutation(groups)
    rank = pd.Series(np.arange(len(groups)), index=shuffled)
    table["order"] = table["scene_group"].map(rank)
    table = table.sort_values(["order", "image_id"]).reset_index(drop=True)

    # A group goes to the split that contains the position of its first image.
    first_position = table.index.to_series().groupby(table["order"]).transform("min")
    edges = np.round(np.cumsum(list(fractions.values())) * len(table)).astype(int)
    names = np.array(list(fractions))
    table["split"] = names[np.searchsorted(edges, first_position, side="right")]

    rank_in_split = table.groupby("split").cumcount()
    table["subset"] = "full"
    for name, size in sorted(subset_sizes.items(), key=lambda item: -item[1]):
        quota = table["split"].map({s: round(size * f) for s, f in fractions.items()})
        table.loc[rank_in_split < quota, "subset"] = name

    result = table[["image_id", "scene_group", "split", "subset"]]
    validate_splits(result)
    return result.sort_values("image_id").reset_index(drop=True)


def validate_splits(splits: pd.DataFrame) -> None:
    """Raise if any image repeats or any scene group spans two splits."""
    if splits["image_id"].duplicated().any():
        raise DatasetError("An image appears more than once in the split table")
    if (splits.groupby("scene_group")["split"].nunique() > 1).any():
        raise DatasetError("A scene group spans more than one split (data leakage)")


def require_data(*extra_files: Path) -> None:
    """Stop with a plain explanation if the dataset, or a needed file, is missing.

    Notebooks call this first, so a missing download is reported clearly instead
    of as an error deep inside a later cell.
    """
    if not (config.COVER_DIR / "1.pgm").is_file():
        raise DatasetError(
            f"BOSSBase images not found in {config.COVER_DIR}. This notebook needs them: "
            "see the Dataset section of README.md. Its saved outputs can still be read without them."
        )
    for path in extra_files:
        if not Path(path).is_file():
            raise DatasetError(
                f"{Path(path).name} not found. Build it first: see 'Reproduce the experiments' in README.md."
            )


def load_splits(subset: str = "main", path: Path = config.SPLITS_CSV) -> pd.DataFrame:
    """Load the saved split for ``subset`` ("dev", "main" or "full").

    Subsets are nested, so "main" includes the dev images and "full" is all.
    """
    nesting = {"dev": ["dev"], "main": ["dev", "main"], "full": ["dev", "main", "full"]}
    if subset not in nesting:
        raise ValueError(f"Unknown subset {subset!r}; choose from {list(nesting)}")
    if not path.is_file():
        raise DatasetError(f"Split file not found: {path}. Run the 'split' step first.")
    splits = pd.read_csv(path)
    validate_splits(splits)
    return splits[splits["subset"].isin(nesting[subset])].reset_index(drop=True)


# --- Stego generation --------------------------------------------------------
def make_stego(
    cover: np.ndarray,
    image_id: int,
    rate: float,
    order: str = "random",
    seed: int = config.SEED,
    method: str = "replacement",
) -> np.ndarray:
    """Embed reproducible random bits at ``rate`` bits per pixel.

    Encrypted messages look like random bits, so random bits stand in for them.
    Real encryption uses fresh randomness and could not be reproduced. Each
    (seed, image, rate, order) has its own independent bits and positions, and
    the same inputs always give the same stego image.

    ``order`` is "random" (pixels chosen pseudorandomly, as in the encoder) or
    "sequential" (pixels filled from the top-left corner).

    ``method`` is "replacement" (overwrite the LSB, as in the encoder) or
    "matching" (if the LSB is wrong, add or subtract 1 at random). Matching hides
    the same bits but avoids the even/odd asymmetry that replacement leaves.
    """
    if not 0 < rate <= 1:
        raise ValueError(f"The embedding rate must be in (0, 1], got {rate}")
    if order not in ("random", "sequential"):
        raise ValueError(f"Unknown embedding order {order!r}")
    if method not in ("replacement", "matching"):
        raise ValueError(f"Unknown embedding method {method!r}")

    def key(purpose: str) -> bytes:
        return hashlib.sha256(f"{purpose}|{seed}|{image_id}|{rate:.6f}|{order}".encode()).digest()

    count = round(rate * cover.size)

    def random_bits(purpose: str) -> np.ndarray:
        data = hashlib.shake_256(key(purpose)).digest(count // 8 + 1)
        return np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count]

    bits = random_bits("bits")
    if order == "random":
        positions = keyed_positions(key("positions"), cover.size)[:count]
    else:
        positions = np.arange(count)
    if method == "replacement":
        return embed_bits(cover, bits, positions)

    flat = cover.ravel().astype(np.int16)
    used = flat[positions]
    step = 2 * random_bits("signs").astype(np.int16) - 1
    step[used == 0] = 1  # stay within 0..255
    step[used == 255] = -1
    flat[positions] = used + step * ((used & 1) != bits)
    return flat.astype(np.uint8).reshape(cover.shape)


# --- Command line ------------------------------------------------------------
def _run_extract() -> None:
    count = extract_archive()
    if count != config.EXPECTED_IMAGE_COUNT:
        raise DatasetError(f"Expected {config.EXPECTED_IMAGE_COUNT} images, found {count}")
    print(f"Checksum verified; {count} images in {config.COVER_DIR}")


def _run_inventory() -> None:
    inventory, duplicates = build_inventory()
    config.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(config.INVENTORY_CSV, index=False, float_format="%.6f", lineterminator="\n")
    duplicates.to_csv(
        config.NEAR_DUPLICATES_CSV, index=False, float_format="%.6f", lineterminator="\n"
    )
    exact = int(inventory["pixel_sha256"].duplicated().sum())
    print(f"{len(inventory)} valid images; {exact} exact copies; {len(duplicates)} near-duplicate pairs")


def _run_split() -> None:
    if not config.INVENTORY_CSV.is_file():
        raise DatasetError("Inventory not found. Run the 'inventory' step first.")
    splits = create_splits(
        pd.read_csv(config.INVENTORY_CSV), pd.read_csv(config.NEAR_DUPLICATES_CSV)
    )
    splits.to_csv(config.SPLITS_CSV, index=False, lineterminator="\n")
    print(pd.crosstab(splits["subset"], splits["split"], margins=True))


def main() -> None:
    steps = {"extract": _run_extract, "inventory": _run_inventory, "split": _run_split}
    parser = argparse.ArgumentParser(description="Prepare the BOSSBase 1.01 cover images.")
    parser.add_argument("step", choices=[*steps, "all"])
    chosen = parser.parse_args().step
    for name in steps if chosen == "all" else [chosen]:
        steps[name]()


if __name__ == "__main__":
    main()
