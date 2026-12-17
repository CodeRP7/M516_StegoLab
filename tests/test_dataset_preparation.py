"""Tests for dataset validation, extraction and leakage-free splitting.

They use small synthetic data, so they run without downloading BOSSBase.
"""

import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import dataset_preparation as dp


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_inventory(n=1_000):
    return pd.DataFrame({"image_id": range(1, n + 1), "pixel_sha256": [f"h{i}" for i in range(n)]})


def make_pairs(*pairs):
    return pd.DataFrame(pairs, columns=["image_a", "image_b"], dtype=int)


# --- Loading -----------------------------------------------------------------
def test_load_cover_preserves_every_pixel(tmp_path, rng):
    pixels = rng.integers(0, 256, (512, 512), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "1.pgm")
    loaded = dp.load_cover(tmp_path / "1.pgm")
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, pixels)


def test_load_cover_rejects_bad_files(tmp_path):
    Image.new("L", (64, 64)).save(tmp_path / "small.pgm")
    Image.new("RGB", (512, 512)).save(tmp_path / "colour.png")
    (tmp_path / "text.pgm").write_text("not an image")
    Image.new("L", (512, 512)).save(tmp_path / "cut.pgm")
    (tmp_path / "cut.pgm").write_bytes((tmp_path / "cut.pgm").read_bytes()[:1_000])
    for name in ("small.pgm", "colour.png", "text.pgm", "cut.pgm", "missing.pgm"):
        with pytest.raises(dp.DatasetError):
            dp.load_cover(tmp_path / name)


# --- Extraction --------------------------------------------------------------
def test_extract_writes_only_numbered_pgms_inside_destination(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("set/1.pgm", b"one")
        bundle.writestr("../../2.pgm", b"two")
        bundle.writestr("set/readme.txt", b"ignored")
    assert dp.extract_archive(archive, tmp_path / "out", expected_sha256=None) == 2
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["1.pgm", "2.pgm"]
    assert len(list(tmp_path.parent.glob("2.pgm"))) == 0


def test_extract_rejects_wrong_checksum_and_missing_archive(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("1.pgm", b"one")
    with pytest.raises(dp.DatasetError, match="checksum"):
        dp.extract_archive(archive, tmp_path / "out", expected_sha256="0" * 64)
    with pytest.raises(dp.DatasetError, match="not found"):
        dp.extract_archive(tmp_path / "none.zip", tmp_path / "out")


# --- Description and near duplicates -----------------------------------------
def test_describe_image_known_values():
    pixels = np.zeros((512, 512), dtype=np.uint8)
    pixels[:, 1::2] = 255
    stats = dp.describe_image(pixels)
    assert stats["mean"] == 127.5
    assert stats["n_levels"] == 2
    assert stats["frac_black"] == stats["frac_white"] == stats["lsb_ones"] == 0.5
    assert stats["texture"] == 255


def test_near_duplicates_found_across_chunks_but_not_flat_images(rng):
    scene = np.kron(rng.integers(0, 200, (32, 32)), np.ones((16, 16))).astype(np.uint8)
    other = np.kron(rng.integers(0, 200, (32, 32)), np.ones((16, 16))).astype(np.uint8)
    flat = np.full((512, 512), 9, dtype=np.uint8)
    images = [scene, other, flat, flat, scene + 5]  # last one: same scene, brighter
    thumbnails = np.stack([dp._thumbnail(image) for image in images])
    pairs = dp.find_near_duplicates(np.arange(10, 15), thumbnails, threshold=0.97, chunk=2)
    assert pairs[["image_a", "image_b"]].to_numpy().tolist() == [[10, 14]]


# --- Splitting ---------------------------------------------------------------
def test_split_sizes_and_nested_subsets():
    splits = dp.create_splits(make_inventory(), make_pairs(), subset_sizes={"dev": 50, "main": 500})
    assert splits["split"].value_counts().to_dict() == {"train": 600, "val": 200, "test": 200}
    dev = splits[splits["subset"] == "dev"]
    main = splits[splits["subset"].isin(["dev", "main"])]
    assert dev["split"].value_counts().to_dict() == {"train": 30, "val": 10, "test": 10}
    assert main["split"].value_counts().to_dict() == {"train": 300, "val": 100, "test": 100}


def test_split_is_reproducible_and_depends_on_seed():
    first, again, other = (
        dp.create_splits(make_inventory(), make_pairs(), seed=seed) for seed in (1, 1, 2)
    )
    pd.testing.assert_frame_equal(first, again)
    assert not first["split"].equals(other["split"])


def test_split_does_not_depend_on_inventory_row_order():
    inventory = make_inventory()
    shuffled = inventory.sample(frac=1, random_state=3)
    pd.testing.assert_frame_equal(
        dp.create_splits(inventory, make_pairs()), dp.create_splits(shuffled, make_pairs())
    )


def test_related_images_share_a_split_for_many_seeds():
    chains = make_pairs(*[(i, i + 1) for i in range(1, 900) if i % 5])  # groups of five
    for seed in range(20):
        splits = dp.create_splits(make_inventory(), chains, seed=seed).set_index("image_id")
        assert (splits["split"][chains["image_a"]].to_numpy()
                == splits["split"][chains["image_b"]].to_numpy()).all()


def test_exact_copies_are_dropped_even_when_paired():
    inventory = make_inventory()
    inventory.loc[inventory["image_id"] == 500, "pixel_sha256"] = "h0"  # copy of image 1
    splits = dp.create_splits(inventory, make_pairs((1, 500)))
    assert len(splits) == 999
    assert 1 in splits["image_id"].values and 500 not in splits["image_id"].values


def test_validate_splits_detects_leakage():
    leaking = pd.DataFrame({"image_id": [1, 2], "scene_group": [0, 0], "split": ["train", "test"]})
    with pytest.raises(dp.DatasetError, match="leakage"):
        dp.validate_splits(leaking)


def test_require_data_explains_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(dp.config, "COVER_DIR", tmp_path)
    with pytest.raises(dp.DatasetError, match="BOSSBase images not found"):
        dp.require_data()
    (tmp_path / "1.pgm").write_bytes(b"")
    dp.require_data()
    with pytest.raises(dp.DatasetError, match="table.csv not found"):
        dp.require_data(tmp_path / "table.csv")


def test_load_splits_is_nested(tmp_path):
    path = tmp_path / "splits.csv"
    dp.create_splits(
        make_inventory(), make_pairs(), subset_sizes={"dev": 50, "main": 500}
    ).to_csv(path, index=False)
    sizes = [len(dp.load_splits(name, path)) for name in ("dev", "main", "full")]
    assert sizes == [50, 500, 1_000]
    with pytest.raises(ValueError):
        dp.load_splits("huge", path)
