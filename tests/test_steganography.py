"""Tests for hiding and recovering messages, including expected failures."""

import hashlib
import io
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from src import config, encoder
from src.dataset_preparation import load_cover, load_splits, make_stego
from src.decoder import decode
from src.encoder import encode, keyed_positions, load_image, max_message_bytes, save_stego, to_png
from src.errors import CapacityError, InvalidImageError, MessageNotFoundError

PASSPHRASE = "correct horse battery staple"


def noise(shape=(64, 64), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


# --- Recovery ----------------------------------------------------------------
@pytest.mark.parametrize("message", ["x", "Hello, world!", "வணக்கம் 🔐 naïve\nline two\t", " spaces "])
@pytest.mark.parametrize("shape", [(64, 64), (40, 70), (50, 40, 3)])
def test_message_is_recovered_exactly(message, shape):
    assert decode(encode(noise(shape), message, PASSPHRASE), PASSPHRASE) == message


@pytest.mark.parametrize("level", [0, 255])
def test_recovery_from_saturated_images(level):
    cover = np.full((64, 64), level, dtype=np.uint8)
    assert decode(encode(cover, "edge case", PASSPHRASE), PASSPHRASE) == "edge case"


@pytest.mark.parametrize("shape", [(64, 64), (37, 41)])  # 37 x 41 is not a multiple of 8
def test_capacity_limit_is_exact(shape):
    cover = noise(shape)
    full = "a" * max_message_bytes(cover)
    assert decode(encode(cover, full, PASSPHRASE), PASSPHRASE) == full
    with pytest.raises(CapacityError):
        encode(cover, full + "a", PASSPHRASE)


def test_capacity_counts_bytes_not_characters():
    cover = noise()
    with pytest.raises(CapacityError):
        encode(cover, "é" * max_message_bytes(cover), PASSPHRASE)


# --- Effect on the image -----------------------------------------------------
def test_embedding_changes_only_lsbs_and_not_the_input():
    cover = noise()
    original = cover.copy()
    stego = encode(cover, "a" * 400, PASSPHRASE)
    np.testing.assert_array_equal(cover, original)
    assert stego.shape == cover.shape and stego.dtype == np.uint8
    np.testing.assert_array_equal(stego >> 1, cover >> 1)
    assert 0 < (stego != cover).sum() <= (400 + encoder.OVERHEAD_BYTES) * 8


def test_same_message_embeds_differently_each_time():
    cover = noise()
    first, second = (encode(cover, "same", PASSPHRASE) for _ in range(2))
    assert not np.array_equal(first, second)


# --- Failures ----------------------------------------------------------------
def test_wrong_passphrase_and_clean_image_give_the_same_error():
    messages = set()
    for pixels, passphrase in [
        (encode(noise(), "secret", PASSPHRASE), "wrong"),
        (noise(), PASSPHRASE),
        (np.zeros((64, 64), dtype=np.uint8), PASSPHRASE),
        (np.zeros((4, 4), dtype=np.uint8), PASSPHRASE),
    ]:
        with pytest.raises(MessageNotFoundError) as caught:
            decode(pixels, passphrase)
        messages.add(str(caught.value))
    assert len(messages) == 1


def test_flipping_any_payload_lsb_is_detected():
    cover = noise()
    full = encode(cover, "a" * max_message_bytes(cover), PASSPHRASE)  # every pixel is used
    for index in np.random.default_rng(1).choice(full.size, 10, replace=False):
        damaged = full.copy()
        damaged.flat[index] ^= 1
        with pytest.raises(MessageNotFoundError):
            decode(damaged, PASSPHRASE)


def test_empty_inputs_and_bad_arrays_are_rejected():
    with pytest.raises(ValueError):
        encode(noise(), "", PASSPHRASE)
    with pytest.raises(ValueError):
        encode(noise(), "message", "")
    with pytest.raises(CapacityError):
        encode(noise((8, 8)), "message", PASSPHRASE)
    for bad in (noise().astype(float), noise((10, 10, 4)), [[1, 2]]):
        with pytest.raises(InvalidImageError):
            encode(bad, "message", PASSPHRASE)


# --- Files -------------------------------------------------------------------
@pytest.mark.parametrize(
    "shape, suffix",
    [((64, 64), ".png"), ((64, 64), ".bmp"), ((64, 64), ".pgm"), ((40, 40, 3), ".png"), ((40, 40, 3), ".ppm")],
)
def test_round_trip_through_lossless_files(tmp_path, shape, suffix):
    path = tmp_path / f"stego{suffix}"
    save_stego(encode(noise(shape), "through a file", PASSPHRASE), path)
    assert decode(load_image(path, stego=True), PASSPHRASE) == "through a file"


def test_round_trip_through_memory():
    stego = encode(noise(), "no file needed", PASSPHRASE)
    assert decode(load_image(io.BytesIO(to_png(stego)), stego=True), PASSPHRASE) == "no file needed"


def test_jpeg_is_refused_for_stego_and_really_destroys_messages(tmp_path):
    stego = encode(noise(), "fragile", PASSPHRASE)
    path = tmp_path / "stego.jpg"
    with pytest.raises(InvalidImageError):
        save_stego(stego, path)
    Image.fromarray(stego).save(path, quality=100, subsampling=0)
    with pytest.raises(InvalidImageError, match="lossless"):
        load_image(path, stego=True)
    with pytest.raises(MessageNotFoundError):
        decode(load_image(path), PASSPHRASE)  # a JPEG is fine as a cover, so it loads


def test_unsupported_files_are_rejected(tmp_path):
    Image.new("RGBA", (64, 64)).save(tmp_path / "alpha.png")
    Image.fromarray(np.zeros((64, 64), dtype=np.uint16)).save(tmp_path / "sixteen.png")
    (tmp_path / "text.png").write_text("not an image")
    for name in ("alpha.png", "sixteen.png", "text.png", "missing.png"):
        with pytest.raises(InvalidImageError):
            load_image(tmp_path / name)


def test_corrupted_files_give_a_clear_error():
    """Pillow reports damage with several exception types, including SyntaxError."""
    good = to_png(noise((64, 64, 3)))
    rng = np.random.default_rng(1)
    for _ in range(3000):
        damaged = bytearray(good)
        for position in rng.integers(0, 300, rng.integers(1, 8)):
            damaged[position] = rng.integers(256)
        try:
            load_image(io.BytesIO(bytes(damaged)), stego=True)
        except InvalidImageError:
            pass


def test_encoder_command_accepts_any_file_name(tmp_path):
    save_stego(noise(), tmp_path / "cover.png")
    script = (
        "import getpass, sys; from src import encoder; "
        "getpass.getpass = lambda prompt: 'x'; sys.exit(encoder.main())"
    )
    output = tmp_path / "படம்.png"
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "cover.png"), str(output), "hi"],
        capture_output=True, cwd=config.PROJECT_ROOT, env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert decode(load_image(output, stego=True), "x") == "hi"


def test_empty_data_folder_setting_uses_the_default():
    result = subprocess.run(
        [sys.executable, "-c", "from src import config; print(config.DATA_DIR == config.PROJECT_ROOT / 'data')"],
        capture_output=True, text=True, cwd=config.PROJECT_ROOT, env={**os.environ, "STEGOLAB_DATA_DIR": ""},
    )
    assert result.stdout.strip() == "True"


def test_decoder_command_prints_any_language(tmp_path):
    """Runs a real process whose default output encoding cannot represent Tamil."""
    save_stego(encode(noise(), "வணக்கம் 🔐", PASSPHRASE), tmp_path / "stego.png")
    script = (
        "import getpass, sys; from src import decoder; "
        f"getpass.getpass = lambda prompt: {PASSPHRASE!r}; sys.exit(decoder.main())"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "stego.png")],
        capture_output=True, cwd=config.PROJECT_ROOT, env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout.decode("utf-8").strip() == "வணக்கம் 🔐"


# --- Format stability --------------------------------------------------------
def test_stego_format_has_not_changed(monkeypatch):
    """If this fails, images made by earlier versions can no longer be decoded."""
    monkeypatch.setattr(encoder.secrets, "token_bytes", lambda n: bytes(range(n)))
    cover = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
    assert keyed_positions(bytes(32), 10).tolist() == [2, 8, 9, 0, 3, 1, 7, 5, 6, 4]
    assert digest(encode(cover, "format check", "pass")) == (
        "aa79e0fb70e42850fff67bf09cedde37c7ae94a14120b498119f09a92e2cb6cc"
    )
    assert digest(make_stego(cover, 1, 0.4, seed=0)) == (
        "c86e1a03e1a6dc6ac2d3b34b4509c40d7246212099be72dd8df539056a1ef774"
    )


# --- Research stego generation -----------------------------------------------
@pytest.mark.parametrize("order", ["random", "sequential"])
@pytest.mark.parametrize("rate", config.EMBEDDING_RATES)
def test_make_stego_rate_and_reproducibility(rate, order):
    cover = noise((512, 512))
    stego = make_stego(cover, 7, rate, order)
    np.testing.assert_array_equal(stego, make_stego(cover, 7, rate, order))
    assert not np.array_equal(stego, make_stego(cover, 8, rate, order))
    np.testing.assert_array_equal(stego >> 1, cover >> 1)
    changed = np.flatnonzero(stego != cover)
    used = round(rate * cover.size)
    # Half the used pixels should change; allow five standard deviations.
    assert abs(changed.size - used / 2) < 5 * np.sqrt(used / 4)
    if order == "sequential":
        assert changed.max() < used
    else:  # spread over the whole image
        assert changed.max() > 0.99 * cover.size and changed.min() < 0.01 * cover.size


def test_matching_carries_the_same_bits_with_steps_of_one():
    for cover in (noise((512, 512)), np.zeros((64, 64), np.uint8), np.full((64, 64), 255, np.uint8)):
        replaced = make_stego(cover, 7, 0.4)
        matched = make_stego(cover, 7, 0.4, method="matching")
        np.testing.assert_array_equal(matched & 1, replaced & 1)
        assert np.abs(matched.astype(int) - cover).max() == 1
        np.testing.assert_array_equal(matched != cover, replaced != cover)


def test_make_stego_rejects_bad_arguments():
    for arguments in ((0.0,), (1.1,), (0.5, "spiral")):
        with pytest.raises(ValueError):
            make_stego(noise(), 1, *arguments)
    with pytest.raises(ValueError):
        make_stego(noise(), 1, 0.5, method="magic")


def test_random_bits_are_a_fair_stand_in_for_encrypted_messages():
    """Both payload types must look like uniform random bits, even for repetitive text."""
    cover = np.zeros((512, 512), dtype=np.uint8)  # LSBs of the stego are then the payload
    real = encode(cover, "a" * max_message_bytes(cover), PASSPHRASE)
    for stego in (real, make_stego(cover, 1, 1.0)):
        assert abs(stego.mean() - 0.5) < 5 * 0.5 / 512
        neighbour_agreement = (stego[:, 1:] == stego[:, :-1]).mean()
        assert abs(neighbour_agreement - 0.5) < 5 * 0.5 / 512


# --- Real covers (skipped when BOSSBase is not on this computer) ---------------
@pytest.mark.skipif(not (config.COVER_DIR / "1.pgm").exists(), reason="BOSSBase not extracted")
@pytest.mark.parametrize("fill", [0.01, 0.5, 1.0])
def test_recovery_on_bossbase_training_covers(fill, tmp_path):
    image_ids = load_splits("dev").query("split == 'train'")["image_id"].head(20).tolist()
    for image_id in [*image_ids, 5215]:  # 5215: 85% black, the most saturated training image
        cover = load_cover(config.COVER_DIR / f"{image_id}.pgm")
        message = "StegoLab " * 4_000
        message = message[: int(fill * max_message_bytes(cover))]
        save_stego(encode(cover, message, PASSPHRASE), tmp_path / "stego.png")
        assert decode(load_image(tmp_path / "stego.png", stego=True), PASSPHRASE) == message
        (tmp_path / "stego.png").unlink()
