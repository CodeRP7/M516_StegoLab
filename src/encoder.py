"""Hide an encrypted text message in an image by LSB replacement.

Payload layout, one bit per 8-bit sample::

    samples 0..127          salt (16 random bytes), in order
    key-dependent samples   nonce (12) | ciphertext length (4) | ciphertext + tag

Only the salt sits at fixed positions, and it is indistinguishable from random
bits. Finding the rest requires the passphrase.

Command line (asks for the passphrase)::

    python -m src.encoder cover.png stego.png "secret message"
"""

from __future__ import annotations

import argparse
import getpass
import io
import secrets
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from PIL import Image, ImageOps, UnidentifiedImageError

from src import encryption
from src.errors import CapacityError, InvalidImageError, StegoLabError

SALT_BITS = encryption.SALT_BYTES * 8
LENGTH_BYTES = 4
HEADER_BYTES = encryption.NONCE_BYTES + LENGTH_BYTES
OVERHEAD_BYTES = encryption.SALT_BYTES + HEADER_BYTES + encryption.TAG_BYTES

# Pillow format name by file suffix. All are lossless.
LOSSLESS_FORMATS = {".png": "PNG", ".bmp": "BMP", ".pgm": "PPM", ".ppm": "PPM"}


# --- Images ------------------------------------------------------------------
def load_image(source: str | Path | BinaryIO, *, stego: bool = False) -> np.ndarray:
    """Load an 8-bit grayscale or RGB image, from a path or open file, as ``uint8``.

    With ``stego=True`` the file must be in a lossless format, because lossy
    compression would already have destroyed any hidden message.
    """
    is_path = isinstance(source, (str, Path))
    name = Path(source).name if is_path else getattr(source, "name", "The image")
    try:
        with Image.open(source) as image:
            if stego and image.format not in LOSSLESS_FORMATS.values():
                raise InvalidImageError(
                    f"{name} is a {image.format} file. Hidden messages survive only in "
                    "lossless PNG, BMP, PGM or PPM files."
                )
            if image.mode not in ("L", "RGB"):
                raise InvalidImageError(
                    f"{name} has mode {image.mode}. Only 8-bit grayscale and RGB images "
                    "without transparency are supported."
                )
            if not stego:  # bake in camera rotation, since metadata is not kept
                image = ImageOps.exif_transpose(image)
            return np.array(image)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        # Pillow raises SyntaxError for some damaged PNG files.
        reason = "not a recognised image" if isinstance(error, UnidentifiedImageError) else error
        raise InvalidImageError(f"Cannot read {name}: {reason}") from error


def save_stego(pixels: np.ndarray, path: str | Path) -> None:
    """Save an array in a lossless format chosen by the file suffix."""
    path = Path(path)
    file_format = LOSSLESS_FORMATS.get(path.suffix.lower())
    if file_format is None:
        raise InvalidImageError(
            f"Cannot save as '{path.suffix}': use {', '.join(LOSSLESS_FORMATS)} so the "
            "message is not destroyed by compression."
        )
    check_pixels(pixels)
    Image.fromarray(pixels).save(path, format=file_format)


def to_png(pixels: np.ndarray) -> bytes:
    """Return the image as PNG file contents."""
    check_pixels(pixels)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def check_pixels(pixels: np.ndarray) -> None:
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
        raise InvalidImageError("Pixels must be a uint8 NumPy array")
    if not (pixels.ndim == 2 or (pixels.ndim == 3 and pixels.shape[2] == 3)):
        raise InvalidImageError(f"Expected a grayscale or RGB array, got shape {pixels.shape}")


# --- LSB primitives (shared by the decoder and the research pipeline) ---------
def keyed_positions(key: bytes, count: int) -> np.ndarray:
    """Return a pseudorandom permutation of ``range(count)`` fixed by a 32-byte key.

    Each index is paired with 32 bits of AES-256-CTR keystream, and the pairs are
    sorted. Packing both into one integer (keystream high, index low) makes the
    sort fast and breaks ties by index, so the result is always the same.
    NumPy's own shuffles are avoided because they may change between versions,
    which would make old stego images unreadable.
    """
    if count > 2**32:
        raise InvalidImageError("The image is too large")
    keystream = Cipher(algorithms.AES(key), modes.CTR(bytes(16))).encryptor()
    values = np.frombuffer(keystream.update(bytes(4 * count)), dtype="<u4").astype(np.uint64)
    packed = (values << np.uint64(32)) | np.arange(count, dtype=np.uint64)
    packed.sort()
    return (packed & np.uint64(0xFFFFFFFF)).astype(np.int64)


def embed_bits(pixels: np.ndarray, bits: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Return a copy with the LSBs at ``positions`` (flat indices) set to ``bits``."""
    flat = pixels.ravel().copy()
    flat[positions] = (flat[positions] & 0xFE) | bits
    return flat.reshape(pixels.shape)


def extract_bits(pixels: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Read the LSBs at ``positions`` (flat indices)."""
    return pixels.ravel()[positions] & 1


# --- Message embedding -------------------------------------------------------
def max_message_bytes(pixels: np.ndarray) -> int:
    """Return the longest UTF-8 message, in bytes, that fits in the image."""
    return max(0, pixels.size // 8 - OVERHEAD_BYTES)


def encode(pixels: np.ndarray, message: str, passphrase: str) -> np.ndarray:
    """Encrypt ``message`` and hide it in a copy of ``pixels``."""
    check_pixels(pixels)
    plaintext = message.encode("utf-8")
    if not plaintext:
        raise ValueError("The message must not be empty")
    if len(plaintext) > (limit := max_message_bytes(pixels)):
        raise CapacityError(f"The message needs {len(plaintext):,} bytes; this image holds {limit:,}.")

    # A fresh random salt gives every message its own keys.
    salt = secrets.token_bytes(encryption.SALT_BYTES)
    nonce = secrets.token_bytes(encryption.NONCE_BYTES)
    keys = encryption.derive_keys(passphrase, salt)
    length = (len(plaintext) + encryption.TAG_BYTES).to_bytes(LENGTH_BYTES, "big")
    ciphertext = encryption.encrypt(plaintext, keys.encryption, nonce, context=salt + length)

    bits = np.unpackbits(np.frombuffer(salt + nonce + length + ciphertext, dtype=np.uint8))
    hidden = SALT_BITS + keyed_positions(keys.positions, pixels.size - SALT_BITS)
    positions = np.concatenate([np.arange(SALT_BITS), hidden[: bits.size - SALT_BITS]])
    return embed_bits(pixels, bits, positions)


def main() -> int:
    parser = argparse.ArgumentParser(description="Hide an encrypted message in an image.")
    parser.add_argument("cover", type=Path, help="image to hide the message in")
    parser.add_argument("output", type=Path, help="new stego image (.png, .bmp, .pgm or .ppm)")
    parser.add_argument("message")
    args = parser.parse_args()
    # Windows may default to an encoding that cannot print every file name.
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.output.exists():
            raise StegoLabError(f"{args.output} already exists; choose another name.")
        pixels = load_image(args.cover)
        passphrase = getpass.getpass("Passphrase: ")
        if passphrase != getpass.getpass("Repeat passphrase: "):
            raise StegoLabError("The passphrases do not match.")
        save_stego(encode(pixels, args.message, passphrase), args.output)
    except (StegoLabError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    used = len(args.message.encode("utf-8"))
    print(f"Saved {args.output} ({used:,} of {max_message_bytes(pixels):,} message bytes used)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
