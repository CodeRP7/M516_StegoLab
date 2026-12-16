"""Recover a message hidden by :mod:`src.encoder`.

Command line (asks for the passphrase)::

    python -m src.decoder stego.png
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

import numpy as np

from src import encryption
from src.encoder import (
    HEADER_BYTES,
    OVERHEAD_BYTES,
    SALT_BITS,
    check_pixels,
    extract_bits,
    keyed_positions,
    load_image,
)
from src.errors import MessageNotFoundError, StegoLabError


def decode(pixels: np.ndarray, passphrase: str) -> str:
    """Extract, authenticate and decrypt the hidden message.

    Raises ``MessageNotFoundError`` if nothing can be authenticated; unverified
    data is never returned.
    """
    check_pixels(pixels)
    if pixels.size < OVERHEAD_BYTES * 8:
        raise MessageNotFoundError

    salt = np.packbits(extract_bits(pixels, np.arange(SALT_BITS))).tobytes()
    keys = encryption.derive_keys(passphrase, salt)
    hidden = SALT_BITS + keyed_positions(keys.positions, pixels.size - SALT_BITS)

    def read(start_byte: int, count: int) -> bytes:
        chosen = hidden[start_byte * 8 : (start_byte + count) * 8]
        return np.packbits(extract_bits(pixels, chosen)).tobytes()

    header = read(0, HEADER_BYTES)
    nonce, length = header[: encryption.NONCE_BYTES], header[encryption.NONCE_BYTES :]
    size = int.from_bytes(length, "big")
    # With a wrong passphrase the length is random, so check it before using it.
    if not encryption.TAG_BYTES < size <= hidden.size // 8 - HEADER_BYTES:
        raise MessageNotFoundError
    ciphertext = read(HEADER_BYTES, size)
    return encryption.decrypt(ciphertext, keys.encryption, nonce, context=salt + length).decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recover a hidden message from an image.")
    parser.add_argument("stego", type=Path, help="lossless image containing a message")
    args = parser.parse_args()
    # Windows may default to an encoding that cannot print every message.
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(decode(load_image(args.stego, stego=True), getpass.getpass("Passphrase: ")))
    except (StegoLabError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
