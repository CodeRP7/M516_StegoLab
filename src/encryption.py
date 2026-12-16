"""Passphrase-based authenticated encryption, using the ``cryptography`` library.

* scrypt turns the passphrase and a random salt into two independent keys: one
  for encryption, one for choosing pixel positions.
* AES-256-GCM encrypts the message and detects any change to the ciphertext.

No cryptographic algorithm is implemented here; this module only combines
standard ones.
"""

from __future__ import annotations

import unicodedata
from typing import NamedTuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from src.errors import MessageNotFoundError

SALT_BYTES = 16
NONCE_BYTES = 12
TAG_BYTES = 16

# About 128 MB of memory per guess, to slow down passphrase guessing.
# Changing any of these makes existing stego images unreadable.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**17, 8, 1


class Keys(NamedTuple):
    encryption: bytes
    positions: bytes


def derive_keys(passphrase: str, salt: bytes) -> Keys:
    """Derive the encryption key and the pixel-position key."""
    if not passphrase:
        raise ValueError("The passphrase must not be empty")
    # The same accented text can be typed as different code points; unify them.
    secret = unicodedata.normalize("NFC", passphrase).encode("utf-8")
    material = Scrypt(salt=salt, length=64, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P).derive(secret)
    return Keys(encryption=material[:32], positions=material[32:])


def encrypt(plaintext: bytes, key: bytes, nonce: bytes, context: bytes) -> bytes:
    """Encrypt and authenticate; returns ciphertext followed by a 16-byte tag.

    ``context`` is not encrypted, but decryption fails if it has changed. A nonce
    must never be reused with the same key.
    """
    return AESGCM(key).encrypt(nonce, plaintext, context)


def decrypt(ciphertext: bytes, key: bytes, nonce: bytes, context: bytes) -> bytes:
    """Reverse :func:`encrypt`, or raise ``MessageNotFoundError``."""
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, context)
    except InvalidTag as error:
        raise MessageNotFoundError from error
