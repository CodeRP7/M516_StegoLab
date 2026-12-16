"""Tests for key derivation and authenticated encryption."""

import pytest

from src import encryption
from src.errors import MessageNotFoundError

SALT, NONCE, CONTEXT = bytes(16), bytes(12), b"context"


def test_round_trip_and_tag_length():
    key = bytes(32)
    ciphertext = encryption.encrypt(b"secret", key, NONCE, CONTEXT)
    assert b"secret" not in ciphertext
    assert len(ciphertext) == len(b"secret") + encryption.TAG_BYTES
    assert encryption.decrypt(ciphertext, key, NONCE, CONTEXT) == b"secret"


def test_any_change_is_rejected():
    key = bytes(32)
    ciphertext = encryption.encrypt(b"secret", key, NONCE, CONTEXT)
    for index in range(len(ciphertext)):
        damaged = bytearray(ciphertext)
        damaged[index] ^= 1
        with pytest.raises(MessageNotFoundError):
            encryption.decrypt(bytes(damaged), key, NONCE, CONTEXT)
    for arguments in (
        (ciphertext, bytes([1]) * 32, NONCE, CONTEXT),
        (ciphertext, key, bytes([1]) * 12, CONTEXT),
        (ciphertext, key, NONCE, b"other"),
    ):
        with pytest.raises(MessageNotFoundError):
            encryption.decrypt(*arguments)


def test_keys_are_deterministic_separate_and_salted():
    keys = encryption.derive_keys("pass", SALT)
    assert keys == encryption.derive_keys("pass", SALT)
    assert len(keys.encryption) == len(keys.positions) == 32
    assert keys.encryption != keys.positions
    assert keys != encryption.derive_keys("pass", bytes([1]) * 16)
    assert keys != encryption.derive_keys("Pass", SALT)


def test_equivalent_unicode_passphrases_match():
    assert encryption.derive_keys("café", SALT) == encryption.derive_keys("café", SALT)


def test_empty_passphrase_is_rejected():
    with pytest.raises(ValueError):
        encryption.derive_keys("", SALT)
