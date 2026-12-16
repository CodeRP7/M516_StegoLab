"""Exceptions shown to users of the steganography module."""


class StegoLabError(Exception):
    """Base class for expected, explainable failures."""


class InvalidImageError(StegoLabError):
    """The image is unreadable or of an unsupported type."""


class CapacityError(StegoLabError):
    """The message does not fit in the image."""


class MessageNotFoundError(StegoLabError):
    """No message could be authenticated.

    A wrong passphrase, a modified image and an image with no message cannot be
    told apart. That is deliberate: a distinct "wrong passphrase" error would
    confirm to anyone that a hidden message exists.
    """

    def __init__(self) -> None:
        super().__init__(
            "No message recovered. The passphrase is wrong, the image was modified, "
            "or it contains no StegoLab message."
        )
