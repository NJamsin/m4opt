"""This module contains builtin settings for supported Networks (combinations of missions)."""

from ._core import Network
from ._tarot import tarot
from ._ground import ground

__all__ = (
    "Network",
    "tarot",
    "ground"
)
