"""Held-out feature loss entry point; implementation lives in :mod:`stridequay.sparse`."""
from .sparse import *  # noqa: F401,F403
from . import sparse as _implementation  # noqa: F401

__all__ = list(_implementation.__all__)
