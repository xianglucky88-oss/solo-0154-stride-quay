"""Compatibility entry point for the sparse-dictionary workflow.

The implementation lives in :mod:`stridequay.sparse`; this module re-exports
its full public API so ``from stridequay.sparse_dictionary import ...`` works.
"""
from .sparse import *  # noqa: F401,F403
from . import sparse as _implementation  # noqa: F401

__all__ = list(_implementation.__all__)
