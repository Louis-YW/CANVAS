"""Interfaces for plugging a renderer and bounded visual reward into CANVAS."""

from .protocol import READY_PREFIX, RESPONSE_PREFIX, bounded_score

__all__ = ["READY_PREFIX", "RESPONSE_PREFIX", "bounded_score"]
