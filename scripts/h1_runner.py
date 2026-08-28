#!/usr/bin/env python3
"""Convenience entry point for the public CANVAS H1 runner."""

from __future__ import annotations

import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from canvas.h1_runner import main  # noqa: E402


if __name__ == "__main__":
    main()
