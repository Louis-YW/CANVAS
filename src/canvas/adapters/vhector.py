#!/usr/bin/env python3
"""Thin adapter for the upstream vHector tokenizer and SVG serializer.

The upstream checkout is deliberately not vendored in this repository.  Pass
its path explicitly (or set ``VHECTOR_CODE``) when using this adapter.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover - optional inference dependency
    AutoTokenizer = None  # type: ignore[assignment,misc]


class VhectorAdapter:
    """Load a compatible vHector checkpoint without assuming local paths."""

    def __init__(self, model_path: str, upstream_path: str | None = None):
        if AutoTokenizer is None:
            raise ImportError(
                "VhectorAdapter requires transformers; install the inference extra"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        self.eos_id = int(
            self.tokenizer.convert_tokens_to_ids("<|end_of_svg|>")
        )
        raw_code_root = upstream_path or os.environ.get("VHECTOR_CODE")
        code_root = Path(raw_code_root) if raw_code_root else None
        if code_root is None or not code_root.is_dir():
            raise FileNotFoundError(
                "Set VHECTOR_CODE or pass upstream_path to the upstream "
                "vHector code directory."
            )
        sys.path.insert(0, str(code_root))
        try:
            from utils.conversion import from_prediction
        except ImportError as exc:
            raise ImportError(
                "the upstream path must expose utils.conversion.from_prediction"
            ) from exc

        self.from_prediction = from_prediction

    def prompt_ids(self, caption: str) -> list[int]:
        normalized = caption.strip()
        if not normalized.startswith("The image depicts "):
            normalized = "The image depicts " + normalized
        prompt = (
            f"### ImageDescription: {normalized}.\n"
            " ### SVG: <|begin_of_svg|><|begin_of_style|>"
        )
        return list(
            map(
                int,
                self.tokenizer(prompt, add_special_tokens=True).input_ids,
            )
        )


# Backwards-compatible name used by the reference runner.  The public API is
# intentionally path-configurable rather than tied to an experiment machine.
FrozenVhectorAdapter = VhectorAdapter
