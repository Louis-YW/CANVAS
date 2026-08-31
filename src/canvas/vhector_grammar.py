#!/usr/bin/env python3
"""Incremental DFA logits mask for vHector's symbolic SVG vocabulary.

The processor blocks only tokens that are impossible under the checkpoint's
fixed style/path serialization. It does not inspect rendered images, sample
references, or quality metrics. In particular it enforces style-field order,
command parameter separators/counts, binary SVG arc flags, and balanced path/SVG
boundaries while leaving ordinary numeric token probabilities unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

try:  # vLLM is optional when using the parser/core utilities only.
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor
except ImportError:  # pragma: no cover - exercised only without vLLM installed
    class AdapterLogitsProcessor:  # type: ignore[no-redef]
        """Small import-time fallback for CPU-only parser tests."""

        pass


BEGIN_SVG = 128256
END_SVG = 128257
BEGIN_STYLE = 128258
BEGIN_PATH_M = 128259
MOVE = 128260
LINE = 128261
CURVE = 128262
ARC = 128263
COLOR = 128264
STROKE_WIDTH = 128265
STROKE = 128266
OPACITY = 128267
END_STYLE = 128268
SEP = 128269
NONE = 128270
END_PATH = 128271
CURRENT_COLOR = 128272
PAD = 128273

SEMANTIC_TOKENS = frozenset(range(BEGIN_SVG, PAD + 1))
PATH_COMMANDS = {MOVE: 2, LINE: 2, CURVE: 6, ARC: 7}
ZERO = 15
ONE = 16
DEFAULT_WHITESPACE_IDS = frozenset({220})
NEGATIVE_PREFIX_TOKEN_IDS = frozenset({12, 482})


@dataclass
class NumberGroup:
    context: str
    expected: int
    parameter_index: int = 0
    has_content: bool = False
    flag_complete: bool = False

    @property
    def complete(self) -> bool:
        return self.parameter_index == self.expected - 1 and self.has_content

    @property
    def arc_flag(self) -> bool:
        return self.context == "path_arc" and self.parameter_index in {3, 4}


@dataclass
class GrammarState:
    phase: str = "outside"
    group: NumberGroup | None = None
    invalid_reason: str | None = None
    semantic_token_count: int = 0
    masked_steps: int = 0
    strict_flag_steps: int = 0


@dataclass
class VhectorSvgGrammarLogitsProcessor:
    """vLLM-compatible callable with one fresh incremental state per request."""

    whitespace_token_ids: frozenset[int] = DEFAULT_WHITESPACE_IDS
    eos_token_ids: frozenset[int] = field(default_factory=frozenset)
    terminal_logit_bias: float = 0.0
    state: GrammarState = field(default_factory=GrammarState, init=False)
    _prompt_initialized: bool = field(default=False, init=False)
    _past_length: int = field(default=0, init=False)

    def clone(self) -> "VhectorSvgGrammarLogitsProcessor":
        return type(self)(
            whitespace_token_ids=self.whitespace_token_ids,
            eos_token_ids=self.eos_token_ids,
            terminal_logit_bias=self.terminal_logit_bias,
        )

    def _invalidate(self, reason: str) -> None:
        if self.state.invalid_reason is None:
            self.state.invalid_reason = reason
            self.state.phase = "invalid"
            self.state.group = None

    def _start_group(self, context: str, expected: int) -> None:
        self.state.group = NumberGroup(context=context, expected=expected)

    def _consume_group_boundary(self, token_id: int) -> bool:
        group = self.state.group
        if group is None or not group.complete:
            return False
        context = group.context
        if context == "style_color" and token_id == STROKE:
            self.state.group = None
            self.state.phase = "style_stroke_value"
            return True
        if context == "style_stroke" and token_id == STROKE_WIDTH:
            self.state.group = None
            self.state.phase = "style_width_value"
            return True
        if context == "style_width" and token_id == OPACITY:
            self.state.group = None
            self.state.phase = "style_opacity_value"
            return True
        if context == "style_opacity" and token_id == END_STYLE:
            self.state.group = None
            self.state.phase = "after_style"
            return True
        if context.startswith("path_"):
            if token_id in PATH_COMMANDS:
                self._start_group(
                    "path_arc" if token_id == ARC else "path_command",
                    PATH_COMMANDS[token_id],
                )
                self.state.phase = "path"
                return True
            if token_id == END_PATH:
                self.state.group = None
                self.state.phase = "after_path"
                return True
        return False

    def _step_group(self, token_id: int) -> None:
        group = self.state.group
        if group is None:
            self._invalidate("missing_number_group")
            return
        if token_id in self.whitespace_token_ids:
            return
        if token_id == SEP:
            if not group.has_content or group.parameter_index >= group.expected - 1:
                self._invalidate("separator_at_impossible_parameter_position")
                return
            group.parameter_index += 1
            group.has_content = False
            group.flag_complete = False
            return
        if token_id in SEMANTIC_TOKENS:
            if not self._consume_group_boundary(token_id):
                self._invalidate("semantic_boundary_before_parameter_group_complete")
            return
        if group.arc_flag:
            if group.flag_complete or token_id not in {ZERO, ONE}:
                self._invalidate("nonbinary_or_multitoken_arc_flag")
                return
            group.has_content = True
            group.flag_complete = True
            return
        group.has_content = True

    def _step(self, token_id: int) -> None:
        token_id = int(token_id)
        if self.state.invalid_reason is not None:
            return
        if token_id in SEMANTIC_TOKENS:
            self.state.semantic_token_count += 1
        if self.state.group is not None:
            self._step_group(token_id)
            return
        if token_id in self.whitespace_token_ids:
            return

        phase = self.state.phase
        if phase == "outside":
            if token_id == BEGIN_SVG:
                self.state.phase = "after_begin_svg"
            # Ordinary caption/prompt tokens before begin_of_svg are ignored.
            elif token_id in SEMANTIC_TOKENS:
                self._invalidate("semantic_token_before_begin_svg")
            return
        if phase == "after_begin_svg":
            if token_id == BEGIN_STYLE:
                self.state.phase = "style_expect_color"
            else:
                self._invalidate("expected_begin_style")
            return
        if phase == "style_expect_color":
            if token_id == COLOR:
                self.state.phase = "style_color_value"
            else:
                self._invalidate("expected_color_field")
            return
        if phase == "style_color_value":
            if token_id in {NONE, CURRENT_COLOR}:
                self.state.phase = "style_expect_stroke"
            elif token_id in SEMANTIC_TOKENS:
                self._invalidate("invalid_color_value_control")
            else:
                self._start_group("style_color", 3)
                self._step_group(token_id)
            return
        if phase == "style_expect_stroke":
            if token_id == STROKE:
                self.state.phase = "style_stroke_value"
            else:
                self._invalidate("expected_stroke_field")
            return
        if phase == "style_stroke_value":
            if token_id in {NONE, CURRENT_COLOR}:
                self.state.phase = "style_expect_width"
            elif token_id in SEMANTIC_TOKENS:
                self._invalidate("invalid_stroke_value_control")
            else:
                self._start_group("style_stroke", 3)
                self._step_group(token_id)
            return
        if phase == "style_expect_width":
            if token_id == STROKE_WIDTH:
                self.state.phase = "style_width_value"
            else:
                self._invalidate("expected_stroke_width_field")
            return
        if phase == "style_width_value":
            if token_id in SEMANTIC_TOKENS:
                self._invalidate("stroke_width_requires_number")
            else:
                self._start_group("style_width", 1)
                self._step_group(token_id)
            return
        if phase == "style_expect_opacity":
            if token_id == OPACITY:
                self.state.phase = "style_opacity_value"
            else:
                self._invalidate("expected_opacity_field")
            return
        if phase == "style_opacity_value":
            if token_id in SEMANTIC_TOKENS:
                self._invalidate("opacity_requires_number")
            else:
                self._start_group("style_opacity", 1)
                self._step_group(token_id)
            return
        if phase == "after_style":
            if token_id == BEGIN_PATH_M:
                self.state.phase = "path"
                self._start_group("path_command", 2)
            else:
                self._invalidate("expected_begin_path_move")
            return
        if phase == "after_path":
            if token_id == BEGIN_STYLE:
                self.state.phase = "style_expect_color"
            elif token_id == END_SVG:
                self.state.phase = "done"
            else:
                self._invalidate("expected_next_style_or_end_svg")
            return
        if phase == "done":
            if token_id not in self.eos_token_ids:
                self._invalidate("token_after_end_svg")
            return
        self._invalidate(f"unknown_phase:{phase}")

    def ingest(self, token_ids: Iterable[int]) -> None:
        for token_id in token_ids:
            self._step(int(token_id))

    def _allowed_semantic_tokens(self) -> set[int]:
        if self.state.invalid_reason is not None:
            return set(SEMANTIC_TOKENS)
        group = self.state.group
        if group is not None:
            if not group.has_content:
                return set()
            if group.parameter_index < group.expected - 1:
                return {SEP}
            if group.context == "style_color":
                return {STROKE}
            if group.context == "style_stroke":
                return {STROKE_WIDTH}
            if group.context == "style_width":
                return {OPACITY}
            if group.context == "style_opacity":
                return {END_STYLE}
            if group.context.startswith("path_"):
                return {*PATH_COMMANDS, END_PATH}
            return set()
        return {
            "outside": {BEGIN_SVG},
            "after_begin_svg": {BEGIN_STYLE},
            "style_expect_color": {COLOR},
            "style_color_value": {NONE, CURRENT_COLOR},
            "style_expect_stroke": {STROKE},
            "style_stroke_value": {NONE, CURRENT_COLOR},
            "style_expect_width": {STROKE_WIDTH},
            "style_width_value": set(),
            "style_expect_opacity": {OPACITY},
            "style_opacity_value": set(),
            "after_style": {BEGIN_PATH_M},
            "after_path": {BEGIN_STYLE, END_SVG},
            "done": set(self.eos_token_ids),
        }.get(self.state.phase, set())

    def constraint(self) -> dict[str, Any]:
        """Return the next-token constraint for tests and mechanism audits."""
        if self.state.invalid_reason is not None:
            return {"mode": "fallback", "reason": self.state.invalid_reason}
        group = self.state.group
        if group is not None and group.arc_flag:
            if not group.has_content:
                return {
                    "mode": "allow_only",
                    "token_ids": sorted({ZERO, ONE, *self.whitespace_token_ids}),
                    "reason": "binary_arc_flag",
                }
            return {
                "mode": "allow_only",
                "token_ids": sorted({SEP, *self.whitespace_token_ids}),
                "reason": "arc_flag_complete",
            }
        if group is None and self.state.phase in {
            "after_begin_svg",
            "style_expect_color",
            "style_expect_stroke",
            "style_expect_width",
            "style_expect_opacity",
            "after_style",
            "after_path",
            "done",
        }:
            return {
                "mode": "allow_only",
                "token_ids": sorted(
                    {*self._allowed_semantic_tokens(), *self.whitespace_token_ids}
                ),
                "reason": self.state.phase,
            }
        return {
            "mode": "block_semantic_except",
            "token_ids": sorted(self._allowed_semantic_tokens()),
            "blocked_token_ids": sorted(
                NEGATIVE_PREFIX_TOKEN_IDS
                if group is not None
                and group.context == "path_arc"
                and group.parameter_index in {0, 1}
                and not group.has_content
                else ()
            ),
            "reason": self.state.phase if group is None else group.context,
        }

    def __call__(
        self,
        prompt_token_ids: list[int],
        past_token_ids: list[int],
        logits: Any,
    ) -> Any:
        if not self._prompt_initialized:
            self.ingest(prompt_token_ids)
            self._prompt_initialized = True
        if len(past_token_ids) < self._past_length:
            # This should not occur for n=1 sampling, but fail open if an engine
            # rewinds or branches a sequence rather than risking all -inf logits.
            self._invalidate("nonmonotonic_past_token_stream")
        elif len(past_token_ids) > self._past_length:
            self.ingest(past_token_ids[self._past_length :])
            self._past_length = len(past_token_ids)

        constraint = self.constraint()
        if constraint["mode"] == "fallback":
            return logits
        self.state.masked_steps += 1
        vocab_size = int(logits.shape[-1])
        if constraint["mode"] == "allow_only":
            self.state.strict_flag_steps += 1
            allowed = [
                token_id
                for token_id in constraint["token_ids"]
                if 0 <= token_id < vocab_size
            ]
            masked = logits.new_full(logits.shape, float("-inf"))
            if allowed:
                masked[allowed] = logits[allowed]
            if (
                self.state.phase == "after_path"
                and END_SVG in allowed
                and self.terminal_logit_bias != 0.0
            ):
                masked[END_SVG] += float(self.terminal_logit_bias)
            return masked
        allowed_semantic = set(constraint["token_ids"])
        blocked = [
            token_id
            for token_id in SEMANTIC_TOKENS
            if token_id not in allowed_semantic and token_id < vocab_size
        ]
        blocked.extend(
            token_id
            for token_id in constraint.get("blocked_token_ids", [])
            if 0 <= token_id < vocab_size
        )
        if blocked:
            logits[blocked] = float("-inf")
        return logits

    def audit(self) -> dict[str, Any]:
        group = self.state.group
        return {
            "phase": self.state.phase,
            "invalid_reason": self.state.invalid_reason,
            "semantic_token_count": self.state.semantic_token_count,
            "masked_steps": self.state.masked_steps,
            "strict_flag_steps": self.state.strict_flag_steps,
            "number_group": (
                {
                    "context": group.context,
                    "expected": group.expected,
                    "parameter_index": group.parameter_index,
                    "has_content": group.has_content,
                    "flag_complete": group.flag_complete,
                }
                if group is not None
                else None
            ),
            "constraint": self.constraint(),
            "uses_sample_reference": False,
            "uses_quality_metric": False,
            "terminal_logit_bias": float(self.terminal_logit_bias),
        }


class VhectorSvgGrammarV1Adapter(AdapterLogitsProcessor):
    """V1 engine-level adapter enabling the same DFA per marked request.

    vLLM 0.10.2 rejects legacy per-request ``logits_processors`` in both V0
    and V1.  V1's supported engine-level adapter receives a fresh callable for
    every request whose immutable ``extra_args`` opts into this grammar.
    """

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: Any) -> Any | None:
        extra = params.extra_args or {}
        if extra.get("vhector_svg_grammar") is not True:
            return None
        return VhectorSvgGrammarLogitsProcessor(
            terminal_logit_bias=float(
                extra.get("vhector_svg_terminal_logit_bias", 0.0)
            )
        )
