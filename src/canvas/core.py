#!/usr/bin/env python3
"""Auditable probability and parser core for strict online stroke-wise AAA.

This module deliberately has no model, renderer, metric, or ground-truth
imports.  It implements the equations in the supplied AAA method PDF:

* Appendix A parser first-hit stopped blocks;
* Eq. (7)/(C.1) telescoping incremental render potentials;
* Eq. (12)/(E.1) candidate importance factors;
* Eq. (14)/(D.1) finite-horizon likelihood-ratio contributions;
* Eq. (18)-(19)/(F.2)-(F.8) influence-and-cost-aware allocation;
* Appendix G observed leading ratio-bias correction; and
* Appendix H positive failure mass and ordered fallbacks.

All probability products are represented in log space.  Duplicate candidate
blocks remain distinct particles throughout.
"""

from __future__ import annotations

import json
import math
import os
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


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
WHITESPACE = frozenset({220})
PATH_COMMAND_ARITY = {
    BEGIN_PATH_M: 2,
    MOVE: 2,
    LINE: 2,
    CURVE: 6,
    ARC: 7,
}
SVG_CONTROL_TOKENS = frozenset(range(BEGIN_SVG, PAD + 1))
BOUNDARY_TOKENS = frozenset({END_PATH, END_SVG})


def logsumexp(values: Sequence[float]) -> float:
    """Stable log(sum(exp(values))) with explicit all-zero handling."""
    if not values:
        return float("-inf")
    peak = max(float(value) for value in values)
    if peak == float("-inf"):
        return peak
    if not math.isfinite(peak):
        raise ValueError("positive or NaN log weight")
    return peak + math.log(sum(math.exp(float(value) - peak) for value in values))


def logmeanexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty log sample")
    return logsumexp(values) - math.log(len(values))


def normalize_logweights(logweights: Sequence[float]) -> tuple[list[float], str | None]:
    """Normalize finite log weights; use Appendix-H uniform fallback if needed."""
    if not logweights:
        raise ValueError("cannot normalize zero particles")
    if any(math.isnan(float(value)) or float(value) == float("inf") for value in logweights):
        return [1.0 / len(logweights)] * len(logweights), "uniform_nonfinite_total_weight"
    normalizer = logsumexp([float(value) for value in logweights])
    if not math.isfinite(normalizer):
        return [1.0 / len(logweights)] * len(logweights), "uniform_zero_total_weight"
    probabilities = [math.exp(float(value) - normalizer) for value in logweights]
    total = sum(probabilities)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / len(logweights)] * len(logweights), "uniform_nonfinite_total_weight"
    return [value / total for value in probabilities], None


def categorical_draw(probabilities: Sequence[float], uniform_draw: float) -> int:
    """Sample a categorical using a separately recorded U[0,1) draw."""
    if not probabilities or not 0.0 <= float(uniform_draw) < 1.0:
        raise ValueError("invalid categorical input")
    total = sum(float(value) for value in probabilities)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("invalid categorical probabilities")
    threshold = float(uniform_draw) * total
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        if not math.isfinite(float(probability)) or float(probability) < 0.0:
            raise ValueError("invalid categorical coordinate")
        cumulative += float(probability)
        if threshold < cumulative:
            return index
    return len(probabilities) - 1


@dataclass(frozen=True)
class BlockValidity:
    valid: bool
    kind: str
    reason: str | None
    token_count: int
    first_hit_index: int | None
    first_hit_token: int | None
    parser_complete: bool
    padding_seen: bool
    subpath_audit: dict[str, Any] | None


def _nonwhitespace(tokens: Iterable[int]) -> list[int]:
    return [int(token) for token in tokens if int(token) not in WHITESPACE]


def subpath_parse_audit(tokens: Sequence[int]) -> dict[str, Any]:
    """Deterministically audit complete path commands and internal subpaths."""
    started = False
    subpaths_started = 0
    completed_before_current = 0
    expected = 0
    parameter_index = 0
    has_content = False
    invalid_reason: str | None = None
    ended = False

    def command_complete() -> bool:
        return expected > 0 and parameter_index == expected - 1 and has_content

    for raw_token in tokens:
        token = int(raw_token)
        if token in WHITESPACE:
            continue
        if not started:
            if token == BEGIN_PATH_M:
                started = True
                subpaths_started = 1
                expected = PATH_COMMAND_ARITY[token]
                parameter_index = 0
                has_content = False
            continue
        if token == SEP:
            if not has_content or parameter_index >= expected - 1:
                invalid_reason = "separator_at_impossible_parameter_position"
                break
            parameter_index += 1
            has_content = False
            continue
        if token in PATH_COMMAND_ARITY:
            if not command_complete():
                invalid_reason = "command_before_parameter_group_complete"
                break
            if token in {BEGIN_PATH_M, MOVE}:
                completed_before_current += 1
                subpaths_started += 1
            expected = PATH_COMMAND_ARITY[token]
            parameter_index = 0
            has_content = False
            continue
        if token == END_PATH:
            if not command_complete():
                invalid_reason = "end_path_before_parameter_group_complete"
            else:
                ended = True
            break
        if token in SVG_CONTROL_TOKENS:
            invalid_reason = "unexpected_svg_control_inside_path"
            break
        has_content = True

    current_complete = started and invalid_reason is None and command_complete()
    return {
        "path_started": started,
        "path_ended": ended,
        "subpaths_started": subpaths_started,
        "complete_subpaths": completed_before_current + int(current_complete),
        "current_command_complete": current_complete,
        "invalid_reason": invalid_reason,
    }


def first_hit_block(tokens: Sequence[int]) -> tuple[list[int], list[int], int | None]:
    """Return the unique prefix through the first structural boundary.

    The boundary token and every structural token before it belong to the
    stopped block.  The returned tail must be empty for a generation request
    that truly stopped on first hit.
    """
    materialized = [int(value) for value in tokens]
    for index, token in enumerate(materialized):
        if token in BOUNDARY_TOKENS:
            return materialized[: index + 1], materialized[index + 1 :], index
    return materialized, [], None


def validate_first_hit_block(
    tokens: Sequence[int], *, prefix_has_visible_block: bool
) -> BlockValidity:
    """Validate one parser-complete vHector drawing block or terminal block."""
    block, tail, hit = first_hit_block(tokens)
    padding_seen = PAD in block or PAD in tail
    base = {
        "token_count": len(block),
        "first_hit_index": hit,
        "first_hit_token": block[-1] if hit is not None else None,
        "padding_seen": padding_seen,
    }
    if padding_seen:
        return BlockValidity(False, "invalid", "padding_token_forbidden", parser_complete=False, subpath_audit=None, **base)
    if tail:
        return BlockValidity(False, "invalid", "tokens_after_first_hit_boundary", parser_complete=False, subpath_audit=None, **base)
    compact = _nonwhitespace(block)
    if not compact:
        return BlockValidity(False, "invalid", "empty_or_whitespace_block", parser_complete=False, subpath_audit=None, **base)
    if hit is None:
        return BlockValidity(False, "invalid", "no_first_hit_boundary", parser_complete=False, subpath_audit=None, **base)
    if compact[-1] == END_SVG:
        valid = prefix_has_visible_block and compact == [END_SVG]
        return BlockValidity(
            valid,
            "terminal" if valid else "invalid",
            None if valid else "illegal_terminal_block",
            parser_complete=valid,
            subpath_audit=None,
            **base,
        )
    if compact[-1] != END_PATH or END_SVG in compact:
        return BlockValidity(False, "invalid", "invalid_boundary_kind", parser_complete=False, subpath_audit=None, **base)
    if END_PATH in compact[:-1]:
        return BlockValidity(False, "invalid", "multiple_path_boundaries", parser_complete=False, subpath_audit=None, **base)
    if BEGIN_PATH_M not in compact:
        return BlockValidity(False, "invalid", "missing_begin_path", parser_complete=False, subpath_audit=None, **base)
    if prefix_has_visible_block and compact[0] != BEGIN_STYLE:
        return BlockValidity(False, "invalid", "missing_bound_style", parser_complete=False, subpath_audit=None, **base)
    if not prefix_has_visible_block and compact[0] == BEGIN_STYLE:
        return BlockValidity(False, "invalid", "duplicate_initial_begin_style", parser_complete=False, subpath_audit=None, **base)
    audit = subpath_parse_audit(compact[compact.index(BEGIN_PATH_M) :])
    valid = audit["invalid_reason"] is None and audit["path_ended"]
    return BlockValidity(
        valid,
        "path" if valid else "invalid",
        None if valid else str(audit["invalid_reason"] or "unclosed_path"),
        parser_complete=valid,
        subpath_audit=audit,
        **base,
    )


def incremental_log_potential(beta: float, score_before: float, score_after: float) -> float:
    """Eq. (7): log psi_k = beta * (s(H_k)-s(H_{k-1}))."""
    if beta < 0.0:
        raise ValueError("beta must be nonnegative")
    for score in (score_before, score_after):
        if not math.isfinite(float(score)) or not 0.0 <= float(score) <= 1.0:
            raise ValueError("render score must be bounded in [0,1]")
    return float(beta) * (float(score_after) - float(score_before))


def current_particle_log_factor(
    *,
    base_logp: float,
    proposal_logq: float,
    alpha: float,
    beta: float,
    score_before: float,
    score_after: float,
) -> float:
    """Eq. (12): log A_i = alpha log p(b)-log q(b)+log psi_k."""
    if alpha < 1.0 or not all(math.isfinite(value) for value in (base_logp, proposal_logq)):
        raise ValueError("invalid current particle likelihood")
    return (
        alpha * float(base_logp)
        - float(proposal_logq)
        + incremental_log_potential(beta, score_before, score_after)
    )


def rejection_conditioned_current_log_factor(
    *, base_logp: float, alpha: float, beta: float, score_before: float, score_after: float
) -> float:
    """Route-A factor after dropping the common log P(valid|h) constant.

    Valid candidate blocks are i.i.d. draws from q(b|h)=p(b|h)/P(V|h).
    The unknown conditioning normalizer is identical for all particles at this
    boundary and therefore cancels exactly in allocation probabilities and the
    final categorical distribution.  This function returns that common-factor-
    cancelled log A_i and must be disclosed as such in receipts.
    """
    return current_particle_log_factor(
        base_logp=base_logp,
        proposal_logq=base_logp,
        alpha=alpha,
        beta=beta,
        score_before=score_before,
        score_after=score_after,
    )


def future_log_contribution(
    *,
    base_logp: float,
    proposal_logq: float,
    alpha: float,
    beta: float,
    score_current: float,
    score_endpoint: float | None,
    failure_epsilon: float,
) -> float:
    """Eq. (14)/(H.5-H.6) future likelihood-ratio contribution in log space."""
    if (
        alpha < 1.0
        or beta < 0.0
        or not all(math.isfinite(value) for value in (base_logp, proposal_logq))
    ):
        raise ValueError("invalid future likelihood")
    if not math.isfinite(failure_epsilon) or not 0.0 < failure_epsilon < 1.0:
        raise ValueError("failure epsilon must be strictly between zero and one")
    if not math.isfinite(score_current) or not 0.0 <= float(score_current) <= 1.0:
        raise ValueError("current render score must be bounded in [0,1]")
    likelihood_ratio = alpha * float(base_logp) - float(proposal_logq)
    if score_endpoint is None:
        # Appendix H defines a failed complete render's reward itself as
        # epsilon, not as epsilon times the current prefix reward.  Dividing
        # by r_beta(hb)=exp(beta*s_current) makes the current-stroke potential
        # and this future factor telescope to that fixed complete reward.
        return (
            likelihood_ratio
            + math.log(failure_epsilon)
            - float(beta) * float(score_current)
        )
    return likelihood_ratio + incremental_log_potential(
        beta, score_current, score_endpoint
    )


def _scaled_row_moments(
    log_rows: Sequence[Sequence[float]],
) -> tuple[float, list[float], list[float], list[float], list[float]]:
    if not log_rows or any(len(row) < 2 for row in log_rows):
        raise ValueError("pilot rows require equal m0 >= 2")
    if len({len(row) for row in log_rows}) != 1:
        raise ValueError("pilot rows must have equal length")
    flattened = [float(value) for row in log_rows for value in row]
    if any(not math.isfinite(value) for value in flattened):
        raise ValueError("pilot contribution must be finite")
    shift = max(flattened)
    means: list[float] = []
    variances: list[float] = []
    log_means: list[float] = []
    log_variances: list[float] = []
    for row in log_rows:
        # A separate exact local shift prevents a low-mass candidate row from
        # underflowing merely because another candidate has much larger logs.
        row_shift = max(map(float, row))
        local = [math.exp(float(value) - row_shift) for value in row]
        local_mean = sum(local) / len(local)
        local_variance = sum(
            (value - local_mean) ** 2 for value in local
        ) / (len(local) - 1)
        log_mean = row_shift + math.log(local_mean)
        log_variance = (
            2.0 * row_shift + math.log(local_variance)
            if local_variance > 0.0
            else float("-inf")
        )
        log_means.append(log_mean)
        log_variances.append(log_variance)
        mean_offset = log_mean - shift
        variance_offset = log_variance - 2.0 * shift
        means.append(math.exp(mean_offset) if mean_offset > -745.0 else 0.0)
        variances.append(
            math.exp(variance_offset)
            if math.isfinite(variance_offset) and variance_offset > -745.0
            else 0.0
        )
    return shift, means, variances, log_means, log_variances


@dataclass(frozen=True)
class AllocationPlan:
    fresh_counts: tuple[int, ...]
    pilot_count: int
    pilot_log_shift: float
    pilot_log_means: tuple[float, ...]
    pilot_means_scaled: tuple[float, ...]
    pilot_variances_scaled: tuple[float, ...]
    pilot_costs: tuple[float, ...]
    pilot_probabilities: tuple[float, ...]
    influence_terms_scaled: tuple[float, ...]
    continuous_counts: tuple[float, ...]
    expected_cost: float
    budget: float
    minimum_fresh: int
    maximum_fresh: int
    fallback_reason: str | None


def allocate_fresh_rollouts(
    current_log_factors: Sequence[float],
    pilot_log_contributions: Sequence[Sequence[float]],
    pilot_cost_observations: Sequence[Sequence[float]],
    *,
    budget: float,
    minimum_fresh: int,
    maximum_fresh: int,
    tie_break_order: Sequence[int],
) -> AllocationPlan:
    """Pilot diagnosis and Appendix-F influence/cost integer allocation."""
    count = len(current_log_factors)
    if (
        count == 0
        or len(pilot_log_contributions) != count
        or len(pilot_cost_observations) != count
        or len(tie_break_order) != count
    ):
        raise ValueError("allocation arrays disagree")
    if not 1 <= minimum_fresh <= maximum_fresh or not math.isfinite(budget) or budget <= 0.0:
        raise ValueError("invalid allocation constraints")
    if any(not math.isfinite(float(value)) for value in current_log_factors):
        raise ValueError("nonfinite current factor")
    pilot_count = len(pilot_log_contributions[0])
    if pilot_count < 2 or any(len(row) != pilot_count for row in pilot_log_contributions):
        raise ValueError("pilot diagnosis requires equal m0 >= 2")
    if any(len(row) != pilot_count for row in pilot_cost_observations):
        raise ValueError("pilot cost rows disagree")
    if any(
        not math.isfinite(float(value)) or float(value) <= 0.0
        for row in pilot_cost_observations
        for value in row
    ):
        raise ValueError("pilot costs must be finite and positive")

    shift, means, variances, log_means, log_variances = _scaled_row_moments(
        pilot_log_contributions
    )
    costs = [sum(map(float, row)) / pilot_count for row in pilot_cost_observations]
    pilot_logweights = [float(a) + float(v) for a, v in zip(current_log_factors, log_means)]
    rho, weight_fallback = normalize_logweights(pilot_logweights)
    squared_norm = sum(value * value for value in rho)

    # Evaluate log d_i = 2 log A_i + log sigma_i^2 - 2 log D
    # + log ||e_i-rho||^2.  A common shift of all d_i cancels from both the
    # continuous allocation and discrete marginal-gain ordering.
    log_denominator = logsumexp(pilot_logweights)
    influence_logs: list[float] = []
    for a, log_variance, probability in zip(
        current_log_factors, log_variances, rho
    ):
        sensitivity = max(0.0, 1.0 - 2.0 * probability + squared_norm)
        if sensitivity <= 0.0 or not math.isfinite(log_variance):
            influence_logs.append(float("-inf"))
        else:
            influence_logs.append(
                2.0 * float(a)
                + log_variance
                - 2.0 * log_denominator
                + math.log(sensitivity)
            )
    finite_influences = [value for value in influence_logs if math.isfinite(value)]
    if finite_influences:
        influence_shift = max(finite_influences)
        influences = [
            math.exp(value - influence_shift) if math.isfinite(value) else 0.0
            for value in influence_logs
        ]
        fallback_reason = weight_fallback
    else:
        influences = [0.0] * count
        fallback_reason = weight_fallback or "all_influence_terms_zero"

    denominator = sum(
        math.sqrt(max(0.0, d) * c) for d, c in zip(influences, costs)
    )
    if denominator > 0.0 and math.isfinite(denominator):
        continuous = [
            min(
                float(maximum_fresh),
                max(
                    float(minimum_fresh),
                    budget * math.sqrt(max(0.0, d) / c) / denominator,
                ),
            )
            for d, c in zip(influences, costs)
        ]
    else:
        continuous = [float(minimum_fresh)] * count
        fallback_reason = fallback_reason or "all_influence_terms_zero"

    counts = [minimum_fresh] * count
    used = sum(c * minimum_fresh for c in costs)
    if used > budget + 1e-12:
        raise ValueError("minimum fresh allocation exceeds budget")
    # Exact discrete marginal surrogate reduction from Eq. (F.8).
    while True:
        eligible = [
            index
            for index in range(count)
            if counts[index] < maximum_fresh and used + costs[index] <= budget + 1e-12
        ]
        if not eligible:
            break
        best = max(
            eligible,
            key=lambda index: (
                (influences[index] / costs[index])
                * (1.0 / counts[index] - 1.0 / (counts[index] + 1.0)),
                -int(tie_break_order[index]),
            ),
        )
        gain = (influences[best] / costs[best]) * (
            1.0 / counts[best] - 1.0 / (counts[best] + 1.0)
        )
        if gain <= 0.0:
            break
        counts[best] += 1
        used += costs[best]

    return AllocationPlan(
        fresh_counts=tuple(counts),
        pilot_count=pilot_count,
        pilot_log_shift=shift,
        pilot_log_means=tuple(log_means),
        pilot_means_scaled=tuple(means),
        pilot_variances_scaled=tuple(variances),
        pilot_costs=tuple(costs),
        pilot_probabilities=tuple(rho),
        influence_terms_scaled=tuple(influences),
        continuous_counts=tuple(continuous),
        expected_cost=sum(c * m for c, m in zip(costs, counts)),
        budget=float(budget),
        minimum_fresh=int(minimum_fresh),
        maximum_fresh=int(maximum_fresh),
        fallback_reason=fallback_reason,
    )


@dataclass(frozen=True)
class ParticleDistribution:
    probabilities: tuple[float, ...]
    uncorrected_probabilities: tuple[float, ...]
    signed_corrected_coordinates: tuple[float, ...]
    log_future_means: tuple[float, ...]
    scaled_particle_weights: tuple[float, ...]
    observed_bias_terms: tuple[float, ...]
    used_ratio_bias_correction: bool
    fallback_reason: str | None


def corrected_particle_distribution(
    current_log_factors: Sequence[float],
    fresh_log_contributions: Sequence[Sequence[float]],
) -> ParticleDistribution:
    """Fresh-only self-normalization plus Appendix-G leading bias correction."""
    count = len(current_log_factors)
    if count == 0 or len(fresh_log_contributions) != count:
        raise ValueError("particle arrays disagree")
    if any(len(row) < 1 for row in fresh_log_contributions):
        raise ValueError("every candidate needs at least one fresh rollout")
    if any(
        not math.isfinite(float(value))
        for value in current_log_factors
        for _ in (0,)
    ) or any(
        not math.isfinite(float(value))
        for row in fresh_log_contributions
        for value in row
    ):
        uniform = tuple(1.0 / count for _ in range(count))
        return ParticleDistribution(
            uniform,
            uniform,
            uniform,
            tuple(0.0 for _ in range(count)),
            tuple(0.0 for _ in range(count)),
            tuple(0.0 for _ in range(count)),
            False,
            "uniform_nonfinite_total_weight",
        )
    log_means = [logmeanexp(row) for row in fresh_log_contributions]
    logweights = [float(a) + mean for a, mean in zip(current_log_factors, log_means)]
    uncorrected, total_fallback = normalize_logweights(logweights)
    if total_fallback is not None:
        return ParticleDistribution(
            tuple(uncorrected),
            tuple(uncorrected),
            tuple(uncorrected),
            tuple(log_means),
            tuple(0.0 for _ in range(count)),
            tuple(0.0 for _ in range(count)),
            False,
            total_fallback,
        )

    shift = max(logweights)
    weights = [math.exp(value - shift) for value in logweights]
    if count == 1:
        corrected = [1.0]
        bias_terms = [0.0]
    else:
        y_bar = sum(weights) / count
        variance_y = sum((value - y_bar) ** 2 for value in weights) / (count - 1)
        corrected = []
        bias_terms = []
        for coordinate in range(count):
            x_values = [
                value if index == coordinate else 0.0
                for index, value in enumerate(weights)
            ]
            x_bar = sum(x_values) / count
            covariance = sum(
                (x - x_bar) * (y - y_bar) for x, y in zip(x_values, weights)
            ) / (count - 1)
            bias = (1.0 / count) * (
                x_bar * variance_y / (y_bar**3) - covariance / (y_bar**2)
            )
            bias_terms.append(bias)
            corrected.append(x_bar / y_bar - bias)

    corrected_total = sum(corrected)
    correction_valid = (
        all(math.isfinite(value) and value >= 0.0 for value in corrected)
        and math.isfinite(corrected_total)
        and corrected_total > 0.0
    )
    if correction_valid:
        selected = [value / corrected_total for value in corrected]
        fallback_reason = None
    else:
        selected = list(uncorrected)
        fallback_reason = "uncorrected_negative_or_nonfinite_correction"
    return ParticleDistribution(
        tuple(selected),
        tuple(uncorrected),
        tuple(corrected),
        tuple(log_means),
        tuple(weights),
        tuple(bias_terms),
        correction_valid,
        fallback_reason,
    )


def duplicate_multiplicity(token_sequences: Sequence[Sequence[int]]) -> list[int]:
    keys = [tuple(map(int, sequence)) for sequence in token_sequences]
    counts: dict[tuple[int, ...], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return [counts[key] for key in keys]


class IndependentSeedLedger:
    """Append-only replayable RNG ledger with independent OS-entropy seeds.

    No event seed is derived from another seed.  On resume an existing event
    key reuses its recorded seed/draw; a new key obtains fresh OS entropy.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}
        self._used_seeds: set[int] = set()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    key = str(record["event_key"])
                    if key in self._records and self._records[key] != record:
                        raise RuntimeError(f"conflicting RNG event at line {line_number}")
                    self._records[key] = record
                    self._used_seeds.add(int(record["seed"]))

    def event(self, event_key: str, **metadata: Any) -> dict[str, Any]:
        key = str(event_key)
        prior = self._records.get(key)
        if prior is not None:
            return dict(prior)
        seed = secrets.randbits(63)
        while seed in self._used_seeds:
            seed = secrets.randbits(63)
        # The categorical draw is independently sampled rather than obtained
        # by running a PRNG seeded with the generation seed.
        draw_u64 = secrets.randbits(64)
        record = {
            "event_key": key,
            "seed": seed,
            "uniform_draw_u64": draw_u64,
            "uniform_draw": draw_u64 / float(2**64),
            **metadata,
        }
        encoded = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(descriptor, encoded.encode("utf-8"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self._records[key] = record
        self._used_seeds.add(seed)
        return dict(record)

    def audit(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "events": len(self._records),
            "unique_seeds": len(self._used_seeds),
            "all_seeds_unique": len(self._records) == len(self._used_seeds),
            "seed_derivation": "independent secrets.randbits(63) per event",
            "draw_derivation": "independent secrets.randbits(64) per event",
        }


def dataclass_json(value: Any) -> dict[str, Any]:
    return asdict(value)
