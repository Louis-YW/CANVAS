#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from canvas.core import (
    BEGIN_PATH_M,
    BEGIN_STYLE,
    END_PATH,
    END_SVG,
    LINE,
    MOVE,
    PAD,
    SEP,
    IndependentSeedLedger,
    allocate_fresh_rollouts,
    categorical_draw,
    corrected_particle_distribution,
    current_particle_log_factor,
    duplicate_multiplicity,
    first_hit_block,
    future_log_contribution,
    incremental_log_potential,
    logmeanexp,
    normalize_logweights,
    rejection_conditioned_current_log_factor,
    validate_first_hit_block,
)


def initial_path(*, repeats: int = 1) -> list[int]:
    tokens = [10, SEP, 11, BEGIN_PATH_M, 12, SEP, 13]
    for offset in range(repeats):
        tokens += [LINE, 1000 + 2 * offset, SEP, 1001 + 2 * offset]
    return [*tokens, END_PATH]


def subsequent_path(*, repeats: int = 1) -> list[int]:
    return [BEGIN_STYLE, 22, *initial_path(repeats=repeats)]


class ParserTests(unittest.TestCase):
    def test_first_hit_boundary_includes_boundary_and_rejects_tail(self) -> None:
        tokens = [*initial_path(), END_SVG, 999]
        block, tail, index = first_hit_block(tokens)
        self.assertEqual(block[-1], END_PATH)
        self.assertEqual(tail, [END_SVG, 999])
        self.assertEqual(index, len(initial_path()) - 1)
        validity = validate_first_hit_block(tokens, prefix_has_visible_block=False)
        self.assertFalse(validity.valid)
        self.assertEqual(validity.reason, "tokens_after_first_hit_boundary")

    def test_variable_length_complete_stroke(self) -> None:
        short = validate_first_hit_block(initial_path(), prefix_has_visible_block=False)
        long = validate_first_hit_block(initial_path(repeats=800), prefix_has_visible_block=False)
        self.assertTrue(short.valid)
        self.assertTrue(long.valid)
        self.assertGreater(long.token_count, 512)

    def test_terminal_requires_prior_visible_block(self) -> None:
        self.assertFalse(
            validate_first_hit_block([END_SVG], prefix_has_visible_block=False).valid
        )
        terminal = validate_first_hit_block([END_SVG], prefix_has_visible_block=True)
        self.assertTrue(terminal.valid)
        self.assertEqual(terminal.kind, "terminal")

    def test_subsequent_path_owns_structural_style_tokens(self) -> None:
        validity = validate_first_hit_block(
            subsequent_path(), prefix_has_visible_block=True
        )
        self.assertTrue(validity.valid)
        self.assertEqual(validity.kind, "path")

    def test_padding_never_enters_block(self) -> None:
        validity = validate_first_hit_block(
            [*initial_path()[:-1], PAD, END_PATH], prefix_has_visible_block=False
        )
        self.assertFalse(validity.valid)
        self.assertEqual(validity.reason, "padding_token_forbidden")

    def test_duplicate_particles_are_not_deduplicated(self) -> None:
        a = initial_path()
        b = subsequent_path()
        multiplicity = duplicate_multiplicity([a, a, b, a])
        self.assertEqual(multiplicity, [3, 3, 1, 3])
        self.assertEqual(len(multiplicity), 4)


class ProbabilityTests(unittest.TestCase):
    def test_candidate_true_q_correction(self) -> None:
        value = current_particle_log_factor(
            base_logp=math.log(0.2),
            proposal_logq=math.log(0.5),
            alpha=2.0,
            beta=3.0,
            score_before=0.4,
            score_after=0.6,
        )
        expected = 2.0 * math.log(0.2) - math.log(0.5) + 3.0 * 0.2
        self.assertAlmostEqual(value, expected)

    def test_rejection_conditioning_common_normalizer_cancels(self) -> None:
        a = rejection_conditioned_current_log_factor(
            base_logp=math.log(0.2),
            alpha=2.0,
            beta=0.0,
            score_before=0.0,
            score_after=0.0,
        )
        b = rejection_conditioned_current_log_factor(
            base_logp=math.log(0.1),
            alpha=2.0,
            beta=0.0,
            score_before=0.0,
            score_after=0.0,
        )
        self.assertAlmostEqual(a - b, math.log(2.0))

    def test_future_base_proposal_alpha_minus_one(self) -> None:
        logp = math.log(0.03)
        value = future_log_contribution(
            base_logp=logp,
            proposal_logq=logp,
            alpha=3.0,
            beta=2.0,
            score_current=0.3,
            score_endpoint=0.5,
            failure_epsilon=1e-6,
        )
        self.assertAlmostEqual(value, 2.0 * logp + 0.4)

    def test_future_general_q_uses_full_ratio(self) -> None:
        value = future_log_contribution(
            base_logp=math.log(0.2),
            proposal_logq=math.log(0.7),
            alpha=1.5,
            beta=0.0,
            score_current=0.2,
            score_endpoint=0.2,
            failure_epsilon=1e-4,
        )
        self.assertAlmostEqual(value, 1.5 * math.log(0.2) - math.log(0.7))

    def test_telescoping_incremental_potential(self) -> None:
        scores = [0.12, 0.31, 0.29, 0.77]
        total = sum(
            incremental_log_potential(4.0, left, right)
            for left, right in zip(scores, scores[1:])
        )
        self.assertAlmostEqual(total, 4.0 * (scores[-1] - scores[0]))

    def test_positive_epsilon_failure_is_retained(self) -> None:
        value = future_log_contribution(
            base_logp=math.log(0.2),
            proposal_logq=math.log(0.2),
            alpha=1.0,
            beta=8.0,
            score_current=0.9,
            score_endpoint=None,
            failure_epsilon=1e-6,
        )
        self.assertAlmostEqual(value, math.log(1e-6) - 8.0 * 0.9)
        self.assertTrue(math.isfinite(value))

        current = incremental_log_potential(8.0, 0.2, 0.9)
        self.assertAlmostEqual(current + value, math.log(1e-6) - 8.0 * 0.2)

    def test_log_space_survives_extreme_values(self) -> None:
        self.assertAlmostEqual(logmeanexp([-10000.0, -10001.0]), -10000.379885493, places=6)
        probabilities, fallback = normalize_logweights([-10000.0, -10001.0])
        self.assertIsNone(fallback)
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_zero_total_weight_uniform_fallback(self) -> None:
        probabilities, reason = normalize_logweights(
            [float("-inf"), float("-inf")]
        )
        self.assertEqual(probabilities, [0.5, 0.5])
        self.assertEqual(reason, "uniform_zero_total_weight")

    def test_categorical_commit_is_not_argmax(self) -> None:
        self.assertEqual(categorical_draw([0.9, 0.1], 0.95), 1)


class AllocationAndCorrectionTests(unittest.TestCase):
    def test_influence_cost_integer_allocation(self) -> None:
        plan = allocate_fresh_rollouts(
            [0.0, 0.0, 0.0],
            [
                [math.log(0.1), math.log(2.0)],
                [math.log(1.0), math.log(1.0)],
                [math.log(0.8), math.log(0.8)],
            ],
            [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            budget=8.0,
            minimum_fresh=1,
            maximum_fresh=6,
            tie_break_order=[0, 1, 2],
        )
        self.assertEqual(plan.pilot_count, 2)
        self.assertGreater(plan.fresh_counts[0], plan.fresh_counts[1])
        self.assertGreater(plan.fresh_counts[0], plan.fresh_counts[2])
        self.assertLessEqual(plan.expected_cost, 8.0)
        self.assertTrue(all(1 <= value <= 6 for value in plan.fresh_counts))

    def test_allocation_survives_cross_candidate_exponential_underflow(self) -> None:
        # Candidate 1's future logs are 2000 lower, while its current A factor
        # is 2000 higher.  Their actual A*V scales and variances are therefore
        # comparable; a common linear pilot shift must not erase row 1.
        plan = allocate_fresh_rollouts(
            [0.0, 2000.0],
            [
                [math.log(0.5), math.log(1.5)],
                [-2000.0 + math.log(0.5), -2000.0 + math.log(1.5)],
            ],
            [[1.0, 1.0], [1.0, 1.0]],
            budget=8.0,
            minimum_fresh=1,
            maximum_fresh=6,
            tie_break_order=[0, 1],
        )
        self.assertEqual(plan.fresh_counts, (4, 4))
        self.assertIsNone(plan.fallback_reason)

    def test_pilots_do_not_enter_final_mean(self) -> None:
        # A huge pilot is deliberately omitted; only the two explicit fresh
        # rows below enter the final distribution API.
        result = corrected_particle_distribution(
            [0.0, 0.0], [[math.log(1.0)], [math.log(3.0)]]
        )
        self.assertAlmostEqual(result.uncorrected_probabilities[0], 0.25)
        self.assertAlmostEqual(result.uncorrected_probabilities[1], 0.75)

    def test_ratio_bias_matches_observed_formula(self) -> None:
        result = corrected_particle_distribution(
            [math.log(1.0), math.log(2.0), math.log(4.0)],
            [[0.0], [0.0], [0.0]],
        )
        weights = [1.0, 2.0, 4.0]
        count = len(weights)
        y_bar = sum(weights) / count
        variance = sum((value - y_bar) ** 2 for value in weights) / (count - 1)
        expected = []
        for coordinate in range(count):
            xs = [value if index == coordinate else 0.0 for index, value in enumerate(weights)]
            x_bar = sum(xs) / count
            covariance = sum(
                (x - x_bar) * (y - y_bar) for x, y in zip(xs, weights)
            ) / (count - 1)
            expected.append(
                (1.0 / count)
                * (x_bar * variance / y_bar**3 - covariance / y_bar**2)
            )
        for actual, reference in zip(result.observed_bias_terms, expected):
            self.assertAlmostEqual(actual, reference)

    def test_negative_correction_uses_uncorrected_fallback(self) -> None:
        # Search a deterministic small space for an observed correction with a
        # negative coordinate, then verify Appendix-H fallback exactly.
        found = None
        for exponent in range(2, 20):
            candidate = corrected_particle_distribution(
                [0.0, 0.0, float(exponent)], [[0.0], [0.0], [0.0]]
            )
            if not candidate.used_ratio_bias_correction:
                found = candidate
                break
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.probabilities, found.uncorrected_probabilities)
        self.assertEqual(
            found.fallback_reason,
            "uncorrected_negative_or_nonfinite_correction",
        )

    def test_nonfinite_total_weight_uses_uniform_valid_particles(self) -> None:
        result = corrected_particle_distribution(
            [0.0, float("nan")], [[0.0], [0.0]]
        )
        self.assertEqual(result.probabilities, (0.5, 0.5))
        self.assertEqual(result.uncorrected_probabilities, (0.5, 0.5))
        self.assertEqual(result.fallback_reason, "uniform_nonfinite_total_weight")


class RandomizationTests(unittest.TestCase):
    def test_independent_seed_streams_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rng.jsonl"
            ledger = IndependentSeedLedger(path)
            keys = [
                "id0/stroke0/candidate0",
                "id0/stroke0/candidate1",
                "id0/stroke0/candidate0/pilot0",
                "id0/stroke0/candidate0/fresh0",
                "id0/stroke0/commit",
                "id0/retry0",
            ]
            records = [ledger.event(key, role=key.split("/")[-1]) for key in keys]
            self.assertEqual(len({row["seed"] for row in records}), len(records))
            self.assertTrue(ledger.audit()["all_seeds_unique"])
            replay = IndependentSeedLedger(path)
            self.assertEqual(replay.event(keys[2]), records[2])
            persisted = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(persisted), len(keys))


if __name__ == "__main__":
    unittest.main()
