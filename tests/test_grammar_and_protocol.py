from __future__ import annotations

import json
import unittest

from canvas.rewards.protocol import (
    READY_PREFIX,
    RESPONSE_PREFIX,
    bounded_score,
    ready_message,
    response_message,
)
from canvas.vhector_grammar import (
    BEGIN_STYLE,
    BEGIN_SVG,
    COLOR,
    END_STYLE,
    VhectorSvgGrammarLogitsProcessor,
)


class GrammarTests(unittest.TestCase):
    def test_style_order_is_explicit(self) -> None:
        processor = VhectorSvgGrammarLogitsProcessor()
        processor.ingest([BEGIN_SVG, BEGIN_STYLE])
        constraint = processor.constraint()
        self.assertEqual(constraint["mode"], "allow_only")
        self.assertEqual(constraint["token_ids"], [220, COLOR])

    def test_no_vllm_import_is_needed_for_state_machine(self) -> None:
        processor = VhectorSvgGrammarLogitsProcessor()
        processor.ingest([BEGIN_SVG, BEGIN_STYLE, COLOR])
        self.assertEqual(processor.state.phase, "style_color_value")
        self.assertIsNone(processor.state.invalid_reason)

    def test_invalid_boundary_fails_open(self) -> None:
        processor = VhectorSvgGrammarLogitsProcessor()
        processor.ingest([BEGIN_SVG, BEGIN_STYLE, END_STYLE])
        self.assertIsNotNone(processor.state.invalid_reason)
        self.assertEqual(processor.constraint()["mode"], "fallback")


class ProtocolTests(unittest.TestCase):
    def test_score_validation(self) -> None:
        self.assertEqual(bounded_score(0), 0.0)
        self.assertEqual(bounded_score(1), 1.0)
        with self.assertRaises(ValueError):
            bounded_score(1.01)

    def test_wire_messages_have_expected_prefixes(self) -> None:
        ready = ready_message(worker="test", scorer_id="unit")
        self.assertTrue(ready.startswith(READY_PREFIX))
        self.assertTrue(json.loads(ready[len(READY_PREFIX) :])["ready"])
        response = response_message(
            "r1",
            [{"candidate_index": 0, "render_ok": True, "bounded_score": 0.5}],
        )
        self.assertTrue(response.startswith(RESPONSE_PREFIX))
        self.assertEqual(json.loads(response[len(RESPONSE_PREFIX) :])["request_id"], "r1")


if __name__ == "__main__":
    unittest.main()
