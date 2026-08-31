from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from canvas.h1_runner import REWARD_RESPONSE_PREFIX, RewardClient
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

    def test_reward_request_hides_sample_identifiers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample-secret-id" / "candidate.svg"
            source.parent.mkdir()
            source.write_text("<svg></svg>", encoding="utf-8")

            client = RewardClient.__new__(RewardClient)
            client.worker_request_counter = 0
            client.worker_input_root = root / "worker-inputs"
            client.worker_input_root.mkdir()
            stdin = io.StringIO()
            client.process = SimpleNamespace(stdin=stdin)

            def read_response(prefix: str) -> dict:
                self.assertEqual(prefix, REWARD_RESPONSE_PREFIX)
                request = json.loads(stdin.getvalue().splitlines()[-1])
                serialized = json.dumps(request)
                self.assertNotIn("sample-secret-id", serialized)
                self.assertNotIn("reference_id", serialized)
                self.assertEqual(request["request_id"], "request-00000000")
                self.assertEqual(request["items"][0]["output_id"], "candidate-0")
                self.assertTrue(Path(request["items"][0]["svg_path"]).is_file())
                return {
                    "request_id": request["request_id"],
                    "items": [
                        {
                            "candidate_index": 0,
                            "render_ok": True,
                            "bounded_score": 0.5,
                        }
                    ],
                }

            client._read = read_response
            original_request_id = "sample-secret-id-stroke-0"
            response = client.score(
                original_request_id,
                "a red square",
                [
                    {
                        "candidate_index": 0,
                        "output_id": "local-output",
                        "svg_path": str(source),
                    }
                ],
            )
            self.assertEqual(response["request_id"], original_request_id)
            self.assertEqual(response["items"][0]["output_id"], "local-output")


if __name__ == "__main__":
    unittest.main()
