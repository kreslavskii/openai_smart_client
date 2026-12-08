"""Regression for SDK Python field aliases leaking into subsequent API input."""

import sys
import unittest
from pathlib import Path

from openai.types.responses import ResponseFunctionToolCall

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ablation_eval import to_wire


class EvaluationTransportTests(unittest.TestCase):
    def test_function_call_uses_wire_names_and_omits_null_metadata(self):
        item = ResponseFunctionToolCall(arguments="{}", call_id="call_test", name="list_files",
                                        type="function_call", **{"async": True})
        payload = to_wire(item)
        self.assertNotIn("async_", payload)
        self.assertIs(payload["async"], True)
        self.assertNotIn("namespace", payload)
        self.assertEqual(payload["arguments"], "{}")


if __name__ == "__main__":
    unittest.main()
