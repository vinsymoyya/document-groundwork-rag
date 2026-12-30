"""Scripted providers test orchestration and audit contracts, never accuracy."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmark import run
from groundwork.assurance import summarize


class BenchmarkTests(unittest.TestCase):
    def test_restart_skips_completed_calls_and_refuses_drift(self):
        def provider(output):
            return Mock(model="script", protocol="test", return_value=output)

        answer = provider({"answer": "", "evidence": []})
        vision = provider({"observation": "Some shapes"})
        judge = provider({"accept": "true", "reason": "wrong type"})
        providers = {"answer": answer, "vision": vision, "judge": judge}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("benchmark.configured", providers.get),
            patch("builtins.print"),
        ):
            folder = Path(tmp) / "audit"
            result = run(folder)
            self.assertEqual(len(result["rows"]), 28)
            self.assertTrue(all(r["judge"] is None for r in result["rows"]))
            self.assertEqual(summarize(result["rows"])["decision"], "hold")
            blind = json.loads((folder / "blind.json").read_text())
            for row in blind:
                self.assertFalse({"variant", "judge", "outcome"} & row.keys())
                self.assertIsNone(row["accept"])
            for model in providers.values():
                model.reset_mock()
            run(folder, resume=True)
            for model in providers.values():
                model.assert_not_called()
            answer.model = "changed"
            with self.assertRaises(ValueError):
                run(folder, resume=True)
