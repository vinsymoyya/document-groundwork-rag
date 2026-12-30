"""Recompute committed reports offline so CI catches stale metrics and provenance errors."""

import json
import unittest
from pathlib import Path

from benchmark import digest
from groundwork.assurance import score, summarize
from groundwork.grounding import RUBRIC, fit, metrics


def read(name):
    return json.loads(Path(name).read_text(encoding="utf8"))


class EvidenceTests(unittest.TestCase):
    def test_label_separation_and_holdout(self):
        report = read("results/grounding.json")
        self.assertEqual(report["config"]["rubric_sha256"], digest(RUBRIC.encode()))
        train = [r for r in report["rows"] if r["split"] == "train"]
        test = [r for r in report["rows"] if r["split"] == "test"]
        for group in (train, test):
            self.assertEqual(len(group), 20)
            self.assertEqual(sum(r["human"] for r in group), 10)
        self.assertEqual(len({r["source_id"] for r in train + test}), 40)
        self.assertEqual(fit(train), report["train_rates"])
        self.assertEqual(metrics(test, fit(train)), report["holdout"])

    def test_case_accounting_and_blinding(self):
        report = read("results/local/run.json")
        cases = {r["id"]: r for r in read("cases.json")}
        self.assertEqual(report["suite"], digest(Path("cases.json").read_text(encoding="utf8").encode()))
        rows = report["rows"]
        self.assertEqual(len(rows), 2 * len(cases))
        blind = read("results/local/blind.json")
        self.assertEqual({r["review_id"] for r in rows}, {r["review_id"] for r in blind})
        for r in blind:
            self.assertFalse({"judge", "outcome", "variant", "judge_reason"} & r.keys())
            self.assertIsNone(r["accept"])
        for r in rows:
            case = cases[r["id"]]
            self.assertEqual(case["question"], r["question"])
            self.assertEqual(r["outcome"], score(case, r["result"]) if r["result"] else "model_error")
        self.assertEqual(summarize(rows), read("results/local/summary.json"))
        trial = read("results/local/repair.json")
        self.assertEqual(trial["parent"], report["run_id"])
        self.assertTrue(trial["post_hoc"])
        self.assertEqual([r["id"] for r in trial["rows"]], list(cases))
        for row in trial["rows"]:
            if "result" in row:
                self.assertEqual(score(cases[row["id"]], row["result"]), row["C"])
