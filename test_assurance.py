import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from groundwork import Chunk, Provider, ProviderError, RagSession
from groundwork.assurance import calibration, paired, score, summarize
from groundwork.monitor import assign


class AssuranceTests(unittest.TestCase):
    def test_suite_contract(self):
        cases = json.loads(Path("cases.json").read_text())
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertEqual({case["slice"] for case in cases}, {"unknown", "pdf", "image", "video"})
        self.assertGreaterEqual(len(cases), 14)

    def test_harmful_numeric_change_rejected(self):
        def model(messages):
            return {"answer": "The limit is 2400 [S1].", "evidence": [{"id": "S1", "quote": "240 requests"}]}

        chunks = [Chunk("guide.pdf", 1, "Limit is 240 requests")]
        self.assertFalse(RagSession(chunks, "A").ask("limit", model)["abstained"])
        self.assertEqual(RagSession(chunks, "B").ask("limit", model)["reason"], "unsupported_claim")

    def test_strict_citation_and_invalid_types(self):
        for key, reason in [([], "unknown_source"), ("S1", "citation_mismatch")]:
            model = Mock(return_value={"answer": "limit", "evidence": [{"id": key, "quote": "limit"}]})
            result = RagSession([Chunk("a", 1, "limit")], "B").ask("limit", model)
            self.assertEqual(result["reason"], reason)

    def test_exact_paired_and_mismatch(self):
        rows = [
            {"id": i, "variant": a, "outcome": "pass" if a == "B" else "missing"}
            for a in "AB"
            for i in range(6)
        ]
        self.assertEqual(paired(rows)["exact_mcnemar_p"], 0.03125)
        self.assertEqual(paired(rows)["paired_bootstrap_95"], [1, 1])
        for bad in [[], rows[:-1], rows + rows]:
            with self.assertRaises(ValueError):
                paired(bad)

    def test_agreement_and_missing_judge(self):
        rows = [{"review_id": i, "judge": j} for i, j in enumerate([True, False, True, False, None])]
        labels = [{"review_id": i, "reviewer": "test", "origin": "human", "accept": i < 2} for i in range(5)]
        audit = calibration(rows, labels)
        self.assertEqual(audit["kappa"], 0)
        self.assertEqual(audit["compared"], 4)
        self.assertEqual(audit["disagreements"], [1, 2])
        self.assertIsNone(calibration(rows, labels[:1])["kappa"])
        for bad in [
            labels + labels,
            [dict(labels[0], origin="model")],
            [dict(labels[0], accept="false")],
            [dict(labels[0], review_id=42)],
        ]:
            with self.assertRaises(ValueError):
                calibration(rows, bad)

    def test_hold_when_no_review(self):
        rows = [
            {
                "variant": a,
                "id": "q",
                "slice": "pdf",
                "review_id": a,
                "judge": True,
                "outcome": "pass",
                "ms": 1,
            }
            for a in "AB"
        ]
        stats = summarize(rows)
        self.assertIn("judge_uncalibrated", stats["hold_reasons"])
        self.assertEqual(stats["decision"], "hold")
        self.assertEqual(stats["comparison"]["verdict"], "inconclusive")

    def test_false_refusal_and_location(self):
        self.assertEqual(
            score({"term": None}, {"abstained": True, "reason": "invalid_quote"}), "invalid_quote"
        )
        source = {"document": "clip.mp4", "kind": "video", "timestamp_ms": 0, "quote": "240"}
        result = {"abstained": False, "answer": "2400", "sources": [source]}
        case = {"source": "clip.mp4", "location": 500, "term": "240"}
        self.assertEqual(score(case, result), "wrong_location")
        self.assertEqual(score(dict(case, location=0), result), "wrong_answer")

    def test_sticky_assignment(self):
        self.assertEqual(assign("s", "e", 0), "A")
        self.assertEqual(assign("s", "e", 100), "B")
        self.assertEqual(assign("s", "e", 40), assign("s", "e", 40))
        with self.assertRaises(ValueError):
            assign("s", "e", -1)

    @patch("groundwork.providers.time.sleep")
    @patch("groundwork.providers.requests.post")
    def test_compatible_vision_retry(self, post, sleep):
        success = Mock(status_code=200)
        success.json.return_value = {"choices": [{"message": {"content": '{"observation":"okay"}'}}]}
        post.side_effect = [Mock(status_code=429), Mock(status_code=503), success]
        provider = Provider("v", "https://example.invalid/v1", "compatible", "test-secret")
        self.assertNotIn("test-secret", repr(provider))
        self.assertEqual(
            provider([{"role": "user", "content": "Describe"}], image=b"image")["observation"], "okay"
        )
        self.assertEqual(sleep.call_count, 2)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        last = post.call_args.kwargs["json"]["messages"][-1]
        self.assertEqual(last["content"][1]["type"], "image_url")

    @patch("groundwork.providers.requests.post")
    def test_permanent_error_not_retried(self, post):
        post.return_value.status_code = 401
        with self.assertRaises(ProviderError):
            Provider("model")([])
        self.assertEqual(post.call_count, 1)
        with self.assertRaises(ValueError):
            Provider("model", "http://external.invalid")


class RepairTests(unittest.TestCase):
    def test_recover_single_exact_quote_only(self):
        from groundwork.core import validate

        sources = {"S1": Chunk("guide", 1, "240 requests per minute"), "S2": Chunk("policy", 2, "14 days")}
        evidence = [{"id": "S1", "quote": "240 requests per minute"}]

        def repair(answer, items=evidence):
            return validate({"answer": answer, "evidence": items}, sources, "C")

        self.assertEqual(repair("240 requests")["answer"], "240 requests [S1]")
        for bad in ["24000 requests", "Requests are unlimited", "240 requests [S9]", "240 [wrong]"]:
            self.assertTrue(repair(bad)["abstained"])
        self.assertTrue(repair("240", [*evidence, {"id": "S2", "quote": "14 days"}])["abstained"])

    def test_llm_cannot_overrule_evidence_check(self):
        rows = [
            {
                "id": "q",
                "slice": "image",
                "review_id": arm,
                "variant": arm,
                "ms": 2,
                "outcome": "invalid_quote",
                "judge": True,
            }
            for arm in "AB"
        ]
        stats = summarize(rows)
        self.assertEqual(stats["arms"]["B"]["joint_pass"], 0)
        self.assertEqual(stats["arms"]["B"]["review_queue"], ["B"])
