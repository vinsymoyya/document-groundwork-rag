import io
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

import app
from fixtures import card, media
from groundwork import DocumentError, ProviderError, RagSession, ingest
from groundwork.monitor import Monitor


class ServiceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Monitor(Path(folder.name) / "test.db")
        self.enterContext(patch("app.monitor", self.db))
        self.enterContext(patch("app.sessions", {}))
        self.enterContext(patch("app.PERCENT", 100))
        self.client = TestClient(app.app)

    def upload(self):
        return self.client.post(
            "/api/documents", files={"files": ("test.pdf", Path("sample_api.pdf").read_bytes())}
        ).json()["session_id"]

    def test_duplicate_concurrent_requests_and_feedback(self):
        key = self.upload()
        data = {"session_id": key, "question": "Saffron API limit?", "request_id": "id1"}
        reply = {"answer": "240 [S1]", "evidence": [{"id": "S1", "quote": "240"}]}
        with patch("app.ollama_chat", return_value=reply) as model, ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(lambda _: self.client.post("/api/chat", json=data).json(), range(4)))
        self.assertTrue(all(r == replies[0] for r in replies))
        self.assertEqual(model.call_count, 1)
        self.assertEqual(len(app.sessions[key].rag.history), 2)
        self.assertEqual(self.client.post("/api/chat", json=dict(data, question="other")).status_code, 409)
        rating = {"session_id": key, "turn_id": replies[0]["turn_id"], "rating": "helpful"}
        for _ in range(2):
            self.assertEqual(self.client.post("/api/feedback", json=rating).status_code, 200)
        for bad in [dict(rating, session_id=self.upload()), dict(rating, rating="incorrect")]:
            self.assertEqual(self.client.post("/api/feedback", json=bad).status_code, 409)
        report = self.db.report(app.EXPERIMENT)["B"]
        self.assertEqual(report["turns"], 1)
        self.assertEqual(report["helpful_sessions"], 1)
        self.assertEqual(self.db.purge(10**10), 1)
        self.assertEqual(self.db.report(app.EXPERIMENT), {})

    def test_monitor_failure_rolls_back_history(self):
        key = self.upload()
        with patch.object(self.db, "record", side_effect=sqlite3.OperationalError):
            response = self.client.post("/api/chat", json={"session_id": key, "question": "Wimbledon?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(app.sessions[key].rag.history, [])
        self.assertEqual(app.sessions[key].replies, {})

    def test_token_and_length_limits(self):
        with patch.dict(os.environ, GROUNDWORK_TOKEN="test-token"):
            self.assertEqual(self.client.post("/api/chat", json={}).status_code, 401)
            self.assertEqual(
                self.client.post(
                    "/api/chat", content=b"x" * 20000, headers={"Authorization": "Bearer test-token"}
                ).status_code,
                413,
            )

    def test_vision_api(self):
        buf = io.BytesIO()
        card("green", "ellipse").save(buf, "PNG")
        with patch(
            "groundwork.media.configured", return_value=Mock(return_value={"observation": "Green circle"})
        ):
            response = self.client.post("/api/documents", files={"files": ("card.png", buf.getvalue())})
        self.assertEqual(response.status_code, 200)
        with patch(
            "app.ollama_chat",
            return_value={"answer": "Green [S1]", "evidence": [{"id": "S1", "quote": "Green circle"}]},
        ):
            answer = self.client.post(
                "/api/chat", json={"session_id": response.json()["session_id"], "question": "circle?"}
            ).json()
        self.assertTrue(answer["sources"][0]["derived"])
        self.assertIsNone(answer["sources"][0]["page"])

    def test_invalid_media(self):
        model = Mock(return_value={})
        for name in ["bad.png", "bad.mp4", "bad.wav"]:
            with self.assertRaises(DocumentError):
                ingest(name, b"bad", model)
        model.assert_not_called()
        buf = io.BytesIO()
        card("red", "ellipse").save(buf, "PNG")
        with self.assertRaises(ProviderError):
            ingest("test.png", buf.getvalue(), model)

    def test_video_decodes_pixels_and_preserves_times(self):
        def vision(messages, image):
            r, _g, b = Image.open(io.BytesIO(image)).getpixel((180, 180))
            return {"observation": "red square" if r > b else "blue circle"}

        chunks = ingest("clip.mp4", media()["clip.mp4"], vision)
        self.assertEqual(
            [(c.timestamp_ms, c.text) for c in chunks], [(0, "red square"), (500, "blue circle")]
        )
        answer = RagSession(chunks, "B").ask(
            "blue circle?",
            Mock(return_value={"answer": "Blue [S1]", "evidence": [{"id": "S1", "quote": "blue circle"}]}),
        )
        self.assertEqual(answer["sources"][0]["timestamp_ms"], 500)

    def test_session_interval_counts_exposures_once(self):
        from groundwork.monitor import compare_sessions

        for i in range(4):
            self.db.record(str(i), "a" if i < 2 else "b", "pilot", "A" if i < 2 else "B", "answered", 40)
        self.db.rate("2", "b", "helpful")
        report = self.db.report("pilot")
        self.assertEqual(report["A"]["sessions"], 1)
        self.assertEqual(report["B"]["rated_sessions"], 1)
        comparison = compare_sessions(report)
        self.assertEqual(comparison["delta"], 1)
        self.assertLess(comparison["newcombe_95"][0], 0)
        self.assertIsNone(compare_sessions({}))
