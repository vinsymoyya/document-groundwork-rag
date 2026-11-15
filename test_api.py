import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.root = Path(__file__).parent

    def upload(self):
        return self.client.post('/api/documents', files=[
            ('files', ('sample_api.pdf', (self.root / 'sample_api.pdf').read_bytes(), 'application/pdf')),
            ('files', ('sample_operations.pdf', (self.root / 'sample_operations.pdf').read_bytes(), 'application/pdf')),
        ])

    def test_two_pdfs_can_be_uploaded_and_unknown_question_abstains(self):
        uploaded = self.upload()
        self.assertEqual(uploaded.status_code, 200)
        payload = uploaded.json()
        self.assertEqual(payload['chunks'], 2)
        self.assertEqual(payload['documents'], ['sample_api.pdf', 'sample_operations.pdf'])
        with patch('app.ollama_chat', side_effect=AssertionError('No model needed for zero retrieval')):
            response = self.client.post('/api/chat', json={'session_id': payload['session_id'], 'question': 'Wimbledon tennis champion?'})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['abstained'])

    def test_session_clear_removes_access(self):
        session_id = self.upload().json()['session_id']
        self.assertTrue(self.client.delete('/api/sessions/' + session_id).json()['cleared'])
        self.assertEqual(self.client.post('/api/chat', json={'session_id': session_id, 'question': 'API limit?'}).status_code, 404)

    def test_bad_pdf_and_duplicate_names_are_rejected(self):
        self.assertEqual(self.client.post('/api/documents', files=[('files', ('bad.pdf', b'bad', 'application/pdf'))]).status_code, 400)
        content = (self.root / 'sample_api.pdf').read_bytes()
        response = self.client.post('/api/documents', files=[('files', ('same.pdf', content, 'application/pdf')), ('files', ('same.pdf', content, 'application/pdf'))])
        self.assertEqual(response.status_code, 400)

    def test_model_outage_returns_actionable_error_not_a_fabricated_answer(self):
        session_id = self.upload().json()['session_id']
        with patch('app.ollama_chat', side_effect=ConnectionError('Local model unavailable')):
            response = self.client.post('/api/chat', json={'session_id': session_id, 'question': 'What is the Saffron API request limit?'})
        self.assertEqual(response.status_code, 502)
        self.assertIn('Ollama', response.json()['detail'])


if __name__ == '__main__':
    unittest.main()
