import io
import unittest

from pypdf import PdfWriter

from rag import Chunk, DocumentError, RagSession, extract_pdf


class ScriptedModel:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.output


class RagTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Chunk('api.pdf', 1, 'Saffron API allows 240 requests per minute. Retry HTTP 429 with exponential backoff.'),
            Chunk('operations.pdf', 2, 'Saffron backups are retained for 14 days. Restore drills run every month.'),
        ]

    def test_answer_cites_real_pdf_page_and_quote(self):
        model = ScriptedModel({'answer': 'The limit is 240 requests per minute.', 'evidence': [{'id': 'S1', 'quote': '240 requests per minute'}]})
        session = RagSession(self.chunks)
        result = session.ask('What is the Saffron API request limit?', model)
        self.assertFalse(result['abstained'])
        self.assertEqual(result['sources'][0]['document'], 'api.pdf')
        self.assertEqual(result['sources'][0]['page'], 1)
        self.assertIn('240', result['answer'])

    def test_unknown_topic_abstains_without_calling_model(self):
        model = ScriptedModel({})
        result = RagSession(self.chunks).ask('Who won Wimbledon tennis?', model)
        self.assertTrue(result['abstained'])
        self.assertEqual(model.calls, [])

    def test_unverifiable_quote_is_rejected(self):
        model = ScriptedModel({'answer': 'The limit is one million.', 'evidence': [{'id': 'S1', 'quote': 'one million'}]})
        self.assertTrue(RagSession(self.chunks).ask('Saffron API request limit?', model)['abstained'])

    def test_nonexistent_citation_is_rejected(self):
        model = ScriptedModel({'answer': '240', 'evidence': [{'id': 'S999', 'quote': '240'}]})
        self.assertTrue(RagSession(self.chunks).ask('Saffron API request limit?', model)['abstained'])

    def test_followup_keeps_prior_topic_but_not_another_session(self):
        first = RagSession(self.chunks)
        first.ask('What is the Saffron API limit?', ScriptedModel({'answer': '240 requests per minute.', 'evidence': [{'id': 'S1', 'quote': '240 requests per minute'}]}))
        model = ScriptedModel({'answer': 'Use exponential backoff.', 'evidence': [{'id': 'S1', 'quote': 'exponential backoff'}]})
        result = first.ask('And how should I handle retries?', model)
        self.assertFalse(result['abstained'])
        self.assertIn('What is the Saffron API limit?', str(model.calls[0]))
        self.assertEqual(RagSession(self.chunks).history, [])

    def test_invalid_and_image_only_pdf_are_reported(self):
        with self.assertRaises(DocumentError):
            extract_pdf('bad.pdf', b'not a PDF')
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        stream = io.BytesIO()
        writer.write(stream)
        with self.assertRaisesRegex(DocumentError, 'extractable text'):
            extract_pdf('scan.pdf', stream.getvalue())

    def test_pdf_filename_cannot_escape_source_label(self):
        with self.assertRaises(DocumentError):
            extract_pdf('../not-pdf.txt', b'hello')


if __name__ == '__main__':
    unittest.main()
