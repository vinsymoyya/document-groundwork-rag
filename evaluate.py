"""Small real-model smoke evaluation on the original fictional PDF fixtures."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from rag import RagSession, extract_pdf, ollama_chat

ROOT = Path(__file__).parent
CASES = [
    ('What is the Saffron API request limit?', '240', 'sample_api.pdf'),
    ('How should I retry requests that exceed it?', 'exponential', 'sample_api.pdf'),
    ('How long are Saffron backups retained?', '14', 'sample_operations.pdf'),
    ('How often are those restore drills performed?', 'month', 'sample_operations.pdf'),
    ('What is the price of a premium subscription?', None, None),
]

if __name__ == '__main__':
    chunks = []
    for name in ('sample_api.pdf', 'sample_operations.pdf'):
        chunks.extend(extract_pdf(name, (ROOT / name).read_bytes()))
    session = RagSession(chunks)
    results = []
    for question, expected, source in CASES:
        started = time.perf_counter()
        result = session.ask(question, ollama_chat)
        passed = result['abstained'] if expected is None else (
            not result['abstained'] and expected in result['answer'].lower()
            and source in {item['document'] for item in result['sources']})
        item = {'question': question, 'expected_term': expected, 'expected_source': source,
                'passed': passed, 'seconds': round(time.perf_counter() - started, 3), **result}
        results.append(item)
        print(json.dumps(item), flush=True)
    report = {'run_utc': datetime.now(timezone.utc).isoformat(),
              'model': os.environ.get('OLLAMA_MODEL', 'qwen2.5-coder:7b'),
              'dataset': 'Two original fictional one-page PDF fixtures; five smoke cases, not a general accuracy benchmark.',
              'passed': sum(item['passed'] for item in results), 'total': len(results), 'results': results}
    (ROOT / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if all(item['passed'] for item in results) else 1)
