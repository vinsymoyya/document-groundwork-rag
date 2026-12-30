# Document Groundwork

Ask questions across text PDFs, images and short MP4 clips. Each accepted answer includes a matched excerpt with a page or a generated visual observation with its source and frame time. Review the original file before acting on an answer.

The project includes a reusable Python package, a single-worker FastAPI reference app, and an offline evaluation harness. The original PDF assignment and its [historical smoke run](evaluation.json) remain available. [Release criteria and failure analysis](ASSURANCE.md) describe what still needs validation.

**Current decision is hold.** The baseline passed 9/14 fictional cases and the stricter candidate passed 2/14. The human-labeled external grounding audit showed eight false accepts out of ten unsupported answers. See the [run](results/local/summary.json) and [external judge audit](results/grounding.json) before choosing a model.

## Try it in your browser

[Open Groundwork](https://vinsymoyya.github.io/document-groundwork-rag/) and ask **How long are backups retained?** Open the match from `sample_operations.pdf` to check the 14-day policy on page 1. Both sample documents describe a fictional service.

[![Browser walkthrough showing a backup retention question, its matching passage and the cited PDF page](docs/images/search.gif)](https://vinsymoyya.github.io/document-groundwork-rag/)

<details>
<summary>View still screenshots of the workspace and source page</summary>

![The workspace with two sample PDFs loaded and suggested questions](docs/images/workspace.png)

![The operations PDF open to the original backup retention paragraph](docs/images/source.png)

</details>

GitHub Pages searches PDF, Markdown and text files in the browser. For generated answers, image descriptions and video analysis, [connect your own Groundwork server](https://vinsymoyya.github.io/document-groundwork-rag/connection.html). Asking in API mode sends your selected files and question to that server.

## How the Python pipeline works

![PDF pages and visual observations enter retrieval. The model proposes an answer and quotes. Missing retrieval or a failed evidence check leads to abstention.](docs/images/pipeline.svg)

The model sees ranked text excerpts with source IDs. Groundwork matches each returned quotation to its excerpt before showing the answer. A matching quotation can still be irrelevant, so check the original source.

### From pixels to searchable evidence

![The test image shows a green circle. The clip shows a red square at 0 ms and a blue circle at 500 ms, each paired with its recorded model description.](docs/images/observations.gif)

These are the actual [test fixtures](fixtures.py) and [recorded observations](results/local/run.json), shown at a slower pace. The vision model described both frames correctly. The answer model still returned malformed output on the question about the second frame. [See the failure analysis](ASSURANCE.md#paired-local-run).

## Use in another model pipeline

Install from this checkout with Python 3.11+ using `python -m pip install .`. This installs the **groundwork** library independently of the web app.

```python
from pathlib import Path
from groundwork import Provider, RagSession, ingest

vision = Provider("gemma4:e2b")
answer = Provider("qwen2.5-coder:7b")
paths = [Path("sample_api.pdf"), Path("sample_operations.pdf")]
# Append local .png, .jpg, .webp or .mp4 paths to mix sources.
chunks = [c for path in paths for c in ingest(path.name, path.read_bytes(), vision)]
session = RagSession(chunks, variant="A")
print(session.ask("How many requests per minute does Saffron allow?", answer))
```

For a chat-completions-compatible endpoint use `Provider(model, "https://your-host.example/v1", "compatible", key)`. The built-in client sends JSON mode, temperature zero and a token limit. Models with different APIs can use a plain Python function. No provider SDK is required.

* `answer(messages)` takes a list of role/content dictionaries and returns an object or JSON string such as `{"answer":"240 per minute [S1]","evidence":[{"id":"S1","quote":"240 requests per minute"}]}`. For insufficient evidence return `{"answer":"","evidence":[]}`.
* `vision(messages, *, image)` receives JPEG bytes and returns `{"observation":"A green circle on white."}`. The answer model only sees text. A separate captioning model makes this usable with text-only LLMs.
* `session.retrieve(question)` returns ranked (Chunk, score) pairs without generation. `session.ask` adds history and checks citations. Use one session per conversation, serialize calls, pass distinct filenames and treat returned text as untrusted.

## Run the reference service

```sh
python -m venv .venv
# Activate .venv first
python -m pip install -r requirements-dev.txt
# With Ollama running and the models installed
export RAG_MODEL=qwen2.5-coder:7b
export VISION_MODEL=gemma4:e2b
python -m uvicorn app:app --host 127.0.0.1 --port 8765 --workers 1 --no-access-log
```

Open <http://127.0.0.1:8765>. On PowerShell use `$env:VISION_MODEL='gemma4:e2b'` and analogous assignments. For PDFs alone omit the vision settings. The local answer defaults to `OLLAMA_MODEL` or `qwen2.5-coder:7b`. No models download automatically.

| Setting | Behavior |
| --- | --- |
| `RAG_`, `VISION_`, `JUDGE_` | Independent roles. Append `MODEL`, `PROTOCOL` (ollama or compatible), `URL` (base URL) or `API_KEY` (compatible only). Ollama defaults to `OLLAMA_HOST` or loopback port 11434. |
| `GROUNDWORK_TOKEN` | Optional shared bearer secret for /api routes. Enter in the browser or use an Authorization header. Leave unset only for trusted local testing. |
| `GROUNDWORK_DB` | SQLite metrics path, default groundwork.sqlite3. Keep outside source control and any synchronized folder for sensitive deployments. |
| `GROUNDWORK_EXPERIMENT`, `GROUNDWORK_B_PERCENT` | Experiment ID and percentage of new sessions assigned to B. Defaults are citation-v1 and 0. Set a new ID for changed models, prompts or allocation. |

Only configure providers approved for the data. Visual models receive resized images or frames. Answer models receive questions, recent history, filenames and retrieved snippets. The judge runs separately on evaluation rows. Hosted endpoints may retain data and charge for retries.

### API and limits

1. POST multipart files as repeated `files` to `/api/documents`. Each successful upload creates a fresh session. Keep the session ID secret.
2. POST JSON `{"session_id":"…","request_id":"turn-001","question":"What is the API request limit?"}` to `/api/chat`. Reuse the same ID and question for retries. A changed question under that ID returns 409. Omitting the ID creates a unique request.
3. POST `{"session_id":"…","turn_id":"…","rating":"wrong_source"}` to `/api/feedback`. One rating per turn. Other choices are helpful, incorrect, incomplete and slow.
4. DELETE `/api/sessions/{session_id}` to remove access. See `/docs` for interactive schemas.

Up to five distinct files at 10 MiB each, fixed Content-Length required. PDFs allow 150 pages and 200,000 characters each. Scans need OCR first. Still PNG/JPEG/WebP up to 16 MP. MP4 accepts one video stream, up to 900 frames, 30 seconds and 2.1 MP per frame. The decoder examines candidates at least 250 ms apart, prioritizes scene changes and retains up to six observations including first and last sampled frames. Times are relative to the first decoded frame. Audio and unsampled events are outside coverage.

### Validation

```sh
python -m unittest discover -v
export JUDGE_MODEL=gemma4:e2b
python benchmark.py tmp/trial --run
python benchmark.py tmp/trial --resume
python benchmark.py tmp/trial --labels tmp/reviewed.json
```

Unit tests use scripted model boundaries and real file parsing. The last three commands illustrate an actual model run, restart and independent human-label audit. Supply a completed review file for the last command. See [the evaluation protocol](ASSURANCE.md). `evaluate.py` still runs the original five-question PDF smoke test and overwrites evaluation.json.

## Deployment boundary

Use trusted inputs locally. Sessions, conversation history and successful request replays live in one worker. They expire after 30 idle minutes on subsequent access or upload, or immediately on restart. Limits are 100 sessions, 100 completed turns per session and four concurrent inference/index operations. Upload parsing may spool to the OS temporary directory. Clearing does not cancel in-flight calls or erase aggregate telemetry.

Before public use isolate native media and PDF parsing with CPU, memory, disk, time and network limits. Terminate TLS, authenticate individual users, enforce tenant ownership, rate and body limits at ingress, redact URLs from logs, govern provider retention and store shared session/replay state transactionally for multiple workers. A shared token alone does not provide tenant isolation. Run representative load and safety evaluations before enabling traffic.

MIT. See [LICENSE](LICENSE). Review model licenses separately.
