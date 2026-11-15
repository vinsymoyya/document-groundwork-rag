"""Local FastAPI demo. Start with: python -m uvicorn app:app --host 127.0.0.1."""
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import MAX_FILE_BYTES, DocumentError, RagSession, extract_pdf, ollama_chat

app = FastAPI(title='Document Groundwork', version='0.1.0')
ROOT = Path(__file__).parent
TTL_SECONDS = 30 * 60
MAX_SESSIONS = 100


@dataclass
class Session:
    rag: RagSession
    touched: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


sessions: dict[str, Session] = {}
registry_lock = threading.Lock()


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=32, max_length=64)
    question: str = Field(min_length=1, max_length=2000)


@app.get('/')
def index():
    return FileResponse(ROOT / 'ui.html')


@app.post('/api/documents')
def upload_documents(files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= 5:
        raise HTTPException(400, 'Upload between one and five PDFs.')
    chunks, names = [], set()
    for uploaded in files:
        try:
            content = uploaded.file.read(MAX_FILE_BYTES + 1)
            parsed = extract_pdf(uploaded.filename or '', content)
        except DocumentError as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            uploaded.file.close()
        name = parsed[0].document
        if name.casefold() in names:
            raise HTTPException(400, 'Use a different filename for each PDF to keep citations unambiguous.')
        names.add(name.casefold())
        chunks.extend(parsed)
    session_id = uuid.uuid4().hex
    with registry_lock:
        now = time.monotonic()
        for key in [key for key, value in sessions.items() if now - value.touched > TTL_SECONDS]:
            del sessions[key]
        if len(sessions) >= MAX_SESSIONS:
            raise HTTPException(503, 'Demo is at capacity. Try again later.')
        sessions[session_id] = Session(RagSession(chunks))
    return {'session_id': session_id, 'documents': list(dict.fromkeys(chunk.document for chunk in chunks)),
            'chunks': len(chunks), 'expires_after_idle_minutes': 30}


@app.post('/api/chat')
def chat(request: ChatRequest):
    with registry_lock:
        session = sessions.get(request.session_id)
        if not session or time.monotonic() - session.touched > TTL_SECONDS:
            sessions.pop(request.session_id, None)
            raise HTTPException(404, 'Session expired or was not found. Upload the PDFs again.')
        session.touched = time.monotonic()
    try:
        with session.lock:
            return session.rag.ask(request.question, ollama_chat)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        # Do not return model, filesystem or network internals to the browser.
        raise HTTPException(502, 'The local language model could not complete this request. Check that Ollama and the configured model are running.') from exc


@app.delete('/api/sessions/{session_id}')
def clear_session(session_id: str):
    with registry_lock:
        sessions.pop(session_id, None)
    return {'cleared': True}
