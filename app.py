"""Single-worker reference service. Use a trusted ingress and an isolated decoder for public traffic."""

import os
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from groundwork import DocumentError, ProviderError, RagSession, ingest
from groundwork.monitor import Monitor, assign
from rag import MAX_FILE_BYTES, ollama_chat

app = FastAPI(title="Document Groundwork", version="0.2.0")
ROOT = Path(__file__).parent
TTL_SECONDS = 30 * 60
MAX_SESSIONS = 100
MAX_TURNS = 100
EXPERIMENT = os.getenv("GROUNDWORK_EXPERIMENT", "citation-v1")
PERCENT = int(os.getenv("GROUNDWORK_B_PERCENT", "0"))
assign("validation", EXPERIMENT, PERCENT)
monitor = Monitor(os.getenv("GROUNDWORK_DB", "groundwork.sqlite3"))
slots = threading.BoundedSemaphore(4)


@dataclass
class Session:
    rag: RagSession
    cohort: str = field(default_factory=lambda: uuid.uuid4().hex)
    touched: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    replies: dict = field(default_factory=dict)
    active: int = 0


sessions: dict[str, Session] = {}
registry_lock = threading.Lock()


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=32, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex, pattern=r"^[a-zA-Z0-9_-]{1,80}$")


class Feedback(BaseModel):
    session_id: str = Field(min_length=32, max_length=64)
    turn_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    rating: Literal["helpful", "incorrect", "wrong_source", "incomplete", "slow"]


@app.middleware("http")
async def guard(request: Request, call_next):
    token = os.getenv("GROUNDWORK_TOKEN")
    if (
        token
        and request.url.path.startswith("/api/")
        and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), ("Bearer " + token).encode()
        )
    ):
        return JSONResponse({"detail": "Access token required."}, 401)
    if request.method == "POST":
        limit = 51 * 1024 * 1024 if request.url.path == "/api/documents" else 16384
        size = request.headers.get("content-length", "")
        if (
            not size.isdecimal()
            or len(size) > 10
            or int(size) > limit
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "Invalid or excessive request length."}, 413)
    return await call_next(request)


@contextmanager
def capacity():
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "At capacity. Retry later.")
    try:
        yield
    finally:
        slots.release()


def expire():
    now = time.monotonic()
    for key in [k for k, s in sessions.items() if not s.active and now - s.touched > TTL_SECONDS]:
        del sessions[key]


@contextmanager
def access(key):
    with registry_lock:
        expire()
        session = sessions.get(key)
        if not session:
            raise HTTPException(404, "Session expired or was not found. Upload sources again.")
        session.active += 1
    try:
        with session.lock:
            with registry_lock:
                if key not in sessions:
                    raise HTTPException(404, "Session cleared.")
            yield session
    finally:
        with registry_lock:
            session.active -= 1
            session.touched = time.monotonic()


@app.get("/")
def index():
    return FileResponse(ROOT / "ui.html")


@app.post("/api/documents")
def upload_documents(files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= 5:
        raise HTTPException(400, "Upload between one and five sources.")
    chunks, names = [], []
    with capacity():
        with registry_lock:
            expire()
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "Session limit reached.")
        try:
            for uploaded in files:
                parsed = ingest(uploaded.filename or "", uploaded.file.read(MAX_FILE_BYTES + 1))
                name = parsed[0].document
                if name.casefold() in {n.casefold() for n in names}:
                    raise DocumentError("Use distinct filenames.")
                names.append(name)
                chunks.extend(parsed)
        except DocumentError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(502, "Vision model failed. Check the configured provider.") from exc
        key = uuid.uuid4().hex
        session = Session(RagSession(chunks, assign(key, EXPERIMENT, PERCENT)))
        with registry_lock:
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "Session limit reached.")
            sessions[key] = session
    return {"session_id": key, "documents": names, "chunks": len(chunks), "expires_after_idle_minutes": 30}


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Enter a question.")
    with access(request.session_id) as session:
        prior = session.replies.get(request.request_id)
        if prior:
            if prior[0] != question:
                raise HTTPException(409, "Request ID already used for another question.")
            return prior[1]
        if len(session.replies) >= MAX_TURNS:
            raise HTTPException(409, "Turn limit reached. Start another session.")
        with capacity():
            turn = uuid.uuid4().hex
            start = time.perf_counter()
            history = session.rag.history.copy()
            try:
                try:
                    reply = session.rag.ask(question, ollama_chat)
                    reply["turn_id"] = turn
                except Exception as exc:
                    monitor.record(
                        turn,
                        session.cohort,
                        EXPERIMENT,
                        session.rag.variant,
                        "model_error",
                        round((time.perf_counter() - start) * 1000),
                    )
                    raise HTTPException(
                        502, "Model request failed. Check Ollama or the configured endpoint."
                    ) from exc
                monitor.record(
                    turn,
                    session.cohort,
                    EXPERIMENT,
                    session.rag.variant,
                    reply["reason"],
                    round((time.perf_counter() - start) * 1000),
                )
            except sqlite3.Error as exc:
                session.rag.history = history
                raise HTTPException(503, "Monitoring storage unavailable.") from exc
            session.replies[request.request_id] = (question, reply)
            return reply


@app.post("/api/feedback")
def feedback(request: Feedback):
    with access(request.session_id) as session:
        try:
            if not monitor.rate(request.turn_id, session.cohort, request.rating):
                raise HTTPException(409, "Unknown turn or feedback already submitted.")
        except sqlite3.Error as exc:
            raise HTTPException(503, "Monitoring storage unavailable.") from exc
    return {"recorded": True}


@app.delete("/api/sessions/{session_id}")
def clear_session(session_id: str):
    with registry_lock:
        sessions.pop(session_id, None)
    return {"cleared": True}
