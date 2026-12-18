"""FastAPI application and SQLite persistence for ResearchAI."""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import answer_chat

load_dotenv()

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DATABASE = ROOT / "researchai.sqlite3"
CANCEL_EVENTS: dict[str, threading.Event] = {}
CANCEL_LOCK = threading.Lock()

app = FastAPI(title="ResearchAI", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    request_id: str | None = None
    message: str = Field(default="", max_length=10000)
    regenerate: bool = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect_db() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with connect_db() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS messages_by_conversation
                ON messages(conversation_id, id);
            """
        )


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "ResearchAI"}


@app.post("/api/conversations")
def create_conversation():
    conversation_id = str(uuid.uuid4())
    timestamp = utc_now()
    with connect_db() as connection:
        connection.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (conversation_id, "New chat", timestamp, timestamp),
        )
    return {"id": conversation_id, "title": "New chat", "created_at": timestamp}


@app.get("/api/conversations")
def list_conversations():
    with connect_db() as connection:
        rows = connection.execute(
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   (SELECT content FROM messages m WHERE m.conversation_id=c.id
                    ORDER BY m.id DESC LIMIT 1) AS preview
            FROM conversations c ORDER BY c.updated_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    with connect_db() as connection:
        conversation = connection.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        rows = connection.execute(
            "SELECT id, role, content, sources_json, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    messages = [
        {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
    return {**dict(conversation), "messages": messages}


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    with connect_db() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "id": conversation_id}


@app.post("/api/chat")
def chat(request: ChatRequest):
    message = request.message.strip()
    if not request.regenerate and not message:
        raise HTTPException(status_code=422, detail="Message cannot be blank.")

    conversation_id = request.conversation_id or str(uuid.uuid4())
    request_id = request.request_id or str(uuid.uuid4())
    cancel_event = threading.Event()
    with CANCEL_LOCK:
        CANCEL_EVENTS[request_id] = cancel_event
    timestamp = utc_now()
    try:
        with connect_db() as connection:
            conversation = connection.execute(
                "SELECT id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if conversation is None:
                if request.conversation_id or request.regenerate:
                    raise HTTPException(status_code=404, detail="Conversation not found.")
                connection.execute(
                    "INSERT INTO conversations(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (conversation_id, message[:72], timestamp, timestamp),
                )

            all_rows = connection.execute(
                "SELECT id, role, content FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
            if request.regenerate:
                last_user_index = next(
                    (i for i in range(len(all_rows) - 1, -1, -1) if all_rows[i]["role"] == "user"),
                    None,
                )
                if last_user_index is None:
                    raise HTTPException(status_code=400, detail="There is no answer to regenerate.")
                message = all_rows[last_user_index]["content"]
                history = [dict(row) for row in all_rows[:last_user_index]][-12:]
                connection.execute(
                    "DELETE FROM messages WHERE conversation_id = ? AND id > ?",
                    (conversation_id, all_rows[last_user_index]["id"]),
                )
            else:
                history = [dict(row) for row in all_rows[-12:]]
                connection.execute(
                    "INSERT INTO messages(conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                    (conversation_id, message, timestamp),
                )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )

        answer, sources = answer_chat(message, history, cancel_event=cancel_event)
        if cancel_event.is_set():
            raise InterruptedError("Response generation was stopped.")

        answer_time = utc_now()
        with connect_db() as connection:
            cursor = connection.execute(
                "INSERT INTO messages(conversation_id, role, content, sources_json, created_at) "
                "VALUES (?, 'assistant', ?, ?, ?)",
                (conversation_id, answer, json.dumps(sources), answer_time),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (answer_time, conversation_id),
            )
            message_id = cursor.lastrowid

        return {
            "conversation_id": conversation_id,
            "request_id": request_id,
            "message": {
                "id": message_id,
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "created_at": answer_time,
            },
        }
    except InterruptedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"ResearchAI could not complete this response: {exc}",
        ) from exc
    finally:
        with CANCEL_LOCK:
            CANCEL_EVENTS.pop(request_id, None)


@app.post("/api/chat/{request_id}/cancel")
def cancel_chat(request_id: str):
    with CANCEL_LOCK:
        event = CANCEL_EVENTS.get(request_id)
        if event is None:
            return {"stopped": False, "message": "Request is no longer running."}
        event.set()
    return {"stopped": True}
