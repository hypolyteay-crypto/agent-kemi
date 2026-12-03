import hashlib
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from agent_kemi.config import Settings


CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.notes_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.settings.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(filename, content_hash)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    content TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content,
                    filename UNINDEXED,
                    chunk_id UNINDEXED
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    content,
                    memory_id UNINDEXED
                );
                CREATE TABLE IF NOT EXISTS pending_actions (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    preview TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _split_chunks(content: str) -> list[str]:
        clean = content.strip()
        if not clean:
            return []
        chunks = []
        start = 0
        while start < len(clean):
            end = min(start + CHUNK_SIZE, len(clean))
            if end < len(clean):
                boundary = clean.rfind(" ", start + CHUNK_SIZE // 2, end)
                if boundary > start:
                    end = boundary
            chunks.append(clean[start:end].strip())
            if end == len(clean):
                break
            start = max(start + 1, end - CHUNK_OVERLAP)
        return [chunk for chunk in chunks if chunk]

    def add_document(self, filename: str, content: str) -> dict:
        safe_name = Path(filename).name
        if not safe_name or Path(safe_name).suffix.lower() not in {".txt", ".md"}:
            raise ValueError("Only .txt and .md documents are supported.")
        if len(content.encode("utf-8")) > self.settings.max_document_bytes:
            raise ValueError("Document exceeds the 500 KB limit.")
        chunks = self._split_chunks(content)
        if not chunks:
            raise ValueError("Document is empty.")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        document_id = str(uuid.uuid4())
        with self._connect() as db:
            existing = db.execute(
                "SELECT id FROM documents WHERE filename = ? AND content_hash = ?",
                (safe_name, digest),
            ).fetchone()
            if existing:
                count = db.execute(
                    "SELECT COUNT(*) AS count FROM chunks WHERE document_id = ?",
                    (existing["id"],),
                ).fetchone()["count"]
                return {"id": existing["id"], "filename": safe_name, "chunks": count, "already_indexed": True}
            db.execute(
                "INSERT INTO documents (id, filename, content_hash, created_at) VALUES (?, ?, ?, ?)",
                (document_id, safe_name, digest, _utc_now()),
            )
            for position, chunk in enumerate(chunks):
                cursor = db.execute(
                    "INSERT INTO chunks (document_id, position, content) VALUES (?, ?, ?)",
                    (document_id, position, chunk),
                )
                db.execute(
                    "INSERT INTO chunks_fts (rowid, content, filename, chunk_id) VALUES (?, ?, ?, ?)",
                    (cursor.lastrowid, chunk, safe_name, str(cursor.lastrowid)),
                )
        return {"id": document_id, "filename": safe_name, "chunks": len(chunks), "already_indexed": False}

    @staticmethod
    def _fts_query(query: str) -> str:
        terms = re.findall(r"[\w]{2,}", query, flags=re.UNICODE)
        return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms[:12])

    def search_documents(self, query: str, limit: int = 5) -> list[dict]:
        expression = self._fts_query(query)
        if not expression:
            return []
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT f.filename, c.content, c.position
                FROM chunks_fts AS f
                JOIN chunks AS c ON c.id = CAST(f.chunk_id AS INTEGER)
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts)
                LIMIT ?
                """,
                (expression, limit),
            ).fetchall()
        return [
            {"source": row["filename"], "excerpt": row["content"], "chunk": row["position"] + 1}
            for row in rows
        ]

    def list_documents(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT d.id, d.filename, d.created_at, COUNT(c.id) AS chunks
                FROM documents AS d LEFT JOIN chunks AS c ON c.document_id = d.id
                GROUP BY d.id ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def search_memories(self, query: str, limit: int = 5) -> list[dict]:
        expression = self._fts_query(query)
        if not expression:
            return []
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT m.id, m.content, m.created_at
                FROM memories_fts AS f
                JOIN memories AS m ON m.id = f.memory_id
                WHERE memories_fts MATCH ?
                ORDER BY bm25(memories_fts)
                LIMIT ?
                """,
                (expression, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def prepare_action(self, kind: str, title: str, preview: str, payload: dict) -> dict:
        action_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO pending_actions (id, kind, title, preview, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (action_id, kind, title, preview, json.dumps(payload, ensure_ascii=False), _utc_now()),
            )
        return {
            "id": action_id,
            "kind": kind,
            "title": title,
            "preview": preview,
            "status": "pending",
        }

    def prepare_note(self, filename: str, content: str) -> dict:
        if not content.strip() or len(content.encode("utf-8")) > 20_000:
            raise ValueError("Note content must be between 1 byte and 20 KB.")
        stem = Path(filename).stem
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-_").lower()[:40] or "note"
        action_id = str(uuid.uuid4())
        relative_path = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{slug}-{action_id[:8]}.md"
        return self._prepare_action(
            action_id,
            "create_note",
            f"Create note: {relative_path}",
            content,
            {"filename": relative_path, "content": content},
        )

    def prepare_memory(self, content: str) -> dict:
        clean = content.strip()
        if not clean or len(clean) > 1000:
            raise ValueError("A memory must contain between 1 and 1,000 characters.")
        return self.prepare_action(
            "save_memory",
            "Save a memory",
            clean,
            {"content": clean},
        )

    def _prepare_action(self, action_id: str, kind: str, title: str, preview: str, payload: dict) -> dict:
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO pending_actions (id, kind, title, preview, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (action_id, kind, title, preview, json.dumps(payload, ensure_ascii=False), _utc_now()),
            )
        return {"id": action_id, "kind": kind, "title": title, "preview": preview, "status": "pending"}

    def get_action(self, action_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM pending_actions WHERE id = ?", (action_id,)).fetchone()
        if not row:
            return None
        action = dict(row)
        action["payload"] = json.loads(action["payload"])
        return action

    def list_pending_actions(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT id, kind, title, preview, status
                FROM pending_actions WHERE status = 'pending'
                ORDER BY created_at
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def reject_action(self, action_id: str) -> dict:
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE pending_actions SET status = 'rejected' WHERE id = ? AND status = 'pending'",
                (action_id,),
            )
            if cursor.rowcount == 0:
                row = db.execute("SELECT status FROM pending_actions WHERE id = ?", (action_id,)).fetchone()
                if not row:
                    raise KeyError("Action not found.")
                if row["status"] != "rejected":
                    raise ValueError(f"Action is already {row['status']}.")
        return {"id": action_id, "status": "rejected"}

    def approve_action(self, action_id: str) -> dict:
        with self._connect() as db:
            row = db.execute("SELECT * FROM pending_actions WHERE id = ?", (action_id,)).fetchone()
            if not row:
                raise KeyError("Action not found.")
            if row["status"] == "approved":
                return {"id": action_id, "status": "approved"}
            if row["status"] != "pending":
                raise ValueError(f"Action is already {row['status']}.")
            payload = json.loads(row["payload"])
            cursor = db.execute(
                "UPDATE pending_actions SET status = 'approved' WHERE id = ? AND status = 'pending'",
                (action_id,),
            )
            if cursor.rowcount != 1:
                raise ValueError("Action is no longer pending.")
            if row["kind"] == "save_memory":
                memory_id = str(uuid.uuid4())
                db.execute(
                    "INSERT INTO memories (id, content, created_at) VALUES (?, ?, ?)",
                    (memory_id, payload["content"], _utc_now()),
                )
                db.execute(
                    "INSERT INTO memories_fts (content, memory_id) VALUES (?, ?)",
                    (payload["content"], memory_id),
                )
                return {"id": action_id, "status": "approved", "memory_id": memory_id}
            if row["kind"] == "create_note":
                filename = Path(payload["filename"]).name
                if filename != payload["filename"] or not filename.endswith(".md"):
                    raise ValueError("Invalid managed note path.")
                path = self.settings.notes_dir / filename
                try:
                    with path.open("x", encoding="utf-8", newline="\n") as note:
                        note.write(payload["content"])
                        note.write("\n")
                except FileExistsError as error:
                    raise ValueError("A note with that name already exists; ask the agent to prepare another.") from error
                return {"id": action_id, "status": "approved", "path": str(path)}
            raise ValueError("Unknown action type.")
