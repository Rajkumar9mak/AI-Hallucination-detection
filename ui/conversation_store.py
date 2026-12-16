"""
SQLite-backed conversation persistence for ClaimGuard AI.

Stores chat conversations and messages with metadata,
enabling history restoration across application restarts.
"""

import json
import sqlite3
import logging
import uuid
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from typing import Optional

from config.settings import DB_FILE_PATH

logger = logging.getLogger(__name__)

DB_PATH = DB_FILE_PATH
SCHEMA_VERSION = 2

# ---------------------------------------------------------------------------
# Schema & Safe Migrations
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New Chat',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    metadata_json   TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents_metadata (
    document_name   TEXT PRIMARY KEY,
    content_hash    TEXT,
    size_bytes      INTEGER DEFAULT 0,
    chunk_count     INTEGER DEFAULT 0,
    chunk_size      INTEGER DEFAULT 512,
    chunk_overlap   INTEGER DEFAULT 50,
    status          TEXT NOT NULL DEFAULT 'indexed',
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);
CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);
"""


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class ConversationStore:
    """Thread-safe SQLite conversation & document metadata store with WAL and busy timeout."""

    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = Path(db_path) if db_path else DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    # -- helpers -------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA)
            current_ver = conn.execute("PRAGMA user_version").fetchone()[0]
            if current_ver < SCHEMA_VERSION:
                # Non-destructive schema bump preserving all existing conversations and messages
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    @staticmethod
    def _new_id() -> str:
        return uuid.uuid4().hex[:16]

    # -- conversations -------------------------------------------------------

    def create_conversation(self, title: str = "New Chat") -> str:
        """Create a new conversation and return its ID."""
        conv_id = self._new_id()
        now = self._now_iso()
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (conv_id, title, now, now),
            )
            conn.commit()
        finally:
            conn.close()
        logger.debug("Created conversation %s: %s", conv_id, title)
        return conv_id

    def get_conversations(self) -> list[dict]:
        """Return all conversations ordered by most recently updated."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_conversation(self, conv_id: str) -> Optional[dict]:
        """Return a single conversation by ID, or None."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def rename_conversation(self, conv_id: str, new_title: str) -> None:
        """Update the title of a conversation."""
        conn = self._connect()
        try:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, self._now_iso(), conv_id),
            )
            conn.commit()
        finally:
            conn.close()

    def delete_conversation(self, conv_id: str) -> None:
        """Delete a conversation and all its messages."""
        conn = self._connect()
        try:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            conn.commit()
        finally:
            conn.close()
        logger.debug("Deleted conversation %s", conv_id)

    def count_conversations(self) -> int:
        """Return total number of conversations."""
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM conversations").fetchone()
            return row["cnt"]
        finally:
            conn.close()

    def auto_title(self, conv_id: str) -> str:
        """
        Set the conversation title from the first user message.

        Truncates to 50 characters with ellipsis if needed.
        Returns the generated title.
        """
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT content FROM messages WHERE conversation_id = ? AND role = 'user' "
                "ORDER BY created_at ASC LIMIT 1",
                (conv_id,),
            ).fetchone()
            if not row:
                return "New Chat"
            text = row["content"].strip()
            title = text[:50] + ("..." if len(text) > 50 else "")
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, self._now_iso(), conv_id),
            )
            conn.commit()
            return title
        finally:
            conn.close()

    def get_conversations_grouped(self) -> dict[str, list[dict]]:
        """
        Return conversations grouped by date category.

        Groups: 'Today', 'Yesterday', 'Previous'.
        Each value is a list of conversation dicts ordered by updated_at DESC.
        """
        convs = self.get_conversations()
        today = date.today()
        yesterday = today - timedelta(days=1)

        groups: dict[str, list[dict]] = {
            "Today": [],
            "Yesterday": [],
            "Previous": [],
        }

        for c in convs:
            try:
                updated = datetime.fromisoformat(c["updated_at"].rstrip("Z")).date()
            except (ValueError, TypeError):
                updated = today

            if updated == today:
                groups["Today"].append(c)
            elif updated == yesterday:
                groups["Yesterday"].append(c)
            else:
                groups["Previous"].append(c)

        return groups

    # -- messages ------------------------------------------------------------

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Add a message to a conversation and return the message ID.

        Args:
            conversation_id: Parent conversation ID.
            role: One of 'user', 'assistant', 'system'.
            content: Message text content.
            metadata: Optional dict (stored as JSON) — e.g. pipeline result.
        """
        msg_id = self._new_id()
        now = self._now_iso()
        meta_json = json.dumps(metadata, default=str) if metadata else None

        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (msg_id, conversation_id, role, content, meta_json, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            conn.commit()
        finally:
            conn.close()
        return msg_id

    def get_messages(self, conversation_id: str) -> list[dict]:
        """Return all messages for a conversation, ordered by creation time."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT id, conversation_id, role, content, metadata_json, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            result = []
            for r in rows:
                msg = dict(r)
                if msg["metadata_json"]:
                    try:
                        msg["metadata"] = json.loads(msg["metadata_json"])
                    except json.JSONDecodeError:
                        msg["metadata"] = None
                else:
                    msg["metadata"] = None
                del msg["metadata_json"]
                result.append(msg)
            return result
        finally:
            conn.close()

    def count_messages(self, conversation_id: Optional[str] = None) -> int:
        """Count messages, optionally filtered by conversation."""
        conn = self._connect()
        try:
            if conversation_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM messages").fetchone()
            return row["cnt"]
        finally:
            conn.close()

    # -- aggregation helpers -------------------------------------------------

    def aggregate_claim_stats(self) -> dict:
        """
        Aggregate claim verification & risk stats across all stored assistant analyses.

        Preserves existing keys (`total_claims_verified`, `supported`, `contradicted`,
        `insufficient`) and adds Phase 7 overview fields (`total_analyses`,
        `partially_supported`, `not_verifiable`, `unverified_error`,
        `high_risk_claims`, `avg_evidence_coverage`).
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT metadata_json FROM messages WHERE role = 'assistant' AND metadata_json IS NOT NULL"
            ).fetchall()
        finally:
            conn.close()

        total_analyses = 0
        total = supported = contradicted = insufficient = 0
        partial = not_verifiable = unverified_err = high_risk = 0
        cov_values: list[float] = []

        for r in rows:
            try:
                meta = json.loads(r["metadata_json"])
                total_analyses += 1
                eff_verif = meta.get("final_verification") or meta.get("verification", {})
                summary = eff_verif.get("summary", {})
                total += summary.get("total_claims", 0)
                supported += summary.get("supported", 0)
                contradicted += summary.get("contradicted", 0)
                insufficient += summary.get("insufficient", 0)
                partial += summary.get("partially_supported", 0)
                not_verifiable += summary.get("not_verifiable", 0)
                unverified_err += summary.get("unverified_error", 0)

                for v in eff_verif.get("verdicts", []):
                    cov = v.get("evidence_coverage")
                    if isinstance(cov, (int, float)):
                        cov_values.append(float(cov))

                risk_reports = (meta.get("risk_assessment") or {}).get("claim_reports", [])
                for cr in risk_reports:
                    if cr.get("risk_category") in ("HIGH", "CRITICAL"):
                        high_risk += 1
            except (json.JSONDecodeError, TypeError, AttributeError):
                continue

        avg_cov = round(sum(cov_values) / len(cov_values), 4) if cov_values else None
        return {
            "total_analyses": total_analyses,
            "total_claims_verified": total,
            "supported": supported,
            "contradicted": contradicted,
            "partially_supported": partial,
            "insufficient": insufficient,
            "not_verifiable": not_verifiable,
            "unverified_error": unverified_err,
            "high_risk_claims": high_risk,
            "avg_evidence_coverage": avg_cov,
        }

    def get_recent_analyses(self, limit: int = 15) -> list[dict]:
        """
        Return recent persisted assistant analyses joined with conversation metadata.
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT m.id AS message_id, m.conversation_id, m.content, m.metadata_json, m.created_at,
                       c.title AS conversation_title
                FROM messages m
                JOIN conversations c ON m.conversation_id = c.id
                WHERE m.role = 'assistant' AND m.metadata_json IS NOT NULL
                ORDER BY m.created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        finally:
            conn.close()

        analyses: list[dict] = []
        for r in rows:
            try:
                meta = json.loads(r["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            eff_verif = meta.get("final_verification") or meta.get("verification", {})
            overall = (eff_verif.get("overall_assessment") or {}).get("label", eff_verif.get("verification_status", "N/A"))
            risk_cat = ((meta.get("risk_assessment") or {}).get("answer_risk") or {}).get("risk_category", "N/A")
            sources = sorted({
                ev.get("source_name", "Unknown")
                for ev in (meta.get("evidence_pool") or (meta.get("retrieval") or {}).get("evidence", []))
                if isinstance(ev, dict) and ev.get("source_name")
            })
            analyses.append({
                "message_id": r["message_id"],
                "conversation_id": r["conversation_id"],
                "conversation_title": r["conversation_title"],
                "query": meta.get("query") or r["conversation_title"],
                "created_at": r["created_at"],
                "verification_status": overall,
                "risk_category": risk_cat,
                "sources": sources,
                "metadata": meta,
            })
        return analyses

    # -- document lifecycle & persistence reliability ------------------------

    def upsert_document_metadata(
        self,
        document_name: str,
        content_hash: Optional[str] = None,
        size_bytes: int = 0,
        chunk_count: int = 0,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        status: str = "indexed",
    ) -> None:
        """Record or update document indexing metadata transactionally."""
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO documents_metadata
                        (document_name, content_hash, size_bytes, chunk_count, chunk_size, chunk_overlap, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(document_name) DO UPDATE SET
                        content_hash = excluded.content_hash,
                        size_bytes = excluded.size_bytes,
                        chunk_count = excluded.chunk_count,
                        chunk_size = excluded.chunk_size,
                        chunk_overlap = excluded.chunk_overlap,
                        status = excluded.status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(document_name),
                        content_hash,
                        int(size_bytes),
                        int(chunk_count),
                        int(chunk_size),
                        int(chunk_overlap),
                        str(status),
                        self._now_iso(),
                    ),
                )
        finally:
            conn.close()

    def delete_document_metadata(self, document_name: str) -> None:
        """Remove a document metadata entry transactionally."""
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "DELETE FROM documents_metadata WHERE document_name = ?",
                    (str(document_name),),
                )
        finally:
            conn.close()

    def clear_document_metadata(self) -> None:
        """Remove all document metadata rows when knowledge base is cleared."""
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM documents_metadata")
        finally:
            conn.close()

    def list_document_metadata(self) -> list[dict]:
        """Return persisted document metadata records ordered by name."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT document_name, content_hash, size_bytes, chunk_count, chunk_size, chunk_overlap, status, updated_at "
                "FROM documents_metadata ORDER BY document_name ASC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def backup_database(self, target_path: Path) -> Path:
        """Create an atomic online SQLite backup copy at ``target_path``."""
        dest = Path(target_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src_conn = self._connect()
        dst_conn = sqlite3.connect(str(dest), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
            src_conn.close()
        return dest

    def health_check(self) -> dict:
        """Run SQLite PRAGMA integrity check and schema version inspection."""
        conn = self._connect()
        try:
            res = conn.execute("PRAGMA integrity_check(1)").fetchone()[0]
            ver = conn.execute("PRAGMA user_version").fetchone()[0]
            conv_cnt = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            msg_cnt = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            doc_cnt = conn.execute("SELECT COUNT(*) FROM documents_metadata").fetchone()[0]
            return {
                "status": "healthy" if str(res).lower() == "ok" else "degraded",
                "integrity_check": str(res),
                "schema_version": int(ver),
                "db_path": str(self._db_path),
                "conversations": int(conv_cnt),
                "messages": int(msg_cnt),
                "tracked_documents": int(doc_cnt),
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc), "db_path": str(self._db_path)}
        finally:
            conn.close()
