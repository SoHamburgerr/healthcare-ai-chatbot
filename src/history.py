"""Persistent chat history storage and transcript export helpers."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


class ChatHistoryManager:
    """Manages saving, loading, listing, and exporting conversation sessions."""

    def __init__(self, storage_dir: str | Path = "chat_history") -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def create_session_id() -> str:
        """Generate a timestamp-based unique session identifier."""
        return datetime.now().strftime("session_%Y%m%d_%H%M%S")

    @staticmethod
    def _sanitize_session_id(session_id: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id.strip())
        return cleaned or "default_session"

    def _session_path(self, session_id: str) -> Path:
        safe_id = self._sanitize_session_id(session_id)
        return self.storage_dir / f"{safe_id}.json"

    def save_session(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        language: str = "English",
        model: str = "gpt-4o-mini",
    ) -> Path:
        """Persist a chat session as JSON on disk."""
        now_iso = datetime.now().isoformat(timespec="seconds")
        path = self._session_path(session_id)

        title = "New Healthcare Consultation"
        for msg in messages:
            if msg.get("role") == "user" and msg.get("content"):
                snippet = msg["content"].strip().splitlines()[0]
                title = (snippet[:48] + "...") if len(snippet) > 48 else snippet
                break

        payload = {
            "session_id": self._sanitize_session_id(session_id),
            "title": title,
            "updated_at": now_iso,
            "language": language,
            "model": model,
            "messages": messages,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        """Load a saved session dictionary by ID, or return None if missing."""
        path = self._session_path(session_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def delete_session(self, session_id: str) -> bool:
        """Delete a saved session file if it exists."""
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_sessions(self) -> list[dict[str, Any]]:
        """List saved sessions sorted from newest to oldest."""
        sessions: list[dict[str, Any]] = []
        for file_path in self.storage_dir.glob("*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                sessions.append(
                    {
                        "session_id": data.get("session_id", file_path.stem),
                        "title": data.get("title", file_path.stem),
                        "updated_at": data.get("updated_at", ""),
                        "language": data.get("language", "English"),
                        "message_count": len(data.get("messages", [])),
                    }
                )
            except (json.JSONDecodeError, OSError):
                continue

        sessions.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
        return sessions

    @staticmethod
    def export_as_text(
        messages: list[dict[str, Any]],
        session_id: str,
        language: str = "English",
    ) -> str:
        """Format conversation messages as a plain-text transcript."""
        lines = [
            "MedAssist AI - Healthcare Chatbot Transcript",
            f"Session ID : {session_id}",
            f"Language   : {language}",
            f"Exported At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            "",
        ]
        for msg in messages:
            role = "Patient / User" if msg.get("role") == "user" else "MedAssist AI"
            timestamp = msg.get("timestamp", "")
            header = f"[{timestamp}] {role}:" if timestamp else f"{role}:"
            lines.append(header)
            lines.append(msg.get("content", "").strip())
            lines.append("-" * 60)
        return "\n".join(lines)

    @staticmethod
    def export_as_markdown(
        messages: list[dict[str, Any]],
        session_id: str,
        language: str = "English",
    ) -> str:
        """Format conversation messages as a Markdown transcript."""
        lines = [
            "# MedAssist AI - Healthcare Consultation Transcript",
            "",
            f"- **Session ID:** `{session_id}`",
            f"- **Language:** {language}",
            f"- **Exported At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
        ]
        for msg in messages:
            role = "User" if msg.get("role") == "user" else "MedAssist AI"
            timestamp = msg.get("timestamp", "")
            stamp = f" *({timestamp})*" if timestamp else ""
            lines.append(f"### {role}{stamp}")
            lines.append("")
            lines.append(msg.get("content", "").strip())
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def export_as_json(
        messages: list[dict[str, Any]],
        session_id: str,
        language: str = "English",
    ) -> str:
        """Format conversation messages as pretty-printed JSON."""
        payload = {
            "session_id": session_id,
            "language": language,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "messages": messages,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)
