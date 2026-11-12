from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agent.settings import CHATS_DIR


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _path(chat_id: str) -> Path:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    return CHATS_DIR / f"{chat_id}.json"


def list_chats() -> list[dict]:
    if not CHATS_DIR.exists():
        return []
    chats = []
    for path in CHATS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        chats.append(
            {
                "id": data.get("id", path.stem),
                "title": data.get("title") or "Untitled",
                "updated_at": data.get("updated_at") or "",
            }
        )
    chats.sort(key=lambda item: item["updated_at"], reverse=True)
    return chats


def load_chat(chat_id: str) -> dict | None:
    path = _path(chat_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_chat(chat: dict) -> dict:
    chat = dict(chat)
    chat.setdefault("id", uuid4().hex)
    chat.setdefault("created_at", _now())
    chat["updated_at"] = _now()
    if not chat.get("title"):
        chat["title"] = _title_from_messages(chat.get("messages") or [])
    _path(chat["id"]).write_text(
        json.dumps(chat, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return chat


def delete_chat(chat_id: str) -> None:
    path = _path(chat_id)
    if path.is_file():
        path.unlink()


def new_chat() -> dict:
    return {
        "id": uuid4().hex,
        "title": "New chat",
        "created_at": _now(),
        "updated_at": _now(),
        "messages": [],
    }


def _title_from_messages(messages: list[dict]) -> str:
    for message in messages:
        if message.get("role") == "user" and message.get("content"):
            title = " ".join(message["content"].split())
            return title[:60]
    return "New chat"
