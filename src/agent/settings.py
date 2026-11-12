from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


PROJECT_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics_agent")
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "agent.yaml"
CHATS_DIR = PROJECT_ROOT / "data" / "chats"


@dataclass
class SourceSettings:
    key: str
    label: str
    persist_directory: Path
    collection_name: str


@dataclass
class AgentSettings:
    chat_model: str
    top_k: int
    sources: list[SourceSettings]

    def signature(self) -> str:
        parts = [self.chat_model, str(self.top_k)]
        for source in self.sources:
            parts.append(
                f"{source.key}|{source.persist_directory}|{source.collection_name}"
            )
        return "||".join(parts)


def load_settings(path: Path = DEFAULT_CONFIG_PATH) -> AgentSettings:
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    sources = []
    for key, item in raw["sources"].items():
        directory = Path(item["persist_directory"])
        if not directory.is_absolute():
            directory = PROJECT_ROOT / directory
        sources.append(
            SourceSettings(
                key=key,
                label=item.get("label", key),
                persist_directory=directory,
                collection_name=item["collection_name"],
            )
        )

    return AgentSettings(
        chat_model=raw.get("chat_model", "gpt-4o-mini"),
        top_k=int(raw.get("top_k", 5)),
        sources=sources,
    )
