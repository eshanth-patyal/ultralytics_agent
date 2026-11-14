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
    bm25_index: Path


@dataclass
class AgentSettings:
    chat_model: str
    top_k: int
    max_retries: int
    top_k_step: int
    max_top_k: int
    hybrid_dense_weight: float
    hybrid_bm25_weight: float
    repo_root: Path
    sources: list[SourceSettings]

    def signature(self) -> str:
        parts = [
            self.chat_model,
            str(self.top_k),
            str(self.max_retries),
            str(self.top_k_step),
            str(self.max_top_k),
            str(self.hybrid_dense_weight),
            str(self.hybrid_bm25_weight),
            str(self.repo_root),
        ]
        for source in self.sources:
            parts.append(
                f"{source.key}|{source.persist_directory}|{source.collection_name}|{source.bm25_index}"
            )
        return "||".join(parts)


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_settings(path: Path = DEFAULT_CONFIG_PATH) -> AgentSettings:
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    sources = []
    for key, item in raw["sources"].items():
        sources.append(
            SourceSettings(
                key=key,
                label=item.get("label", key),
                persist_directory=_resolve(item["persist_directory"]),
                collection_name=item["collection_name"],
                bm25_index=_resolve(item["bm25_index"]),
            )
        )

    return AgentSettings(
        chat_model=raw.get("chat_model", "gpt-4o-mini"),
        top_k=int(raw.get("top_k", 5)),
        max_retries=int(raw.get("max_retries", 2)),
        top_k_step=int(raw.get("top_k_step", 3)),
        max_top_k=int(raw.get("max_top_k", 12)),
        hybrid_dense_weight=float(raw.get("hybrid_dense_weight", 0.5)),
        hybrid_bm25_weight=float(raw.get("hybrid_bm25_weight", 0.5)),
        repo_root=_resolve(raw.get("repo_root", "/home/eshanth/ultralytics_bot/ultralytics-8.4.7")),
        sources=sources,
    )
