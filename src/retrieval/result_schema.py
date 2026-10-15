
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievalResult:
    rank: int
    score: float
    chunk_id: str
    source_type: str
    relative_path: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "chunk_id": self.chunk_id,
            "source_type": self.source_type,
            "relative_path": self.relative_path,
            "content": self.content,
            "metadata": self.metadata,
        }
