from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agent.search import SourceSearch
from agent.settings import AgentSettings


class GraphState(TypedDict, total=False):
    question: str
    history: str
    route: str
    draft: str
    evidence: str
    evidence_chunks: list[str]
    feedback: str
    verdict: str
    retries: int
    top_k: int


class RouteDecision(BaseModel):
    route: Literal["docs", "code", "both"] = Field(
        description="docs covers markdown and YAML. code covers the Python repo. both when the question needs usage and implementation."
    )


class CheckDecision(BaseModel):
    passed: bool = Field(description="True only when the draft's claims are supported by the retrieved evidence.")
    feedback: str = Field(description="What is missing or unsupported, and what to search for next.")


@dataclass
class RunLog:
    calls: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.calls.clear()


@dataclass
class RagAgent:
    settings: AgentSettings
    graph: object
    log: RunLog
    searches: dict[str, SourceSearch]
