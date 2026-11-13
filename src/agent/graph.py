from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from typing import Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from agent.read_source import read_source_at_line as fetch_source_lines
from agent.search import SourceSearch
from agent.settings import PROJECT_ROOT, AgentSettings


load_dotenv(PROJECT_ROOT / ".env")
# Avoid noisy LangSmith upload errors when no valid tracing project is configured.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

SYSTEM_PROMPT = """You answer questions about the Ultralytics library.

Search before you answer a technical question. Each search tool takes a method:
- dense: similar wording and concepts
- bm25: exact names, such as functions, classes, arguments, and config keys
- hybrid: both, combined with equal weight

Use bm25 when the question names a specific identifier. Use dense for conceptual questions. Use hybrid when you are unsure. Call more than one source when a question needs both usage and implementation.

When a chunk gives a file and line and you need the exact text, call read_source_at_line.
Base the answer on the retrieved text. Cite the file path and line range for each concrete claim.
If the results do not support an answer, say what you could not find.
Keep the reply direct and practical.
"""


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


def build_agent(settings: AgentSettings) -> RagAgent:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Put it in ultralytics_agent/.env."
        )

    searches = {
        source.key: SourceSearch(
            source,
            top_k=settings.top_k,
            dense_weight=settings.hybrid_dense_weight,
            bm25_weight=settings.hybrid_bm25_weight,
        )
        for source in settings.sources
    }
    log = RunLog()

    def _run(key: str, query: str, method: str) -> str:
        try:
            text, hits = searches[key].search(query, method=method)
        except Exception as exc:
            log.calls.append(
                {"source": key, "query": query, "method": method, "hits": [], "error": str(exc)}
            )
            return f"Search failed: {exc}"
        log.calls.append({"source": key, "query": query, "method": method, "hits": hits})
        return text

    @tool
    def search_documentation(
        query: str,
        method: Literal["dense", "bm25", "hybrid"],
    ) -> str:
        """Search Ultralytics markdown documentation."""
        return _run("documentation", query, method)

    @tool
    def search_code(
        query: str,
        method: Literal["dense", "bm25", "hybrid"],
    ) -> str:
        """Search Ultralytics Python source chunks."""
        return _run("code", query, method)

    @tool
    def search_yaml(
        query: str,
        method: Literal["dense", "bm25", "hybrid"],
    ) -> str:
        """Search Ultralytics YAML configs and model definitions."""
        return _run("yaml", query, method)

    @tool
    def read_source_at_line(
        relative_path: str,
        line: int,
        end_line: Optional[int] = None,
    ) -> str:
        """Read the Ultralytics file at a line, or from line through end_line."""
        try:
            return fetch_source_lines(
                settings.repo_root,
                relative_path,
                line,
                end_line=end_line,
            )
        except Exception as exc:
            return f"Could not read {relative_path}:{line}: {exc}"

    model = ChatOpenAI(model=settings.chat_model, temperature=0, streaming=True)
    graph = create_react_agent(
        model,
        [search_documentation, search_code, search_yaml, read_source_at_line],
        prompt=SYSTEM_PROMPT,
    )
    return RagAgent(settings=settings, graph=graph, log=log, searches=searches)


def history_to_messages(history: list[dict]):
    messages = []
    for item in history:
        content = item.get("content") or ""
        if item["role"] == "user":
            messages.append(HumanMessage(content=content))
        elif item["role"] == "assistant" and content:
            messages.append(AIMessage(content=content))
    return messages


def _text_from_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        return "".join(parts)
    return ""


def stream_answer(agent: RagAgent, history: list[dict]):
    """Yield ('status', text) while tools run, then ('token', text) for the reply."""
    agent.log.reset()
    announced = set()
    messages = history_to_messages(history)

    for message, metadata in agent.graph.stream(
        {"messages": messages},
        stream_mode="messages",
        config={"recursion_limit": 12},
    ):
        node = (metadata or {}).get("langgraph_node", "")
        if node != "agent":
            continue

        for call in getattr(message, "tool_call_chunks", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name and name not in announced:
                announced.add(name)
                yield "status", f"Using {name.replace('_', ' ')}..."

        if getattr(message, "tool_calls", None):
            continue

        text = _text_from_content(getattr(message, "content", ""))
        if text:
            yield "token", text
