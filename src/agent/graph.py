from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from agent.search import SourceSearch
from agent.settings import PROJECT_ROOT, AgentSettings


load_dotenv(PROJECT_ROOT / ".env")
# Avoid noisy LangSmith upload errors when no valid tracing project is configured.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

SYSTEM_PROMPT = """You answer questions about the Ultralytics library.

Search before you answer a technical question. You have three tools:
- search_documentation for usage, concepts, and guides
- search_code for Python implementations, classes, and functions
- search_yaml for default config and model YAML

Call more than one tool when a question needs both usage and implementation.
Base the answer on the retrieved chunks. Cite the file path (and line range when present) for each concrete claim.
If the chunks do not support an answer, say what you could not find.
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
        source.key: SourceSearch(source, top_k=settings.top_k)
        for source in settings.sources
    }
    log = RunLog()

    def _run(key: str, query: str) -> str:
        try:
            text, hits = searches[key].search(query)
        except Exception as exc:
            log.calls.append({"source": key, "query": query, "hits": [], "error": str(exc)})
            return f"Search failed: {exc}"
        log.calls.append({"source": key, "query": query, "hits": hits})
        return text

    @tool
    def search_documentation(query: str) -> str:
        """Search Ultralytics markdown documentation."""
        return _run("documentation", query)

    @tool
    def search_code(query: str) -> str:
        """Search Ultralytics Python source chunks."""
        return _run("code", query)

    @tool
    def search_yaml(query: str) -> str:
        """Search Ultralytics YAML configs and model definitions."""
        return _run("yaml", query)

    model = ChatOpenAI(model=settings.chat_model, temperature=0, streaming=True)
    graph = create_react_agent(
        model,
        [search_documentation, search_code, search_yaml],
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
