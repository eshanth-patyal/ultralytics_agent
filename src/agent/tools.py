from __future__ import annotations

from typing import Literal, Optional

from langchain_core.tools import tool

from agent.models import RunLog
from agent.read_source import read_source_at_line as fetch_source_lines
from agent.search import SourceSearch
from agent.settings import AgentSettings


def create_retrieval_tools(
    settings: AgentSettings,
    searches: dict[str, SourceSearch],
    log: RunLog,
    top_k: int,
):
    """Tools for one specialist call. top_k is the value from that graph state."""

    def _run(key: str, query: str, method: str) -> str:
        try:
            text, hits, blocks = searches[key].search(
                query,
                method=method,
                top_k=top_k,
            )
        except Exception as exc:
            log.calls.append(
                {
                    "source": key,
                    "query": query,
                    "method": method,
                    "hits": [],
                    "text": "",
                    "blocks": [],
                    "error": str(exc),
                }
            )
            return f"Search failed: {exc}"
        log.calls.append(
            {
                "source": key,
                "query": query,
                "method": method,
                "hits": hits,
                "text": text,
                "blocks": blocks,
                "top_k": top_k,
            }
        )
        return text

    @tool
    def search_documentation(query: str, method: Literal["dense", "bm25", "hybrid"]) -> str:
        """Search Ultralytics markdown documentation."""
        return _run("documentation", query, method)

    @tool
    def search_yaml(query: str, method: Literal["dense", "bm25", "hybrid"]) -> str:
        """Search Ultralytics YAML configs and model definitions."""
        return _run("yaml", query, method)

    @tool
    def search_code(query: str, method: Literal["dense", "bm25", "hybrid"]) -> str:
        """Search Ultralytics Python source chunks."""
        return _run("code", query, method)

    @tool
    def read_source_at_line(
        relative_path: str,
        line: int,
        end_line: Optional[int] = None,
    ) -> str:
        """Read the Ultralytics file at a line, or from line through end_line."""
        try:
            text = fetch_source_lines(
                settings.repo_root,
                relative_path,
                line,
                end_line=end_line,
            )
        except Exception as exc:
            text = f"Could not read {relative_path}:{line}: {exc}"
        log.calls.append(
            {
                "source": "file",
                "query": f"{relative_path}:{line}",
                "method": "read",
                "hits": [
                    {
                        "source": "file",
                        "method": "read",
                        "path": relative_path,
                        "score": 0,
                        "preview": text[:280],
                    }
                ],
                "text": text,
                "blocks": [text],
            }
        )
        return text

    return [
        search_documentation,
        search_yaml,
        search_code,
        read_source_at_line,
    ]
