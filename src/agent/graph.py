from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent

from agent.models import CheckDecision, GraphState, RagAgent, RouteDecision, RunLog
from agent.nodes import make_graph_nodes
from agent.prompts import SEARCH_GUIDE
from agent.search import SourceSearch
from agent.settings import PROJECT_ROOT, AgentSettings
from agent.tools import create_retrieval_tools

load_dotenv(PROJECT_ROOT / ".env")
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"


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

    quiet = ChatOpenAI(model=settings.chat_model, temperature=0)
    writer = ChatOpenAI(model=settings.chat_model, temperature=0, streaming=True)
    router_model = quiet.with_structured_output(RouteDecision)
    checker_model = quiet.with_structured_output(CheckDecision)

    def make_specialist(kind: str, top_k: int):
        search_documentation, search_yaml, search_code, read_source_at_line = create_retrieval_tools(
            settings,
            searches,
            log,
            top_k,
        )
        if kind == "docs":
            return create_react_agent(
                quiet,
                [search_documentation, search_yaml, read_source_at_line],
                prompt=(
                    "You retrieve Ultralytics documentation and YAML configuration.\n"
                    + SEARCH_GUIDE
                ),
            )
        return create_react_agent(
            quiet,
            [search_code, read_source_at_line],
            prompt=(
                "You retrieve Ultralytics Python code and can open a file at a line.\n"
                + SEARCH_GUIDE
            ),
        )

    nodes = make_graph_nodes(
        settings,
        log,
        searches,
        make_specialist,
        router_model,
        checker_model,
        writer,
        quiet,
    )

    graph = StateGraph(GraphState)
    graph.add_node("router", nodes["router"])
    graph.add_node("docs", nodes["docs"])
    graph.add_node("code", nodes["code"])
    graph.add_node("verify", nodes["verify"])
    graph.add_node("research", nodes["research"])
    graph.add_node("compiler", nodes["compiler"])
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        nodes["after_router"],
        {"docs": "docs", "code": "code"},
    )
    graph.add_conditional_edges(
        "docs",
        nodes["after_docs"],
        {"code": "code", "verify": "verify"},
    )
    graph.add_edge("code", "verify")
    graph.add_conditional_edges(
        "verify",
        nodes["after_verify"],
        {"compiler": "compiler", "research": "research"},
    )
    graph.add_edge("research", "verify")
    graph.add_edge("compiler", END)
    return RagAgent(
        settings=settings,
        graph=graph.compile(),
        log=log,
        searches=searches,
    )


# Public API used by streamlit_app.py
from agent.streaming import stream_answer  # noqa: E402

__all__ = ["build_agent", "stream_answer", "RagAgent"]
