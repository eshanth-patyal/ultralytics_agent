from __future__ import annotations

from agent.messages import history_text, history_to_messages, text_from_content
from agent.models import RagAgent


NODE_STATUS_LABELS = {
    "router": "Choosing documentation or code",
    "docs": "Searching documentation and YAML",
    "code": "Searching code",
    "verify": "Checking citations",
    "research": "Searching again",
    "compiler": "Writing the answer",
}


def stream_answer(agent: RagAgent, history: list[dict]):
    """Yield ('status', text) while the graph runs, then ('token', text) for the compiler."""
    agent.log.reset()
    question, earlier = history_text(history_to_messages(history))
    state = {
        "question": question,
        "history": earlier,
        "route": "",
        "draft": "",
        "evidence": "",
        "evidence_chunks": [],
        "feedback": "",
        "verdict": "",
        "retries": 0,
        "top_k": agent.settings.top_k,
    }
    yield "status", "Choosing documentation or code..."
    saw_token = False
    compiled = ""

    for mode, chunk in agent.graph.stream(
        state,
        stream_mode=["updates", "messages"],
        config={"recursion_limit": 40},
    ):
        if mode == "updates":
            for node_name in chunk:
                if node_name == "compiler":
                    compiled = (chunk[node_name] or {}).get("draft") or compiled
                elif node_name in NODE_STATUS_LABELS and node_name != "router":
                    yield "status", NODE_STATUS_LABELS[node_name] + "..."
            continue

        message, metadata = chunk
        if (metadata or {}).get("langgraph_node") != "compiler":
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = text_from_content(getattr(message, "content", ""))
        if text:
            saw_token = True
            yield "token", text

    if not saw_token and compiled:
        yield "token", compiled
