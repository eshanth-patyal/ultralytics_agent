from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.messages import fit_chunks, last_ai_text, text_from_content
from agent.models import GraphState, RunLog
from agent.prompts import RESEARCH_GUIDE
from agent.search import SourceSearch
from agent.settings import AgentSettings


def make_graph_nodes(
    settings: AgentSettings,
    log: RunLog,
    searches: dict[str, SourceSearch],
    make_specialist,
    router_model,
    checker_model,
    writer,
    rewriter,
):
    def _task(state: GraphState) -> str:
        parts = []
        if state.get("history"):
            parts.append("Earlier conversation:\n" + state["history"])
        parts.append("Question:\n" + state["question"])
        parts.append(f"Return up to {state.get('top_k', settings.top_k)} chunks per search.")
        return "\n\n".join(parts)

    def _chunks_from_calls(start: int) -> list[str]:
        blocks = []
        for call in log.calls[start:]:
            blocks.extend(call.get("blocks") or [])
        return blocks

    def _run_specialist(kind: str, state: GraphState) -> tuple[str, str, list[str]]:
        top_k = int(state.get("top_k") or settings.top_k)
        agent = make_specialist(kind, top_k)
        start = len(log.calls)
        result = agent.invoke(
            {"messages": [HumanMessage(content=_task(state))]},
            config={"recursion_limit": 8},
        )
        blocks = _chunks_from_calls(start)
        return last_ai_text(result["messages"]), "\n\n".join(blocks), blocks

    def router(state: GraphState) -> dict:
        prompt = _task(state) + (
            "\n\nChoose docs for documentation and YAML, code for the Python implementation, "
            "or both when the question needs both."
        )
        try:
            decision = router_model.invoke([
                SystemMessage(content="You route Ultralytics questions. Reply with the route only."),
                HumanMessage(content=prompt),
            ])
            route = decision.route
        except Exception:
            route = "both"
        if route not in {"docs", "code", "both"}:
            route = "both"
        return {
            "route": route,
            "feedback": "",
            "draft": "",
            "evidence": "",
            "evidence_chunks": [],
        }

    def docs(state: GraphState) -> dict:
        draft, evidence, blocks = _run_specialist("docs", state)
        return {"draft": draft, "evidence": evidence, "evidence_chunks": blocks}

    def code(state: GraphState) -> dict:
        draft, evidence, blocks = _run_specialist("code", state)
        if state.get("route") == "both" and state.get("draft"):
            draft = state["draft"] + "\n\n" + draft
            blocks = list(state.get("evidence_chunks") or []) + blocks
            evidence = "\n\n".join(blocks)
        return {"draft": draft, "evidence": evidence, "evidence_chunks": blocks}

    def verify(state: GraphState) -> dict:
        prompt = (
            f"Question:\n{state['question']}\n\n"
            f"Draft:\n{state.get('draft') or ''}\n\n"
            f"Retrieved evidence:\n{state.get('evidence') or ''}\n\n"
            "Pass only if the draft answers the question and its citations are present in the evidence. "
            "Fail if a claim has no supporting chunk, or the chunk does not say that."
        )
        try:
            decision = checker_model.invoke([
                SystemMessage(content="You check citations. Be strict and brief."),
                HumanMessage(content=prompt),
            ])
            passed = bool(decision.passed)
            feedback = decision.feedback or ""
        except Exception as exc:
            passed = False
            feedback = f"Verifier failed to parse a decision: {exc}"

        retries = int(state.get("retries") or 0)
        top_k = int(state.get("top_k") or settings.top_k)
        if passed:
            return {"verdict": "pass", "feedback": feedback, "retries": retries, "top_k": top_k}

        retries += 1
        top_k = min(top_k + settings.top_k_step, settings.max_top_k)
        return {"verdict": "fail", "feedback": feedback, "retries": retries, "top_k": top_k}

    def research(state: GraphState) -> dict:
        """One direct search pass for the original route. No tool-calling loop."""
        top_k = int(state.get("top_k") or settings.top_k)
        route = state.get("route") or "both"
        query = state["question"]
        if state.get("feedback"):
            query = f"{state['question']}\n{state['feedback']}"

        keys = _source_keys(route)
        blocks = list(state.get("evidence_chunks") or [])
        seen = set(blocks)
        for key in keys:
            try:
                text, hits, new_blocks = searches[key].search(
                    query,
                    method="hybrid",
                    top_k=top_k,
                )
            except Exception as exc:
                log.calls.append(
                    {
                        "source": key,
                        "query": query,
                        "method": "hybrid",
                        "hits": [],
                        "text": "",
                        "blocks": [],
                        "error": str(exc),
                        "top_k": top_k,
                    }
                )
                continue
            fresh = [block for block in new_blocks if block not in seen]
            seen.update(fresh)
            blocks.extend(fresh)
            log.calls.append(
                {
                    "source": key,
                    "query": query,
                    "method": "hybrid",
                    "hits": hits,
                    "text": text,
                    "blocks": fresh,
                    "top_k": top_k,
                }
            )

        new_evidence = "\n\n".join(blocks)
        result = rewriter.invoke([
            SystemMessage(content=RESEARCH_GUIDE),
            HumanMessage(content=(
                f"Question:\n{state['question']}\n\n"
                f"Verifier feedback:\n{state.get('feedback') or ''}\n\n"
                f"Previous draft:\n{state.get('draft') or ''}\n\n"
                f"Chunks:\n{fit_chunks(blocks)}"
            )),
        ])
        return {
            "draft": text_from_content(result.content),
            "evidence": new_evidence,
            "evidence_chunks": blocks,
        }

    def compiler(state: GraphState) -> dict:
        note = ""
        if state.get("verdict") != "pass":
            note = (
                "\n\nVerification did not pass within the retry limit. "
                "Say what is uncertain. Do not add claims that the draft does not support.\n"
                f"Verifier note: {state.get('feedback') or ''}"
            )
        chunks = state.get("evidence_chunks") or []
        result = writer.invoke([
            SystemMessage(content=(
                "Write the final answer for the user from the draft and evidence. "
                "Keep the file citations. Be direct."
            )),
            HumanMessage(content=(
                f"Question:\n{state['question']}\n\n"
                f"Draft:\n{state.get('draft') or ''}\n\n"
                f"Evidence:\n{fit_chunks(chunks)}"
                + note
            )),
        ])
        return {"draft": text_from_content(result.content)}

    def after_router(state: GraphState) -> str:
        if state.get("route") == "code":
            return "code"
        return "docs"

    def after_docs(state: GraphState) -> str:
        if state.get("route") == "both":
            return "code"
        return "verify"

    def after_verify(state: GraphState) -> str:
        # retries was incremented on each failure. Stop after max_retries sends back.
        if state.get("verdict") == "pass" or int(state.get("retries") or 0) > settings.max_retries:
            return "compiler"
        return "research"

    return {
        "router": router,
        "docs": docs,
        "code": code,
        "verify": verify,
        "research": research,
        "compiler": compiler,
        "after_router": after_router,
        "after_docs": after_docs,
        "after_verify": after_verify,
    }


def _source_keys(route: str) -> list[str]:
    """Retry the same sources the router picked, docs then code when both."""
    if route == "code":
        return ["code"]
    if route == "both":
        return ["documentation", "yaml", "code"]
    return ["documentation", "yaml"]
