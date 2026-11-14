from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage


def history_to_messages(history: list[dict]):
    messages = []
    for item in history:
        content = item.get("content") or ""
        if item["role"] == "user":
            messages.append(HumanMessage(content=content))
        elif item["role"] == "assistant" and content:
            messages.append(AIMessage(content=content))
    return messages


def text_from_content(content) -> str:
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


def last_ai_text(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            text = text_from_content(message.content)
            if text:
                return text
    return ""


def fit_chunks(chunks: list[str], limit: int = 12000) -> str:
    """Keep whole citation chunks until the next one would pass the character budget."""
    kept = []
    size = 0
    for chunk in chunks:
        piece = (chunk or "").strip()
        if not piece:
            continue
        extra = len(piece) if not kept else len(piece) + 2
        if kept and size + extra > limit:
            break
        kept.append(piece)
        size += extra
    return "\n\n".join(kept)


def history_text(messages) -> tuple[str, str]:
    question = ""
    earlier = []
    for message in messages:
        text = text_from_content(message.content)
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        if isinstance(message, HumanMessage):
            question = text
        earlier.append(f"{role}: {text}")
    if earlier:
        earlier.pop()
    return question, "\n".join(earlier)
