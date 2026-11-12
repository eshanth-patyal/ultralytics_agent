"""Streamlit chat for the Ultralytics RAG agent.

Run from the ultralytics_agent directory:

    bot_env/bin/streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from agent.graph import build_agent, stream_answer
from agent.search import list_collection_names
from agent.settings import AgentSettings, SourceSettings, load_settings
from app.chat_store import delete_chat, list_chats, load_chat, new_chat, save_chat


st.set_page_config(page_title="Ultralytics search", page_icon="🔎", layout="wide")


def _apply_sidebar(base: AgentSettings) -> AgentSettings:
    st.sidebar.header("Collections")
    st.sidebar.caption(
        "Defaults come from config/agent.yaml. "
        "Switch a collection here without editing code. "
        "Embedding model and size are read from that collection."
    )

    sources = []
    for source in base.sources:
        try:
            names = list_collection_names(source.persist_directory)
        except Exception as exc:
            st.sidebar.error(f"{source.label}: {exc}")
            names = []

        options = names or [source.collection_name]
        if source.collection_name not in options:
            options = [source.collection_name, *options]

        chosen = st.sidebar.selectbox(
            source.label,
            options=options,
            index=options.index(source.collection_name),
            key=f"collection_{source.key}",
        )
        sources.append(
            SourceSettings(
                key=source.key,
                label=source.label,
                persist_directory=source.persist_directory,
                collection_name=chosen,
            )
        )

    chat_model = st.sidebar.text_input("Chat model", value=base.chat_model)
    top_k = st.sidebar.number_input("Chunks per search", min_value=1, max_value=20, value=base.top_k)
    return AgentSettings(chat_model=chat_model.strip() or base.chat_model, top_k=int(top_k), sources=sources)


def _ensure_chat() -> None:
    if "chat" not in st.session_state:
        st.session_state.chat = new_chat()


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for hit in sources:
            st.markdown(f"**{hit['path']}**  \n`{hit['source']}` · score {hit['score']}")
            if hit.get("preview"):
                st.caption(hit["preview"])


def main() -> None:
    base = load_settings()
    _ensure_chat()
    settings = _apply_sidebar(base)

    st.sidebar.divider()
    st.sidebar.header("Chats")
    if st.sidebar.button("New chat", use_container_width=True):
        st.session_state.chat = new_chat()
        st.rerun()

    for item in list_chats():
        label = item["title"]
        if st.sidebar.button(label, key=f"open_{item['id']}", use_container_width=True):
            loaded = load_chat(item["id"])
            if loaded:
                st.session_state.chat = loaded
                st.rerun()

    chat = st.session_state.chat
    if chat.get("messages") and st.sidebar.button("Delete this chat", use_container_width=True):
        delete_chat(chat["id"])
        st.session_state.chat = new_chat()
        st.rerun()

    st.title("Ultralytics search")
    st.caption(
        " · ".join(f"{source.label}: {source.collection_name}" for source in settings.sources)
    )

    for message in chat["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message.get("content") or "")
            if message["role"] == "assistant":
                _render_sources(message.get("sources") or [])

    prompt = st.chat_input("Ask about Ultralytics")
    if not prompt:
        return

    chat["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.empty()
        body = st.empty()
        answer = ""
        try:
            signature = settings.signature()
            cached = st.session_state.get("agent_cache")
            if not cached or cached[0] != signature:
                status.markdown("_Loading collections..._")
                cached = (signature, build_agent(settings))
                st.session_state.agent_cache = cached
            agent = cached[1]

            for kind, text in stream_answer(agent, chat["messages"]):
                if kind == "status":
                    status.markdown(f"_{text}_")
                else:
                    answer += text
                    body.markdown(answer + "▌")
            body.markdown(answer or "_No answer text was returned._")
            status.empty()
            sources = []
            for call in agent.log.calls:
                sources.extend(call["hits"])
            _render_sources(sources)
        except Exception as exc:
            status.empty()
            answer = f"Something went wrong: {exc}"
            body.markdown(answer)
            sources = []

    chat["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    if chat.get("title") in (None, "", "New chat"):
        chat["title"] = " ".join(prompt.split())[:60]
    st.session_state.chat = save_chat(chat)


if __name__ == "__main__":
    main()
else:
    main()
