# Ultralytics search

A personal assistant for the Ultralytics 8.4.7 codebase. It searches documentation, Python, and YAML, then answers from those sources.

```bash
bot_env/bin/streamlit run streamlit_app.py
```

## Flow

A question goes to a router. The router sends it to documentation and YAML, to code, or to both. Those agents search with dense retrieval, BM25, or a weighted mix of the two, and can open a source file at a line.

A verifier checks the draft against the retrieved chunks. If it fails, the same sources are searched once more with a larger result list, up to a small retry cap. The compiler then writes the reply that Streamlit streams. Chats are saved as JSON.

![Agent graph](agent_graph.png)

Solid arrows are the usual path. Dotted arrows are the other branches: code instead of docs, code after docs when both are needed, and the compiler when the verifier is satisfied.

## Layout

```text
ultralytics_agent/
  streamlit_app.py          chat UI
  config/agent.yaml         model, collections, weights, top_k
  agent_graph.png           picture of the graph above
  src/agent/                router, search agents, verifier, compiler
  src/retrieval/            Chroma and BM25 search
  src/ingestion/            chunking and index builds
  src/eval/                 question scoring and comparison plots
  data/                     Chroma indexes, BM25 pickles, questions, chats
```

The Ultralytics checkout the line reader opens sits next to this folder, at `ultralytics-8.4.7`.
