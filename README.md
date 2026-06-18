# DocuChat
AI-powered document assistant with RAG and agent capabilities, built with Claude, LangChain and FastAPI


## Features
- Upload and indexing of documents
- RAG with query expansion and resources, able to answer questions about the documents indexed.
- Agent with tool use and memory, able of saving, reading and deleting notes, and executing python scripts.

## Stack
- Claude (Anthropic) — LLM
- ChromaDB — vector database
- LangGraph — agent orchestration
- FastAPI — backend
- Tailwind CSS — frontend

## Getting Started

### With Docker
```bash
docker-compose -f webapp/docker/docker-compose.yml up --build
```
Open your browser at `http://localhost:8000`

### Locally
```bash
uv sync
uv run python webapp/main.py
```

### Environment variables
Create a `.env` file in the root:
```
ANTHROPIC_API_KEY=sk-ant-...
```

## Architecture

### RAG Pipeline
Documents are chunked and embedded using `sentence-transformers` 
(all-MiniLM-L6-v2) and stored in ChromaDB. Before retrieval, 
the user query is expanded by Claude into richer keywords 
to improve semantic search accuracy.

### Agent
Built with LangGraph's `create_react_agent`, the agent follows 
the ReAct loop (Reasoning + Acting) to decide which tools to call. 
Conversation memory is handled via `MemorySaver` with session-based thread IDs.

### Why these choices
- **ChromaDB** — lightweight, runs locally, no external services needed
- **Query expansion** — improves retrieval on short or ambiguous queries
- **LangGraph over LangChain** — native support for stateful agents and memory