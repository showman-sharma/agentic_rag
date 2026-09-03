# Agentic RAG

A modular, provider-agnostic Retrieval-Augmented Generation system for experimenting with **classic RAG and agentic retrieval workflows** across local and cloud LLMs.

The project separates document loading, chunking, embeddings, indexing, retrieval, model access, and orchestration into reusable components so that retrieval strategies and LLM providers can be changed without rebuilding the entire pipeline.

## Why this project exists

RAG demos are easy to build; reliable RAG systems are harder to reason about. This repository is an engineering sandbox for exploring the layers between document ingestion and final answer generation, with enough modularity to compare a straightforward retrieval pipeline against an agentic workflow.

## Capabilities

- Document ingestion for `.txt`, `.md`, and `.pdf`
- Configurable chunking and retrieval parameters
- Sentence-transformer embeddings using MiniLM
- FAISS-based vector indexing and similarity search
- Local inference through Ollama
- Cloud model support through OpenAI and Cohere
- Classic RAG Python API
- LangGraph-based agentic RAG workflow
- CLI-based indexing and querying
- JSON-driven configuration

## Architecture

```text
Documents
   │
   ▼
Document Loader
   │
   ▼
Chunker ──► Embedder ──► FAISS Index
                         │
                         ▼
                      Retriever
                         │
               ┌─────────┴─────────┐
               ▼                   ▼
          Classic RAG         Agentic RAG
               │                   │
               └─────────┬─────────┘
                         ▼
                  LLM Provider Layer
                Ollama / OpenAI / Cohere
```

The implementation is split across focused modules including `document_loader.py`, `chunker.py`, `embedder.py`, `indexer.py`, `basic_rag.py`, `agentic_rag.py`, and `llm.py`.

## Quick start

### 1. Install

```bash
git clone https://github.com/showman-sharma/agentic_rag.git
cd agentic_rag
pip install -e .
```

### 2. Configure

Copy the example configuration:

```bash
cp config.example.json config.json
```

Example:

```json
{
  "document_path": "docs/",
  "llm_provider": "ollama",
  "model_name": "llama3",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "faiss_index_path": "faiss.index"
}
```

Supported providers are currently:

- `ollama`
- `openai`
- `cohere`

For cloud providers, keep credentials out of source control.

### 3. Index documents

```bash
python -m agentic_rag.agentic_rag index --config config.json
```

### 4. Query

```bash
python -m agentic_rag.agentic_rag query \
  --config config.json \
  --question "What does the document say about X?"
```

## Python API

### Classic RAG

```python
from agentic_rag.basic_rag import BasicRAG

rag = BasicRAG(
    "config.json",
    chunk_size=80,
    overlap=30,
    top_k=20,
)

rag.index_documents()
print(rag.answer("What is X?"))
```

### Agentic RAG

```python
from agentic_rag.basic_rag import BasicRAG
from agentic_rag.agentic_rag import AgenticRAG

rag = BasicRAG("config.json", chunk_size=80, overlap=30, top_k=20)
rag.index_documents()

agent = AgenticRAG(rag)
print(agent.run("What is X?"))
```

## Design principles

**Provider independence.** Retrieval and orchestration should not be tightly coupled to a single model API.

**Composable components.** Loading, chunking, embedding, indexing, retrieval, and generation live in separate modules so individual pieces can evolve independently.

**Local-first experimentation.** Ollama support makes it possible to inspect RAG behaviour without requiring a hosted model for every experiment.

**Explicit limitations.** This is an experimental engineering project rather than a production knowledge platform. Current document support is limited, indices require rebuilding when the underlying corpus changes, and answer quality remains sensitive to chunking, retrieval depth, document quality, and model choice.

## Current limitations

- Tested primarily with English-language documents
- `.txt`, `.md`, and `.pdf` are the supported input formats
- No incremental or real-time index updates
- PDF extraction quality depends on the source document
- No production-grade authentication, observability, or multi-tenant serving layer

## Direction

Areas I am interested in extending from this foundation include:

- retrieval evaluation and groundedness metrics
- query routing and retrieval planning
- reranking
- multi-step retrieval
- tool-using agents
- citation quality
- agent trajectory evaluation
- failure analysis across classic and agentic RAG

## Author

**V. S. S. Anirudh Sharma**  
AI/ML Engineer · Researcher · Builder

[GitHub](https://github.com/showman-sharma) · [LinkedIn](https://www.linkedin.com/in/v-s-s-anirudh-sharma-ab405617b/)

## License

MIT
