
# Agentic RAG QA Package

A modular, provider-agnostic Retrieval-Augmented Generation (RAG) QA system for local and cloud LLMs. Supports document indexing, fast retrieval, and answers grounded in your documents.

## Features
- Modular design: easily specify document location and LLM provider
- Supports Ollama (local), OpenAI (v1+), and Cohere Chat API (non-deprecated)
- Embedding via MiniLM (sentence-transformers)
- Fast similarity search with FAISS
- Multiple document formats (.txt, .md, .pdf)
- Configurable via JSON file
- CLI and Python API


## Usage Overview
1. **Install dependencies**
   ```sh
   pip install -e .
   ```
2. **Configure LLM Provider and Model**
    Copy `config.example.json` to `config.json` and edit as needed. Set your document path, LLM provider, model, and API keys as shown below:

    #### Example: Ollama (local)
    ```json
    {
       "document_path": "docs/",
       "llm_provider": "ollama",
       "model_name": "llama3",
       "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
       "faiss_index_path": "faiss.index"
    }
    ```

    #### Example: OpenAI
    ```json
    {
       "document_path": "docs/",
       "llm_provider": "openai",
       "model_name": "gpt-4o",
       "openai_api_key": "sk-...",
       "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
       "faiss_index_path": "faiss.index"
    }
    ```

    #### Example: Cohere
    ```json
    {
       "document_path": "docs/",
       "llm_provider": "cohere",
       "model_name": "command-r-plus",
       "cohere_api_key": "...",
       "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
       "faiss_index_path": "faiss.index"
    }
    ```

    - `llm_provider`: Choose `ollama` for local, `openai` for OpenAI, or `cohere` for Cohere.
    - `model_name`: Set to your desired model (e.g., `llama3`, `gpt-4o`, `command-r-plus`).
    - For OpenAI and Cohere, add your API key.
    - For Ollama, ensure the model is pulled locally (e.g., `ollama pull llama3`).
3. **Index documents**
   ```sh
   python -m agentic_rag.agentic_rag index --config config.json
   ```
4. **Ask questions (CLI)**
   ```sh
   python -m agentic_rag.agentic_rag query --config config.json --question "What is X?"
   ```

### Python API: Classic RAG
```python
from agentic_rag.basic_rag import BasicRAG
rag = BasicRAG("config.json", chunk_size=80, overlap=30, top_k=20)
rag.index_documents()
answer = rag.answer("What is X?")
print(answer)
```

### Python API: Agentic RAG (LangGraph)
```python
from agentic_rag.basic_rag import BasicRAG
from agentic_rag.agentic_rag import AgenticRAG
rag = BasicRAG("config.json", chunk_size=80, overlap=30, top_k=20)
rag.index_documents()
agent = AgenticRAG(rag)
answer = agent.run("What is X?")
print(answer)
```

## Scope & Limitations
- Supported document formats: `.txt`, `.md`, `.pdf` (PDF requires `pdfplumber`)
- Other formats (e.g., `.docx`, `.html`) are not currently supported
- Only English language documents are tested
- No support for real-time document updates; re-indexing required after changes
- LLM provider support: Ollama (local), OpenAI (v1+), Cohere Chat API
- Answers are only as good as the source documents and chunking granularity; broad or essay-style documents may yield generic answers
- PDF parsing may produce noisy logs (font warnings); these do not affect results
- For best results, use fact-based, granular documents and tune chunk_size/overlap/top_k for your domain

## Speed Tips
- Use local models (Ollama) for lowest latency if your hardware is sufficient; cloud APIs (OpenAI, Cohere) may be faster for large models or limited hardware
- Keep documents and chunk sizes small for testing
- Tune chunk_size, overlap, and top_k for your domain and question style
- Indexing is only needed when documents change

## Professional Practices
- `.gitignore` for Python, FAISS, API keys, and editor files

# Agentic RAG QA Package

A modular, provider-agnostic Retrieval-Augmented Generation (RAG) QA system for local and cloud LLMs. Supports document indexing, fast retrieval, and answers grounded in your documents.

## Features
- Modular design: easily specify document location and LLM provider
- Supports Ollama (local), OpenAI (v1+), and Cohere Chat API (non-deprecated)
- Embedding via MiniLM (sentence-transformers)
- Fast similarity search with FAISS
- Multiple document formats (.txt, .md, more coming)
- Configurable via JSON file
- CLI and Python API

## Quickstart
1. **Install dependencies**
   ```sh
   pip install -e .
   ```
2. **Configure**
   Copy `config.example.json` to `config.json` and edit as needed.
3. **Index documents**
   ```sh
   python -m agentic_rag.agentic_rag index --config config.json
   ```
4. **Ask questions**
   ```sh
   python -m agentic_rag.agentic_rag query --config config.json --question "What is X?"
   ```

## Python API Example
```python
from agentic_rag import AgenticRAG
# You can tune chunk_size, overlap, and top_k for your use case
rag = AgenticRAG(
   config_path="config.json",
   chunk_size=120,   # default: 120 words per chunk
   overlap=40,       # default: 40 words overlap
   top_k=10          # default: retrieve 10 chunks per query
)
rag.index_documents()
answer = rag.answer_question("What is X?")
print(answer)
```


## Speed Tips
- Use local models (Ollama) for lowest latency if your hardware is sufficient; cloud APIs (OpenAI, Cohere) may be faster for large models or limited hardware
- Keep documents and chunk sizes small for testing
- Tune chunk_size, overlap, and top_k for your domain and question style
- Indexing is only needed when documents change

## Professional Practices
- `.gitignore` for Python, FAISS, API keys, and editor files
- `pyproject.toml` for dependencies and build config
- `config_schema.json` for config validation
- Modular codebase for easy extension

## License
MIT

# Authors
**V S S Anirudh Sharma**  
[GitHub: showman-sharma](https://github.com/showman-sharma)  
[LinkedIn: ml-engineer-v-s-s-anirudh-sharma](https://www.linkedin.com/in/ml-engineer-v-s-s-anirudh-sharma/)

**GitHub Copilot** (agentic code assistant)
