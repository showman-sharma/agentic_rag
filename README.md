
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
   pip install -r requirements.txt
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
rag = AgenticRAG(config_path="config.json")
rag.index_documents()
answer = rag.answer_question("What is X?")
print(answer)
```


## Speed Tips
- Use local models (Ollama) for lowest latency if your hardware is sufficient; cloud APIs (OpenAI, Cohere) may be faster for large models or limited hardware
- Keep documents and chunk sizes small for testing
- Indexing is only needed when documents change

## Professional Practices
- `.gitignore` for Python, FAISS, API keys, and editor files
- `requirements.txt` for dependencies
- `config_schema.json` for config validation
- Modular codebase for easy extension

## License
MIT
