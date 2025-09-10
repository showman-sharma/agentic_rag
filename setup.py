from setuptools import setup, find_packages

setup(
    name="agentic_rag",
    version="0.1.0",
    description="Modular agentic RAG QA package with LangGraph, Ollama, MiniLM, FAISS",
    author="V S S Anirudh Sharma",
    packages=find_packages(),
    install_requires=[
        "langgraph",
        "sentence-transformers",
        "faiss-cpu",
        "openai",
        "requests"
    ],
    python_requires=">=3.8",
)
