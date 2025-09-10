from agentic_rag.agentic_rag import AgenticRAG

if __name__ == "__main__":
    rag = AgenticRAG("config.json")
    print("Indexing documents...")
    rag.index_documents()
    print("Documents indexed.")

    questions = [
        "Who coined the term 'Retrieval-Augmented Generation' (RAG) and in which year was it introduced?",
        "What main problem or limitation in traditional large language models does RAG aim to solve?",
        "Describe the core components or stages involved in the RAG process.",
        "How did earlier question-answering systems like IBM's Watson influence the development of RAG?",
        "Why does RAG reduce the need to retrain large language models frequently?"
    ]

    for question in questions:
        print(f"\nQuestion: {question}")
        answer = rag.answer_question(question)
        print(f"Answer: {answer}")
