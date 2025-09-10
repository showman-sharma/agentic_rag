from agentic_rag.agentic_rag import AgenticRAG

if __name__ == "__main__":
    rag = AgenticRAG("config.json", chunk_size=80, overlap=30, top_k=20)
    print("Indexing documents...")
    rag.index_documents()
    print("Documents indexed.")

    questions = [
        "Who coined the term 'Retrieval-Augmented Generation' (RAG) and in which year was it introduced?",
        "What main problem or limitation in traditional large language models does RAG aim to solve?",
        "Describe the core components or stages involved in the RAG process.",
        "How did earlier question-answering systems like IBM's Watson influence the development of RAG?",
        "Why does RAG reduce the need to retrain large language models frequently?",
        "What is the significance of Alan Turing's Turing Test in the context of artificial intelligence?",
        "How did Turing's concept of a 'universal computing machine' contribute to the development of modern AI agents?",
        "What were some of Turing's early ideas that anticipated machine learning and autonomous behavior in AI?",
        "How did Turing's work in cryptography during World War II influence the evolution of computational intelligence?",
        "In what ways do Turing's pioneering ideas continue to impact current AI technologies and agent design?"
    ]

    for question in questions:
        print(f"\nQ: {question}")
        answer = rag.answer(question)
        print(f"A: {answer}")