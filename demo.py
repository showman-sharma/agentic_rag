
# Classic RAG import
from agentic_rag.basic_rag import BasicRAG
# Agentic RAG import
from agentic_rag.agentic_rag import AgenticRAG


if __name__ == "__main__":
    # Example questions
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

    # --- Classic RAG Demo ---
    # print("\n=== Classic RAG Demo ===")
    # basic_rag = BasicRAG("config.json", chunk_size=80, overlap=30, top_k=20)
    # print("Indexing documents (classic)...")
    # basic_rag.index_documents()
    # print("Documents indexed (classic).")
    # for question in questions:
    #     print(f"\nQ: {question}")
    #     answer = basic_rag.answer(question)
    #     print(f"A: {answer}")

    # --- Agentic RAG Demo ---
    print("\n=== Agentic RAG Demo (Verbose Mode) ===")
    agentic_rag = AgenticRAG("config.json", chunk_size=80, overlap=30, top_k=20, verbose=True)
    agentic_rag.index_documents()
    for question in questions:
        print(f"\nQ: {question}")
        answer = agentic_rag.run(question)
        print(f"A: {answer}")
        print(f"A: {answer}")