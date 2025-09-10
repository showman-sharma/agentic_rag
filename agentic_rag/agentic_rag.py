import json
from .document_loader import DocumentLoader
from .chunker import TextChunker
from .embedder import Embedder
from .indexer import Indexer
from .llm import LLM

class AgenticRAG:
    def __init__(self, config_path: str):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self.loader = DocumentLoader(self.config['document_path'])
        self.chunker = TextChunker()
        self.embedder = Embedder(self.config['embedding_model'])
        self.indexer = None
        self.llm = LLM(
            provider=self.config['llm_provider'],
            model_name=self.config['model_name'],
            openai_api_key=self.config.get('openai_api_key', None),
            cohere_api_key=self.config.get('cohere_api_key', None)
        )

    def index_documents(self):
        docs = self.loader.load_documents()
        all_chunks = []
        metadatas = []
        for idx, doc in enumerate(docs):
            chunks = self.chunker.chunk(doc)
            all_chunks.extend(chunks)
            metadatas.extend([{'doc_id': idx, 'chunk_id': i} for i in range(len(chunks))])
        embeddings = self.embedder.embed(all_chunks)
        self.indexer = Indexer(dim=len(embeddings[0]), index_path=self.config['faiss_index_path'])
        self.indexer.add(embeddings, metadatas)
        self.indexer.save()

    def answer_question(self, question: str, top_k: int = 5) -> str:
        if self.indexer is None:
            self.indexer = Indexer(dim=self.embedder.model.get_sentence_embedding_dimension(), index_path=self.config['faiss_index_path'])
            self.indexer.load()
        query_emb = self.embedder.embed([question])[0]
        results = self.indexer.search(query_emb, top_k=top_k)
        # Load all docs and chunk them again to get the actual chunk text
        docs = self.loader.load_documents()
        all_chunks = []
        for doc in docs:
            all_chunks.extend(self.chunker.chunk(doc))
        # Get chunk text for each result
        context = []
        for meta, _ in results:
            doc_id = meta['doc_id']
            chunk_id = meta['chunk_id']
            context.append(all_chunks[sum(len(self.chunker.chunk(docs[i])) for i in range(doc_id)) + chunk_id])
        return self.llm.answer(question, context)
