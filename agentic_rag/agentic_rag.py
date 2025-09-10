import json
from .document_loader import DocumentLoader
from .chunker import TextChunker
from .embedder import Embedder
from .indexer import Indexer
from .llm import LLM

class AgenticRAG:
    def __init__(self, config_path: str, chunk_size: int = 120, overlap: int = 40, top_k: int = 10):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self.loader = DocumentLoader(self.config['document_path'])
        self.chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        self.embedder = Embedder(self.config['embedding_model'])
        self.indexer = None
        self.llm = LLM(
            provider=self.config['llm_provider'],
            model_name=self.config['model_name'],
            openai_api_key=self.config.get('openai_api_key', None),
            cohere_api_key=self.config.get('cohere_api_key', None)
        )
        self.chunks_path = self.config['faiss_index_path'] + '.chunks.json'
        self.all_chunks = None
        self.top_k = top_k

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
        # Save chunks to disk for fast inference
        import json
        with open(self.chunks_path, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f)
        self.all_chunks = all_chunks

    def answer(self, question: str, top_k: int = None) -> str:
        if self.indexer is None:
            self.indexer = Indexer(dim=self.embedder.model.get_sentence_embedding_dimension(), index_path=self.config['faiss_index_path'])
            self.indexer.load()
        # Load chunks from disk if not already in memory
        if self.all_chunks is None:
            import json
            with open(self.chunks_path, 'r', encoding='utf-8') as f:
                self.all_chunks = json.load(f)
        query_emb = self.embedder.embed([question])[0]
        k = top_k if top_k is not None else self.top_k
        results = self.indexer.search(query_emb, top_k=k)
        # Get chunk text for each result
        context = []
        for meta, _ in results:
            # Chunks are stored flat, so calculate the flat index
            flat_index = 0
            # Load metadata from indexer
            doc_id = meta['doc_id']
            chunk_id = meta['chunk_id']
            # Reconstruct flat index from metadata
            # Load metadata file
            # (We assume the order in .chunks.json matches .meta)
            # So flat_index = index in self.indexer.metadata
            for idx, m in enumerate(self.indexer.metadata):
                if m['doc_id'] == doc_id and m['chunk_id'] == chunk_id:
                    flat_index = idx
                    break
            context.append(self.all_chunks[flat_index])
        return self.llm.answer(question, context)
