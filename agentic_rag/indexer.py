"""
Indexer: FAISS-based vector index for fast similarity search in RAG.

Authors: V S S Anirudh Sharma, GitHub Copilot
License: MIT
"""
import faiss
import numpy as np
from typing import List, Dict

class Indexer:
    def __init__(self, dim: int, index_path: str):
        self.index_path = index_path
        self.index = faiss.IndexFlatL2(dim)
        self.metadata = []

    def add(self, embeddings: List[list], metadatas: List[Dict]):
        arr = np.array(embeddings).astype('float32')
        self.index.add(arr)
        self.metadata.extend(metadatas)

    def save(self):
        faiss.write_index(self.index, self.index_path)
        # Save metadata
        import json
        with open(self.index_path + '.meta', 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f)

    def load(self):
        self.index = faiss.read_index(self.index_path)
        import json
        with open(self.index_path + '.meta', 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

    def search(self, query_emb: list, top_k: int = 5):
        arr = np.array([query_emb]).astype('float32')
        D, I = self.index.search(arr, top_k)
        return [(self.metadata[i], D[0][idx]) for idx, i in enumerate(I[0])]
