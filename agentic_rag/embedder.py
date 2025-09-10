from sentence_transformers import SentenceTransformer
from typing import List

class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed(self, chunks: List[str]) -> List[list]:
        return self.model.encode(chunks, show_progress_bar=True)
