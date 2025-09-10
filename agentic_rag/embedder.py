"""
Embedder: Embeds text chunks using MiniLM (sentence-transformers).

Authors: V S S Anirudh Sharma, GitHub Copilot
License: MIT
"""
from sentence_transformers import SentenceTransformer
from typing import List

class Embedder:
    def __init__(self, model_name: str):
        """
        Initialize the Embedder with a sentence-transformers model.
        Args:
            model_name (str): Name of the sentence-transformers model (e.g., 'all-MiniLM-L6-v2').
        """
        self.model = SentenceTransformer(model_name)

    def embed(self, chunks: List[str]) -> List[list]:
        """
        Embed a list of text chunks into vector representations.
        Args:
            chunks (List[str]): List of text chunks to embed.
        Returns:
            List[list]: List of embedding vectors.
        """
        return self.model.encode(chunks, show_progress_bar=True)
