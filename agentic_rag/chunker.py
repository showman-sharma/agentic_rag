"""
TextChunker: Utility for splitting text into overlapping chunks for RAG.

Authors: V S S Anirudh Sharma, GitHub Copilot
License: MIT
"""
from typing import List

class TextChunker:
    def __init__(self, chunk_size: int = 120, overlap: int = 40):
        """
        TextChunker: Utility for splitting text into overlapping chunks for RAG.

        Authors: V S S Anirudh Sharma, GitHub Copilot
        License: MIT
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> List[str]:
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = words[i:i+self.chunk_size]
            chunks.append(' '.join(chunk))
            i += self.chunk_size - self.overlap
        return chunks
