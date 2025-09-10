import os
from typing import List

class DocumentLoader:
    def __init__(self, document_path: str):
        self.document_path = document_path

    def load_documents(self) -> List[str]:
        # For now, load .txt and .md files only
        docs = []
        if os.path.isdir(self.document_path):
            for fname in os.listdir(self.document_path):
                if fname.endswith('.txt') or fname.endswith('.md'):
                    with open(os.path.join(self.document_path, fname), 'r', encoding='utf-8') as f:
                        docs.append(f.read())
        elif os.path.isfile(self.document_path):
            with open(self.document_path, 'r', encoding='utf-8') as f:
                docs.append(f.read())
        return docs
