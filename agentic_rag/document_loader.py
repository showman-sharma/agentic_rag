"""
DocumentLoader: Loads documents from directory or file for RAG.

Authors: V S S Anirudh Sharma, GitHub Copilot
License: MIT
"""
import os
import re
from typing import List

class DocumentLoader:
    def __init__(self, document_path: str):
        self.document_path = document_path

    def load_documents(self) -> List[str]:
        docs = []
        # Directory mode
        if os.path.isdir(self.document_path):
            for fname in os.listdir(self.document_path):
                fpath = os.path.join(self.document_path, fname)
                if fname.endswith('.txt') or fname.endswith('.md'):
                    with open(fpath, 'r', encoding='utf-8') as f:
                        docs.append(f.read())
                elif fname.endswith('.pdf'):
                    try:
                        import pdfplumber
                        import nltk
                        try:
                            nltk.data.find('tokenizers/punkt')
                        except LookupError:
                            nltk.download('punkt')
                        from nltk.tokenize.punkt import PunktSentenceTokenizer
                        tokenizer = PunktSentenceTokenizer()
                        with pdfplumber.open(fpath) as pdf:
                            all_text = []
                            for page in pdf.pages:
                                text = page.extract_text()
                                if text:
                                    lines = text.split('\n')
                                    filtered_lines = [line for line in lines if not re.match(r'^(Page \d+|Copyright|Header|Footer)', line)]
                                    page_text = '\n'.join(filtered_lines)
                                    all_text.append(page_text)
                            full_text = '\n'.join(all_text)
                            paragraphs = re.split(r'\n\s*\n', full_text)
                            clean_chunks = []
                            for para in paragraphs:
                                para = para.strip()
                                if para:
                                    sentences = tokenizer.tokenize(para)
                                    for i in range(0, len(sentences), 5):
                                        chunk = ' '.join(sentences[i:i+5])
                                        clean_chunks.append(chunk)
                            if clean_chunks:
                                docs.extend(clean_chunks)
                    except ImportError:
                        print("pdfplumber not installed. Run 'pip install pdfplumber' to enable PDF support.")
        # File mode
        elif os.path.isfile(self.document_path):
            if self.document_path.endswith('.txt') or self.document_path.endswith('.md'):
                with open(self.document_path, 'r', encoding='utf-8') as f:
                    docs.append(f.read())
            elif self.document_path.endswith('.pdf'):
                try:
                    import pdfplumber
                    import nltk
                    try:
                        nltk.data.find('tokenizers/punkt')
                    except LookupError:
                        nltk.download('punkt')
                    from nltk.tokenize.punkt import PunktSentenceTokenizer
                    tokenizer = PunktSentenceTokenizer()
                    with pdfplumber.open(self.document_path) as pdf:
                        all_text = []
                        for page in pdf.pages:
                            text = page.extract_text()
                            if text:
                                lines = text.split('\n')
                                filtered_lines = [line for line in lines if not re.match(r'^(Page \d+|Copyright|Header|Footer)', line)]
                                page_text = '\n'.join(filtered_lines)
                                all_text.append(page_text)
                        full_text = '\n'.join(all_text)
                        paragraphs = re.split(r'\n\s*\n', full_text)
                        clean_chunks = []
                        for para in paragraphs:
                            para = para.strip()
                            if para:
                                sentences = tokenizer.tokenize(para)
                                for i in range(0, len(sentences), 5):
                                    chunk = ' '.join(sentences[i:i+5])
                                    clean_chunks.append(chunk)
                        if clean_chunks:
                            docs.extend(clean_chunks)
                except ImportError:
                    print("pdfplumber not installed. Run 'pip install pdfplumber' to enable PDF support.")
        return docs
