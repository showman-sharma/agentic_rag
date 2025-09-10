import requests
import openai
from typing import List

class LLM:
    def __init__(self, provider: str, model_name: str, openai_api_key: str = None, cohere_api_key: str = None):
        self.provider = provider
        self.model_name = model_name
        self.openai_api_key = openai_api_key
        self.cohere_api_key = cohere_api_key

    def answer(self, question: str, context: List[str]) -> str:
        prompt = f"Answer the question using only the following context.\n\nContext:\n{chr(10).join(context)}\n\nQuestion: {question}\nAnswer: "
        if self.provider == "ollama":
            # Assumes Ollama is running locally
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": self.model_name, "prompt": prompt}
            )
            return response.json().get("response", "")
        elif self.provider == "openai":
            openai.api_key = self.openai_api_key
            completion = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return completion.choices[0].message.content
        elif self.provider == "cohere":
            headers = {"Authorization": f"Bearer {self.cohere_api_key}"}
            data = {
                "model": self.model_name,
                "prompt": prompt,
                "max_tokens": 256
            }
            response = requests.post("https://api.cohere.ai/generate", headers=headers, json=data)
            return response.json().get("generations", [{}])[0].get("text", "")
        else:
            raise ValueError("Unsupported LLM provider")
