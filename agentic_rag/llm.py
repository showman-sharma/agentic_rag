import requests
import openai
import json

class LLM:
    def __init__(self, provider: str, model_name: str, openai_api_key: str = None, cohere_api_key: str = None):
        self.provider = provider
        self.model_name = model_name
        self.openai_api_key = openai_api_key
        self.cohere_api_key = cohere_api_key

    def answer(self, question: str, context: list) -> str:
        prompt = f"Answer the question using only the following context.\n\nContext:\n{chr(10).join(context)}\n\nQuestion: {question}\nAnswer: "
        if self.provider == "ollama":
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": self.model_name, "prompt": prompt},
                stream=True
            )
            answer = ""
            for line in response.iter_lines():
                if line:
                    try:
                        obj = json.loads(line.decode('utf-8'))
                        answer += obj.get("response", "")
                    except Exception:
                        pass
            return answer.strip()
        elif self.provider == "openai":
            client = openai.OpenAI(api_key=self.openai_api_key)
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        elif self.provider == "cohere":
            headers = {"Authorization": f"Bearer {self.cohere_api_key}"}
            data = {
                "model": self.model_name,
                "prompt": prompt,
                "max_tokens": 256
            }
            response = requests.post("https://api.cohere.ai/generate", headers=headers, json=data)
            try:
                resp_json = response.json()
            except Exception:
                return "[Cohere API error]"
            if "generations" in resp_json and resp_json["generations"]:
                return resp_json["generations"][0].get("text", "")
            elif "text" in resp_json:
                return resp_json["text"]
            else:
                return "[No answer returned by Cohere]"
        else:
            raise ValueError("Unsupported LLM provider")
