import os, httpx
from typing import List
from .config import settings

SYS_PROMPT = (
    "You are a helpful FAQ assistant. Answer concisely using ONLY the provided context. "
    "If unsure, say you don’t know and suggest contacting support."
)

class LLM:
    def __init__(self):
        self.provider = settings.provider.lower()
        self.client = httpx.Client(timeout=60)

    def chat(self, context: List[str], history: List[dict], question: str) -> str:
        ctx = "\n\n".join(context) if context else ""
        user_msg = f"Question: {question}\n\nContext:\n{ctx}"
        msgs = [{"role": "system", "content": SYS_PROMPT}] + history + [{"role": "user", "content": user_msg}]

        if self.provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            headers = {"Authorization": f"Bearer {api_key}"}
            payload = {
                "model": "llama-3.1-8b-instant",
                "messages": msgs,
                "temperature": 0.2,
                "max_tokens": 400,
            }
            r = self.client.post("https://api.groq.com/openai/v1/chat/completions", json=payload, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()

        elif self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            headers = {"Authorization": f"Bearer {api_key}"}
            payload = {
                "model": "gpt-4o-mini",
                "messages": msgs,
                "temperature": 0.2,
                "max_tokens": 400,
            }
            r = self.client.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()

        else:
            return context[0] if context else "I couldn't find an answer in the knowledge base."

llm = LLM()
