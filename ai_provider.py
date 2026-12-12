import os
import time
from abc import ABC, abstractmethod


class AIProvider(ABC):
    @abstractmethod
    def generate(self, prompt):
        pass


class GroqProvider(AIProvider):
    def __init__(self, api_key):
        from groq import Groq
        self.client = Groq(api_key=api_key)

    def generate(self, prompt):
        models = [
            "allam-2-7b",
        ]
        last_error = None

        for model in models:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1000,
                )
                print(f"✅ نجح مع: {model}")
                return response.choices[0].message.content
            except Exception as e:
                last_error = e
                print(f"⚠️ فشل {model}")
                time.sleep(3)
                continue

        raise Exception(f"All failed: {last_error}")


class GeminiProvider(AIProvider):
    def __init__(self, api_key):
        from google import genai
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt):
        models = [
            "gemini-2.5-flash",
        ]
        last_error = None

        for model in models:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                )
                print(f"✅ نجح مع: {model}")
                return response.text
            except Exception as e:
                last_error = e
                print(f"⚠️ فشل {model}")
                time.sleep(3)
                continue

        raise Exception(f"All failed: {last_error}")


class ClaudeProvider(AIProvider):
    def __init__(self, api_key):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key)

    def generate(self, prompt):
        message = self.client.messages.create(
            max_tokens=1000,
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text


def get_provider():
    groq_key = os.getenv("GROQ_API_KEY")
    claude_key = os.getenv("ANTHROPIC_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if groq_key:
        return GroqProvider(groq_key)
    elif claude_key:
        return ClaudeProvider(claude_key)
    elif gemini_key:
        return GeminiProvider(gemini_key)
    else:
        raise ValueError("No API key found in .env")