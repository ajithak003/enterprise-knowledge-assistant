from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns an invalid response."""


class LLMClient(Protocol):
    """Interface that local or hosted LLM clients can implement."""

    def generate(self, prompt: str, system: str | None = None) -> str: ...

    def generate_structured(
        self,
        prompt: str,
        response_model: type[ModelT],
        system: str | None = None,
    ) -> ModelT: ...


class OllamaLLMClient:
    """Generate text using a locally running Ollama model."""

    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Model name must not be empty.")
        if not base_url.strip():
            raise ValueError("Base URL must not be empty.")
        if timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, system: str | None = None) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        messages = []
        if system and system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"Ollama request failed for model {self.model_name!r}.") from exc

        content = payload.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama returned an empty or invalid response.")

        return content.strip()

    def generate_structured(
        self,
        prompt: str,
        response_model: type[ModelT],
        system: str | None = None,
    ) -> ModelT:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        messages = []
        if system and system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "format": response_model.model_json_schema(),
                    "options": {"temperature": 0},
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            content = response.json()["message"]["content"]
            return response_model.model_validate_json(content)
        except httpx.HTTPError as exc:
            raise LLMError("Ollama structured generation failed.") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError("Ollama returned an invalid structured response.") from exc
