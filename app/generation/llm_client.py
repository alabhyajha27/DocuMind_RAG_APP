"""Server-side Groq client with error translation."""

import logging
from typing import Any, Protocol

import groq

from app.config import Settings
from app.exceptions import LLMError, LLMNotConfiguredError, LLMRateLimitError, LLMTimeoutError

logger = logging.getLogger(__name__)


class LLM(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class GroqClient:
    """Thin wrapper over the official SDK. The SDK retries with backoff."""

    def __init__(self, settings: Settings, client: Any = None):
        self.settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            key = self.settings.groq_api_key
            if key is None or not key.get_secret_value().strip():
                raise LLMNotConfiguredError("GROQ_API_KEY is not set on the server.")
            self._client = groq.Groq(
                api_key=key.get_secret_value(),
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )
        return self._client

    def complete(self, messages: list[dict[str, str]]) -> str:
        options: dict[str, Any] = {}
        if "gpt-oss" in self.settings.groq_model:
            options = {
                "reasoning_effort": self.settings.groq_reasoning_effort,
                "include_reasoning": False,
            }
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.settings.groq_model,
                messages=messages,
                temperature=self.settings.llm_temperature,
                max_completion_tokens=self.settings.llm_max_tokens,
                **options,
            )
        except groq.RateLimitError as exc:
            raise LLMRateLimitError("Groq rate limit reached. Try again shortly.") from exc
        except groq.APITimeoutError as exc:  # subclass of APIConnectionError, so first
            raise LLMTimeoutError("The language model timed out.") from exc
        except groq.APIConnectionError as exc:
            raise LLMError("Could not connect to Groq.") from exc
        except groq.APIStatusError as exc:
            logger.error("Groq returned HTTP %s", exc.status_code)
            raise LLMError(
                f"Groq rejected the request (HTTP {exc.status_code}). "
                "Check GROQ_API_KEY and GROQ_MODEL."
            ) from exc
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise LLMError("The model returned no text. Try raising LLM_MAX_TOKENS.")
        return content
