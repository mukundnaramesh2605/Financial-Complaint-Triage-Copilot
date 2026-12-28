"""LLM clients. The mock is the default, so everything runs offline."""

import json
import re

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config import PROJECT_ROOT
from src.rules import guess_extraction


class LLMError(Exception):
    """The provider failed: timeout, rate limit, bad key or empty reply."""


class LLMSettings(BaseSettings):
    """Reads LLM_* variables from the environment or the .env file."""

    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )
    provider: str = "mock"
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "openai/gpt-oss-20b"
    api_key: SecretStr = SecretStr("")
    reasoning_effort: str = "low"
    timeout_seconds: float = 30.0


class MockLLM:
    """A fixed stand-in for a real model.

    Pass replies to script exact answers, including broken ones. An
    exception in the list is raised instead of returned.
    """

    name = "mock"

    def __init__(self, replies: list[str | Exception] | None = None):
        self.replies = list(replies) if replies is not None else None
        self.prompts: list[str] = []

    def complete(self, system: str, user: str, as_json: bool = False) -> str:
        """Return the next scripted reply, or a simple generated one."""
        self.prompts.append(user)
        if self.replies is not None:
            if not self.replies:
                raise LLMError("The mock has no replies left")
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        if as_json:
            narrative = re.search(
                r"<complaint>(.*)</complaint>", user, re.DOTALL
            )
            return json.dumps(guess_extraction(narrative.group(1)))
        return self._draft(user)

    @staticmethod
    def _draft(user: str) -> str:
        """Write a plain reply that cites the first allowed case."""
        allowed = re.search(r"Allowed references: (.*)", user).group(1)
        first = re.search(r"\[C\d+\]", allowed)
        past = (
            f" We have also looked at how a similar past complaint was "
            f"handled {first.group()}."
            if first else ""
        )
        return (
            "Thank you for telling us about this problem. We understand it "
            "has been frustrating, and we have recorded your complaint so "
            "that a member of our team can review it."
            f"{past} The reviewer will look at the details you gave us and "
            "at the records on your account. If we need more information, "
            "we will contact you. Please keep any letters, statements or "
            "messages that relate to this issue."
        )


class OpenAICompatibleLLM:
    """Groq or any other provider with an OpenAI-style API."""

    def __init__(self, settings: LLMSettings):
        from openai import OpenAI

        key = settings.api_key.get_secret_value()
        if not key:
            raise LLMError("LLM_API_KEY is empty. Add it to the .env file.")
        self.name = f"{settings.provider}: {settings.model}"
        self.settings = settings
        # The client waits and retries by itself on rate limits.
        self.client = OpenAI(
            api_key=key, base_url=settings.base_url,
            timeout=settings.timeout_seconds, max_retries=2,
        )

    def complete(self, system: str, user: str, as_json: bool = False) -> str:
        """Call the model once. Any provider problem becomes LLMError."""
        from openai import OpenAIError

        options = {}
        if as_json:
            options["response_format"] = {"type": "json_object"}
        if self.settings.reasoning_effort:
            options["reasoning_effort"] = self.settings.reasoning_effort
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                max_completion_tokens=1200,
                **options,
            )
        except OpenAIError as error:
            raise LLMError(type(error).__name__) from error
        text = response.choices[0].message.content
        if not text:
            raise LLMError("The model returned an empty reply")
        return text


def get_llm(settings: LLMSettings | None = None):
    """Return the client chosen by LLM_PROVIDER."""
    settings = settings or LLMSettings()
    if settings.provider == "mock":
        return MockLLM()
    return OpenAICompatibleLLM(settings)
