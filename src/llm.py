"""LLM clients. The mock is the default, so everything runs offline."""

import json
import os
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config import PROJECT_ROOT
from src.rules import guess_extraction

# LangChain can upload every prompt to LangSmith. Complaints must not go
# to a second company, so tracing stays off. We keep our own trace.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"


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


class LangChainLLM:
    """Runs any LangChain chat model as: messages -> model -> text."""

    def __init__(self, chat_model: BaseChatModel, name: str):
        self.chat_model = chat_model
        self.name = name

    def complete(self, system: str, user: str, as_json: bool = False) -> str:
        """Call the model once. Any provider problem becomes LLMError.

        The text goes in as finished messages, not as a prompt template,
        so braces inside a complaint are never treated as variables.
        """
        model = self.chat_model
        if as_json:
            model = model.bind(response_format={"type": "json_object"})
        chain = model | StrOutputParser()
        try:
            text = chain.invoke([SystemMessage(system), HumanMessage(user)])
        except Exception as error:  # noqa: BLE001
            raise LLMError(type(error).__name__) from error
        if not text:
            raise LLMError("The model returned an empty reply")
        return text


def make_chat_model(settings: LLMSettings) -> BaseChatModel:
    """Create a LangChain model for Groq or another OpenAI-style API."""
    from langchain_openai import ChatOpenAI

    if not settings.api_key.get_secret_value():
        raise LLMError("LLM_API_KEY is empty. Add it to the .env file.")
    # The client waits and retries by itself on rate limits.
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=settings.timeout_seconds,
        max_retries=2,
        temperature=0,
        max_completion_tokens=1200,
        reasoning_effort=settings.reasoning_effort or None,
        use_responses_api=False,
    )


class UnavailableLLM:
    """Stands in when the provider is not set up. Every call fails.

    The agents then use their fallbacks, so the service stays up.
    """

    name = "unavailable"

    def __init__(self, reason: str):
        self.reason = reason

    def complete(self, system: str, user: str, as_json: bool = False) -> str:
        """Always fail with the setup problem."""
        raise LLMError(self.reason)


def get_llm(settings: LLMSettings | None = None):
    """Return the client chosen by LLM_PROVIDER."""
    settings = settings or LLMSettings()
    if settings.provider == "mock":
        return MockLLM()
    name = f"{settings.provider}: {settings.model}"
    return LangChainLLM(make_chat_model(settings), name)
