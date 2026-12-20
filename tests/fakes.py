import re
from typing import Any

from harness.llm import LLMResponse, ToolCall


class FakeLLM:
    """Stands in for `llm.chat`: returns queued responses; an exception in the queue is raised."""

    def __init__(self, *responses: LLMResponse | BaseException) -> None:
        self.queue = list(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def __call__(self, messages: list[dict[str, Any]], tools: Any = None, **_: Any) -> LLMResponse:
        self.seen.append(list(messages))
        response = self.queue.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeEncoder:
    """One token per word, lossless like tiktoken."""

    def encode(self, text: str, **_: Any) -> list[str]:
        return re.findall(r"\s*\S+|\s+$", text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


def call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(name=name, args=args)])


def say(text: str) -> LLMResponse:
    return LLMResponse(text=text)


def fake_embed(texts: list[str], **_: Any) -> list[list[float]]:
    return [[float(len(t)), 1.0] for t in texts]
