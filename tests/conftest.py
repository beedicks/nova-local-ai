"""Shared test helpers.

The tests never start Ollama, touch the network or open a microphone.
``ScriptedLLM`` stands in for the chat model: it plays back a fixed list of
replies, so each test controls exactly what the "model" says.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from nova.config import Settings


class ScriptedLLM:
    """Fake chat model that returns pre-written replies in order."""

    def __init__(self, replies: list[AIMessage], final: str = "Final answer."):
        self.replies = list(replies)
        self.final = final          # what the un-tooled model says at the step cap
        self.calls: list[list] = []  # every message list the model was shown
        self.bound_tools: list = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if self.replies:
            return self.replies.pop(0)
        return AIMessage(self.final)


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    """An AI message that asks to call one tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Default settings pointed at a throwaway folder."""
    s = Settings()
    s.memory.path = str(tmp_path / "memory")
    s.log_path = str(tmp_path / "nova.log")
    return s
