"""The reasoning loop: question in, answer out.

How one question is handled:

1. Build the message list: NOVA's persona, recent conversation, the new question.
2. Ask the model. It either answers, or asks to call one or more tools.
3. If it asked for tools, run them, add their results to the messages, and go
   back to step 2.
4. Stop when the model answers, or after ``max_steps`` model calls. At the cap,
   NOVA asks the model one last time *without* tools, so it has to answer from
   what it has gathered.

v0.5 used LangChain's old text-parsing ReAct agent with no step cap. When the
model's output didn't match the expected text format, the agent kept re-asking
forever, even after it had the answer. Llama 3.1's built-in tool calling plus
the cap above remove that failure mode.
"""

from __future__ import annotations

import logging
from collections import deque

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

log = logging.getLogger(__name__)

FINAL_NUDGE = (
    "You have used all your tool calls for this question. "
    "Answer the user now using what you already have."
)


class NovaAgent:
    """Answers questions with a chat model that can call tools."""

    def __init__(self, llm: BaseChatModel, tools: list[BaseTool], persona: str,
                 max_steps: int = 5, history_turns: int = 6):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        # The same model, told which tools exist so it can request them.
        self.llm_with_tools = llm.bind_tools(tools) if tools else llm
        self.persona = persona
        self.max_steps = max_steps
        # Short-term memory: the last few (question, answer) pairs.
        self.history: deque[tuple[str, str]] = deque(maxlen=history_turns)
        # Number of model calls the last answer took; handy for tests and logs.
        self.last_steps = 0

    def _messages(self, question: str) -> list[BaseMessage]:
        messages: list[BaseMessage] = [SystemMessage(self.persona)]
        for asked, answered in self.history:
            messages += [HumanMessage(asked), AIMessage(answered)]
        messages.append(HumanMessage(question))
        return messages

    def _run_tool(self, call: dict) -> ToolMessage:
        """Run one tool call from the model and wrap the result for the model."""
        name, args = call["name"], call.get("args", {})
        tool = self.tools.get(name)
        if tool is None:
            output = f"There is no tool named {name!r}. Available: {', '.join(self.tools)}."
        else:
            try:
                output = str(tool.invoke(args))
            except Exception as exc:
                output = f"The {name} tool failed: {exc}"
        log.info("tool %s(%s) -> %.200s", name, args, output)
        return ToolMessage(content=output, tool_call_id=call["id"], name=name)

    def ask(self, question: str) -> str:
        """Answer one question and remember the exchange for follow-ups."""
        question = question.strip()
        if not question:
            return ""
        messages = self._messages(question)
        answer = None

        for step in range(1, self.max_steps + 1):
            self.last_steps = step
            reply = self.llm_with_tools.invoke(messages)
            messages.append(reply)
            calls = getattr(reply, "tool_calls", None) or []
            if not calls:
                answer = str(reply.content).strip()
                break
            for call in calls:
                messages.append(self._run_tool(call))
        else:
            # Hit the step cap while the model still wanted tools: one final
            # call to the plain model (no tools bound) forces a text answer.
            messages.append(HumanMessage(FINAL_NUDGE))
            answer = str(self.llm.invoke(messages).content).strip()
            log.warning("step cap (%d) reached for: %s", self.max_steps, question)

        answer = answer or "Sorry, I couldn't come up with an answer to that."
        self.history.append((question, answer))
        return answer

    def reset(self) -> None:
        """Forget the current conversation (long-term memory is untouched)."""
        self.history.clear()
