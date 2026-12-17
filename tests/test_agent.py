"""The reasoning loop: tool calls, the step cap, and conversation history."""

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from nova.agent import FINAL_NUDGE, NovaAgent
from tests.conftest import ScriptedLLM, tool_call


def _echo_tool():
    def echo(text: str) -> str:
        """Repeat the text back."""
        return f"echo: {text}"
    return StructuredTool.from_function(echo)


def make_agent(llm, tools=None, max_steps=5):
    return NovaAgent(llm, tools if tools is not None else [_echo_tool()],
                     persona="You are NOVA.", max_steps=max_steps)


def test_plain_answer_takes_one_step():
    llm = ScriptedLLM([AIMessage("Paris.")])
    agent = make_agent(llm)
    assert agent.ask("Capital of France?") == "Paris."
    assert agent.last_steps == 1


def test_tool_result_is_fed_back_to_the_model():
    llm = ScriptedLLM([tool_call("echo", {"text": "hi"}), AIMessage("Done.")])
    agent = make_agent(llm)
    assert agent.ask("Say hi") == "Done."
    # The second model call must include the tool's output.
    tool_msgs = [m for m in llm.calls[1] if isinstance(m, ToolMessage)]
    assert tool_msgs and tool_msgs[0].content == "echo: hi"


class LoopingLLM(ScriptedLLM):
    """With tools bound it always asks for another tool call, forever (the v0.5
    infinite-loop bug). Without tools it can only answer in text, like a real model."""

    def bind_tools(self, tools):
        outer = self

        class WithTools:
            def invoke(self, messages):
                outer.calls.append(list(messages))
                return tool_call("echo", {"text": "again"}, f"c{len(outer.calls)}")
        return WithTools()


def test_step_cap_stops_a_runaway_loop():
    llm = LoopingLLM([], final="Here is what I found.")
    agent = make_agent(llm, max_steps=3)
    answer = agent.ask("Loop forever")
    assert answer == "Here is what I found."
    # 3 tool-enabled calls + 1 final forced answer, then it stops.
    assert len(llm.calls) == 4
    assert llm.calls[-1][-1].content == FINAL_NUDGE


def test_unknown_tool_is_reported_not_crashed():
    llm = ScriptedLLM([tool_call("nope", {}), AIMessage("Okay.")])
    agent = make_agent(llm)
    assert agent.ask("Use a missing tool") == "Okay."
    tool_msg = [m for m in llm.calls[1] if isinstance(m, ToolMessage)][0]
    assert "no tool named 'nope'" in tool_msg.content


def test_failing_tool_is_reported_not_crashed():
    def broken(text: str) -> str:
        """Always fails."""
        raise RuntimeError("boom")
    llm = ScriptedLLM([tool_call("broken", {"text": "x"}), AIMessage("Recovered.")])
    agent = make_agent(llm, tools=[StructuredTool.from_function(broken)])
    assert agent.ask("Try it") == "Recovered."
    tool_msg = [m for m in llm.calls[1] if isinstance(m, ToolMessage)][0]
    assert "failed" in tool_msg.content and "boom" in tool_msg.content


def test_history_is_kept_and_can_be_reset():
    llm = ScriptedLLM([AIMessage("Hi Dixon."), AIMessage("You said hello.")])
    agent = make_agent(llm)
    agent.ask("Hello")
    agent.ask("What did I say?")
    contents = [m.content for m in llm.calls[1]]
    assert "Hello" in contents and "Hi Dixon." in contents
    agent.reset()
    assert not agent.history


def test_empty_model_reply_gets_a_fallback():
    agent = make_agent(ScriptedLLM([AIMessage("")]))
    assert "couldn't" in agent.ask("???")


def test_blank_question_is_ignored():
    llm = ScriptedLLM([])
    assert make_agent(llm).ask("   ") == ""
    assert llm.calls == []


def test_tools_are_bound_to_the_model():
    llm = ScriptedLLM([AIMessage("ok")])
    make_agent(llm)
    assert [t.name for t in llm.bound_tools] == ["echo"]
