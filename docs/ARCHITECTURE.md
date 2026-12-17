# NOVA architecture

This page explains how the pieces fit together and why they were built this way.

## Layout

```text
nova/
  cli.py       entry point: arguments, startup, the main input/answer loop
  agent.py     the reasoning loop (model <-> tools, with a step cap)
  tools.py     web_search, recall and remember, exposed to the model
  memory.py    long-term memory: Chroma (semantic) or keyword (fallback)
  voice.py     microphone, faster-whisper STT, wake word, pyttsx3 TTS
  config.py    settings dataclasses, nova.toml loading, env overrides
  startup.py   Windows Task Scheduler log-on task
  ui.py        terminal output with rich
tests/         pytest suite; the model, mic and network are all faked
legacy/v0.5/   the original May 2025 prototype, kept for reference
```

## A request, start to finish

1. **Input.** In voice mode, `voice.Listener.hear()` records until you pause, and faster-whisper turns the audio into text. `split_wake_word()` checks for "Nova" (plus common mishearings such as "no va") and takes the rest of the sentence as the request. If you only said the wake word, NOVA listens once more for the question. In text mode, input comes from the keyboard.
2. **Built-in commands.** `cli.handle_command()` handles `remember`, `forget` and `new chat` directly, with no model call. This is fast and predictable.
3. **Agent loop.** Anything else goes to `NovaAgent.ask()`:
   - the messages are NOVA's persona (system prompt), the last few exchanges, and the new question
   - the model (with tools bound) either answers or returns tool calls
   - each tool call is run, and the result goes back to the model as a `ToolMessage`
   - this repeats up to `max_steps` times. If the model still wants tools at the cap, NOVA makes one final call to the model *without* tools, which can only answer in text
4. **Output.** The answer is printed and, in voice mode, spoken by `voice.Speaker`.

## Design decisions

**Native tool calling instead of a ReAct text parser.** v0.5 used LangChain's `initialize_agent(ZERO_SHOT_REACT_DESCRIPTION)`, which reads the model's free-form text and looks for lines like `Action:` and `Final Answer:`. Local models drift from that format, and the agent had no step limit, so it kept looping even after it had the answer. Llama 3.1 returns structured tool calls instead. The loop in `agent.py` is about 40 lines, easy to read and easy to test.

**A hard step cap with a forced final answer.** A local model can sometimes want "just one more search" forever. The cap bounds cost and latency, and the tool-free final call guarantees an answer.

**Tool errors become messages, not crashes.** If search is offline or a tool raises, the model receives a short error text and can still answer from its own knowledge, saying that search was unavailable.

**Local speech-to-text.** v0.5 sent audio to Google's free recognizer. faster-whisper (`base`, int8 on CPU) keeps audio on the machine and works offline.

**Wake word by transcription.** Off-the-shelf wake-word engines ship a fixed set of words ("hey jarvis", "alexa"). A custom "Nova" model would need training data. NOVA instead transcribes each short phrase locally and matches the word, including common mishearings. This works with any wake word you set in `nova.toml`. The trade-off is that it uses more CPU than a dedicated wake-word model.

**Task Scheduler instead of a Windows service.** Services run in session 0, which has no access to the signed-in user's microphone and speakers. That is why v0.5's NSSM service never worked for voice. A log-on task runs in your own session.

**Two memory backends behind one interface.** `ChromaMemory` gives real semantic recall using `nomic-embed-text`. `KeywordMemory` needs nothing installed, so NOVA still works with no extras, and the tests can check memory without Chroma or Ollama. `ChromaMemory.forget()` deletes only when the best match is close enough (`FORGET_MAX_DISTANCE`), so a vague "forget that" can't remove an unrelated note.

**Settings validation.** `config.py` rejects unknown keys and wrong types in `nova.toml`, so a typo shows up as a clear error at startup instead of a setting that is silently ignored.

## Testing approach

`tests/conftest.py` provides `ScriptedLLM`, a stand-in chat model that plays back fixed replies, including tool calls. This lets the tests cover:

- a plain answer, a tool round trip, unknown and failing tools
- the runaway-loop case: a model that always asks for another tool stops after `max_steps` and still answers
- memory store/recall/forget, persistence, and the memory tools
- the search tool's formatting, failures and provider selection
- settings defaults, overrides, typo and type errors, and environment overrides
- the command loop, auto-save and model errors
- wake-word matching and voice selection
- the exact `schtasks` command for start-at-sign-in

The voice classes and `ChromaMemory` talk to hardware and real models, so they are kept thin and checked by hand with `nova --check` and a real session.
