# Changelog

## 1.0.0 (2026-12)

A rebuild of the v0.5 prototype into an installable package. Every issue on the v0.5 known-issues list is fixed.

### Fixed
- **Infinite loop after answering** (v0.5: "text queries arrive at the right answer, then get stuck in an infinite loop"). Replaced the text-parsing ReAct agent with native tool calling and a hard step cap that forces a final answer.
- **Voice recognized but never searched** (v0.5: "recognizes voice, but doesn't actually search when I'm done speaking"). The request is now taken from the same sentence as the wake word, instead of waiting for a second sentence.
- **Outdated modules** (v0.5: "deprecated ollama/llama3/llama2 modules"). Moved to `langchain-ollama`'s `ChatOllama` and `OllamaEmbeddings` and the current `langchain-chroma`.
- **Startup batch file not working.** Replaced the batch file and NSSM service with `nova --install-startup`, a Task Scheduler log-on task that can use the microphone and speakers.
- **Hard-to-read output.** The terminal display now uses rich, and debug output goes to a log file.
- **Memory never worked.** v0.5 created `OllamaEmbeddings()` without a model; memory now uses `nomic-embed-text` explicitly.
- **API key in source code.** Keys now come from `.env` only.

### Added
- Free web search through DuckDuckGo (SerpAPI is still supported)
- Local speech-to-text with faster-whisper; the wake word and request can be said in one sentence
- `remember`, `forget` and `new chat` commands
- `nova.toml` settings with validation, plus `nova --check` diagnostics
- Switching between text mode and voice mode at runtime
- A pytest suite (49 tests) and GitHub Actions CI on Python 3.11 to 3.13

## 0.5 (2025-05-06)

The first working prototype: Llama 3 through Ollama, a LangChain agent with SerpAPI search and Chroma memory, a wake word, speech in and out, and a startup batch file. Kept in `legacy/v0.5`.
