# NOVA: Neural Operational Virtual Assistant

[![CI](https://github.com/beedicks/nova-local-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/beedicks/nova-local-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A local AI voice assistant. NOVA runs a large language model on your own PC through [Ollama](https://ollama.com), so everyday questions don't go through a cloud AI service. Say "NOVA" and ask a question. It decides on its own whether to search the web or check its long-term memory, then answers out loud.

```text
You:  Nova, what's the tallest mountain in Colorado?
NOVA: (searches the web) Mount Elbert, in the Sawatch Range.
You:  Nova, remember that the Orlando load-in is at 6 AM.
NOVA: Got it. I'll remember that.
You:  Nova, what time is load-in in Orlando?
NOVA: (checks memory) Load-in in Orlando is at 6 AM.
```

## Features

- **Runs locally.** The chat model (Llama 3.1 by default), the embedding model and speech-to-text all run on your machine. The only thing that leaves it is the text of a web search when NOVA decides it needs one.
- **Tool-using agent.** NOVA uses the model's built-in tool calling to pick between **web search** (DuckDuckGo, free, no API key; SerpAPI optional) and **long-term memory**. A step cap guarantees it always finishes with an answer.
- **Long-term memory.** You can say "remember …" and "forget …". Notes are stored in a local Chroma vector database and found by meaning, not exact words. A no-dependency keyword store is used if Chroma isn't installed.
- **Hands-free voice.** NOVA listens for a wake word, transcribes your speech locally with faster-whisper and answers out loud with your system's voices. You can say the wake word and the question in one sentence.
- **Text mode.** Run `nova --text` to type instead. Say or type "voice mode" or "text mode" to switch at any time.
- **One settings file.** The model, voice, wake word, search provider and memory settings live in `nova.toml`, and API keys go in `.env`.
- **Starts with Windows.** Run `nova --install-startup` once and NOVA launches each time you sign in.
- **Self-check.** `nova --check` tells you exactly what's missing: Ollama, models, search or audio packages.

## How it works

```mermaid
flowchart LR
    Mic[Microphone] -->|audio| STT[faster-whisper<br/>speech-to-text]
    STT -->|"Nova, ..."| Wake{Wake word?}
    Wake -->|request| Agent
    Keyboard -->|--text mode| Agent
    subgraph Agent [NOVA agent loop, max 5 steps]
        LLM[Llama 3.1 via Ollama] -->|tool call| Tools
        Tools -->|result| LLM
    end
    Tools --> Search[web_search<br/>DuckDuckGo / SerpAPI]
    Tools --> Recall[recall / remember]
    Recall <--> Chroma[(Chroma memory<br/>nomic-embed-text)]
    Agent -->|answer| TTS[pyttsx3<br/>text-to-speech]
    TTS --> Speaker
```

For a file-by-file walkthrough, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Requirements

- Windows 10/11, macOS or Linux (Windows is the main target; start-at-sign-in is Windows-only)
- Python 3.11 or newer
- [Ollama](https://ollama.com) installed and running
- About 6 GB of free RAM for the default 8B model (use `llama3.2:3b` on smaller machines)
- A microphone and speakers for voice mode

## Installation

```powershell
# 1. Get the models (one time)
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 2. Get NOVA
git clone https://github.com/beedicks/nova-local-ai.git
cd nova-local-ai
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

# 3. Install with voice and semantic memory
pip install -e ".[voice,memory]"

# 4. Check everything is in place
nova --check
```

If `PyAudio` fails to install on Windows, run `pip install pipwin` and then `pipwin install pyaudio`, or install a prebuilt wheel that matches your Python version.

**An Irish voice (or any other).** NOVA uses the voices installed in Windows. Go to *Settings → Time & language → Speech → Add voices*, add *English (Ireland)*, and keep `tts_voice = "en-IE"` in `nova.toml`.

## Usage

```powershell
nova                      # voice mode: say "Nova, <question>"
nova --text               # type instead of talking
nova --config my.toml     # use a specific settings file
nova --check              # diagnose your setup
nova --install-startup    # start NOVA when you sign in to Windows
nova --remove-startup     # undo that
```

Built-in commands work in both modes:

| Say or type | What happens |
| --- | --- |
| `remember <fact>` | Saves a note to long-term memory |
| `forget <topic>` | Deletes the closest matching note |
| `new chat` | Clears the current conversation (memory is kept) |
| `text mode` / `voice mode` | Switches input method |
| `exit` | Shuts NOVA down |

## Configuration

Copy [`nova.example.toml`](nova.example.toml) to `nova.toml` (or to `%USERPROFILE%\.nova\nova.toml`) and change what you need. Every setting is optional. Common changes:

| Setting | Default | Notes |
| --- | --- | --- |
| `[model] chat_model` | `llama3.1:8b` | Any Ollama model with tool calling |
| `[agent] max_steps` | `5` | Most model calls per question |
| `[search] provider` | `duckduckgo` | `serpapi` needs `SERPAPI_API_KEY` in `.env` |
| `[memory] auto_save` | `false` | `true` saves every Q&A, not just "remember" notes |
| `[voice] wake_word` | `nova` | The word that starts a request |
| `[voice] whisper_model` | `base` | `tiny` is faster, `small` is more accurate |
| `[voice] tts_voice` | `en-IE` | Part of a voice name or language tag |

API keys and one-off overrides go in a `.env` file (see [`.env.example`](.env.example)). `.env` and `nova.toml` are git-ignored, so keys never get committed.

## Development

```powershell
pip install -e ".[dev]"
python -m pytest -q          # 49 tests, no Ollama or microphone needed
python -m pyflakes nova tests
```

The tests replace the model with a scripted fake, so they check the agent loop (including the step cap), the tools, memory, settings, wake-word matching and the startup task without any downloads. GitHub Actions runs them on Python 3.11, 3.12 and 3.13 for every push.

## Project history

NOVA started in May 2025 as a single-file prototype (v0.5, kept in [`legacy/v0.5`](legacy/v0.5) with its [known issues](legacy/v0.5/known-issues.txt)). v1.0 is a rebuild that fixes every issue on that list. See [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) © Brian Dixon
