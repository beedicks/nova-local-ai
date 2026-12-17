# NOVA: Neural Operational Virtual Assistant

A local AI voice assistant for Windows. NOVA runs a large language model on your own PC through [Ollama](https://ollama.com), so everyday questions and trivia don't need a cloud AI service. It can search the web when it needs to, remembers past conversations in a local vector store, and talks back.

> **Status:** this repo holds the original v0.5 prototype (May 2025). A v1 rebuild is in progress. See [docs/v0.5-known-issues.txt](docs/v0.5-known-issues.txt) for what v0.5 still gets wrong.

## What v0.5 does

- Runs Llama 3 locally through Ollama
- Uses a LangChain agent that picks between a web search tool (SerpAPI) and a memory tool
- Stores conversations in a local Chroma vector database and pulls them back as context
- Listens for the wake word "NOVA", turns speech into text, and answers out loud with text-to-speech
- Falls back to typed input when no microphone is available
- Starts from a batch script that launches Ollama first, waits for it, then starts NOVA

## Built with

Python, Ollama, Llama 3, LangChain, ChromaDB, SpeechRecognition, pyttsx3, SerpAPI

## Setup (v0.5)

1. Install [Ollama](https://ollama.com) and pull the model: `ollama pull llama3`
2. Install the Python packages listed at the top of `nova_assistant.py`
3. Create a `.env` file next to the script containing `SERPAPI_API_KEY=your_key`
4. Run `python nova_assistant.py`, or use `start_nova.bat` after editing its paths to match your PC
