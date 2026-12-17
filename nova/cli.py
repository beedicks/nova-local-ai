"""Command-line entry point: ``nova`` (or ``python -m nova``).

    nova                     voice mode (falls back to typing if no mic setup)
    nova --text              typing only
    nova --check             test Ollama, models, search and voice, then exit
    nova --install-startup   start NOVA when you sign in to Windows
    nova --remove-startup    undo that
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from rich.markup import escape

from . import __version__, startup, ui
from .agent import NovaAgent
from .config import Settings, load_settings
from .memory import MemoryStore, open_memory
from .tools import build_tools

log = logging.getLogger("nova")

EXIT_WORDS = {"exit", "quit", "shutdown", "goodbye", "stop"}


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def setup_logging(log_path: str) -> None:
    """Log to a file (not the screen) so the conversation stays readable."""
    path = Path(log_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=path, level=logging.INFO, encoding="utf-8",
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def ollama_models(url: str) -> list[str]:
    """Names of the models Ollama has downloaded. Raises if Ollama isn't running."""
    with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=5) as response:
        return [m["name"] for m in json.load(response).get("models", [])]


def has_model(installed: list[str], wanted: str) -> bool:
    """True if a model is pulled. 'nomic-embed-text' matches 'nomic-embed-text:latest'."""
    wanted_full = wanted if ":" in wanted else f"{wanted}:latest"
    return wanted in installed or wanted_full in installed


def build_agent(settings: Settings, memory: MemoryStore | None) -> NovaAgent:
    from langchain_ollama import ChatOllama

    llm = ChatOllama(
        model=settings.model.chat_model,
        base_url=settings.model.ollama_url,
        temperature=settings.model.temperature,
    )
    return NovaAgent(
        llm, build_tools(settings, memory), settings.agent.persona,
        max_steps=settings.agent.max_steps, history_turns=settings.agent.history_turns,
    )


# ---------------------------------------------------------------------------
# Built-in commands (handled without the model)
# ---------------------------------------------------------------------------

def handle_command(text: str, agent: NovaAgent, memory: MemoryStore | None) -> str | None:
    """Run a built-in command and return NOVA's reply, or None if it isn't one."""
    lowered = text.lower().strip().rstrip(".!")
    for prefix in ("remember that ", "remember "):
        if lowered.startswith(prefix):
            if memory is None:
                return "Memory is turned off in my settings."
            memory.remember(text.strip()[len(prefix):].rstrip(".!"))
            return "Got it. I'll remember that."
    for prefix in ("forget about ", "forget that ", "forget "):
        if lowered.startswith(prefix):
            if memory is None:
                return "Memory is turned off in my settings."
            removed = memory.forget(text.strip()[len(prefix):])
            return f"Forgotten: {removed}" if removed else "I couldn't find anything like that in memory."
    if lowered in {"new chat", "new conversation", "reset"}:
        agent.reset()
        return "Starting a fresh conversation."
    return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_loop(agent: NovaAgent, memory: MemoryStore | None, settings: Settings,
             get_input: Callable[[], str], respond: Callable[[str], None]) -> None:
    """Read requests and answer them until the user says exit.

    ``get_input`` and ``respond`` are passed in so the same loop serves typing,
    voice, and the tests.
    """
    while True:
        try:
            text = get_input().strip()
        except (EOFError, KeyboardInterrupt):
            respond("Shutting down.")
            return
        if not text:
            continue
        lowered = text.lower().strip(" .!")
        if lowered in EXIT_WORDS:
            respond("Shutting down. Goodbye.")
            return
        if lowered in {"text mode", "voice mode"}:
            # The caller swaps input methods; signal it by raising.
            raise ModeSwitch(lowered.split()[0])

        reply = handle_command(text, agent, memory)
        if reply is None:
            try:
                with ui.thinking():
                    reply = agent.ask(text)
            except Exception as exc:  # most often: Ollama isn't running
                log.exception("ask failed")
                reply = f"I hit an error talking to the model: {exc}"
            if memory is not None and settings.memory.auto_save:
                memory.remember(f"Q: {text} A: {reply}")
        respond(reply)


class ModeSwitch(Exception):
    """Raised inside the loop to switch between 'text' and 'voice' input."""

    def __init__(self, mode: str):
        super().__init__(mode)
        self.mode = mode


def start_voice(settings: Settings):
    """Load microphone + speech models. Returns (listener, speaker) or raises."""
    from .voice import Listener, Speaker

    ui.info("Loading speech models (the first run downloads them)...")
    return Listener(settings.voice), Speaker(settings.voice)


def run_check(settings: Settings) -> int:
    """Diagnose the setup and print what to fix. Returns an exit code."""
    ok = True

    def line(good: bool, label: str, fix: str = "") -> None:
        nonlocal ok
        ok = ok and good
        mark = "[green]OK  [/]" if good else "[red]FAIL[/]"
        # escape() stops text like ".[voice,memory]" being read as rich markup.
        detail = f"  [dim]-> {escape(fix)}[/]" if not good and fix else ""
        ui.console.print(f"{mark} {escape(label)}{detail}")

    try:
        installed = ollama_models(settings.model.ollama_url)
        line(True, f"Ollama is running at {settings.model.ollama_url}")
        for model in (settings.model.chat_model, settings.model.embedding_model):
            line(has_model(installed, model), f"Model {model} is downloaded", f"run: ollama pull {model}")
    except Exception:
        line(False, "Ollama is running", "install from ollama.com and start it")

    try:
        result = build_tools(settings, None)[0].invoke({"query": "Ollama local LLM"})
        line(not result.startswith("Search failed"), f"Web search ({settings.search.provider})", result[:120])
    except Exception as exc:
        line(False, "Web search", str(exc))

    for package, label in (("speech_recognition", "SpeechRecognition"), ("pyaudio", "PyAudio"),
                           ("faster_whisper", "faster-whisper"), ("pyttsx3", "pyttsx3"),
                           ("langchain_chroma", "langchain-chroma")):
        try:
            __import__(package)
            line(True, f"{label} installed")
        except ImportError:
            line(False, f"{label} installed", 'pip install -e ".[voice,memory]"')
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova", description="NOVA local AI voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of talking")
    parser.add_argument("--config", help="path to a nova.toml settings file")
    parser.add_argument("--check", action="store_true", help="check the setup and exit")
    parser.add_argument("--install-startup", action="store_true", help="start NOVA at Windows log-on")
    parser.add_argument("--remove-startup", action="store_true", help="stop starting NOVA at log-on")
    parser.add_argument("--version", action="version", version=f"NOVA {__version__}")
    args = parser.parse_args(argv)

    load_dotenv()  # API keys and overrides from a .env file, if there is one
    try:
        settings = load_settings(args.config)
    except (ValueError, FileNotFoundError) as exc:
        ui.error(str(exc))
        return 2
    setup_logging(settings.log_path)

    if args.install_startup or args.remove_startup:
        try:
            if args.install_startup:
                startup.install("--text" if args.text else "")
                ui.info(f"NOVA will start when you sign in (task: {startup.TASK_NAME}).")
            else:
                startup.remove()
                ui.info("NOVA will no longer start at sign-in.")
            return 0
        except RuntimeError as exc:
            ui.error(str(exc))
            return 1
    if args.check:
        return run_check(settings)

    memory = open_memory(settings.memory, settings.model)
    agent = build_agent(settings, memory)

    mode = "text" if args.text or not settings.voice.enabled else "voice"
    listener = speaker = None
    while True:
        if mode == "voice" and listener is None:
            try:
                listener, speaker = start_voice(settings)
            except Exception as exc:
                ui.error(f"Voice isn't available ({exc}). Switching to text mode.")
                log.exception("voice start failed")
                mode = "text"

        ui.banner(mode, settings.model.chat_model)
        if mode == "voice":
            ui.info(f'Say "{settings.voice.wake_word.title()}" followed by your question.')
            speaker.say(settings.voice.greeting)

            def get_input() -> str:
                ui.info("Listening for the wake word...")
                text = listener.wait_for_request()
                if text:
                    ui.user(text)
                return text

            def respond(text: str) -> None:
                ui.nova(text)
                speaker.say(text)
        else:
            ui.nova(settings.voice.greeting)
            get_input, respond = ui.ask, ui.nova

        try:
            run_loop(agent, memory, settings, get_input, respond)
            return 0
        except ModeSwitch as switch:
            mode = switch.mode


if __name__ == "__main__":
    sys.exit(main())
