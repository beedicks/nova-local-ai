"""Settings for NOVA.

Every setting has a sensible default, so NOVA runs with no config file at all.
To change something, copy ``nova.example.toml`` to ``nova.toml`` and edit it.
Secrets such as API keys never go in the TOML file: they come from environment
variables or a ``.env`` file (see ``.env.example``).

Lookup order for the config file:
  1. the path passed with ``--config``
  2. ``nova.toml`` in the current folder
  3. ``~/.nova/nova.toml``
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

# Where NOVA keeps its own files (memory database, logs) unless told otherwise.
DEFAULT_HOME = Path.home() / ".nova"


@dataclass
class ModelSettings:
    """Which local models Ollama should run."""

    # Llama 3.1 supports tool calling, which the agent relies on.
    chat_model: str = "llama3.1:8b"
    # Small local model that turns text into vectors for the memory store.
    embedding_model: str = "nomic-embed-text"
    ollama_url: str = "http://localhost:11434"
    # Lower = more focused answers, higher = more creative ones.
    temperature: float = 0.3


@dataclass
class AgentSettings:
    """How the reasoning loop behaves."""

    # Hard cap on model calls per question. v0.5 had no cap, which is how
    # it ended up looping forever after it already had the answer.
    max_steps: int = 5
    # How many previous question/answer pairs NOVA keeps in short-term context.
    history_turns: int = 6
    persona: str = (
        "You are NOVA, a concise, friendly local voice assistant. "
        "Answer in a few sentences that sound natural when read aloud. "
        "Use the web_search tool for current events or facts you are unsure of. "
        "Use the recall tool when the user refers to something they told you before. "
        "Once you have enough information, answer directly instead of calling more tools."
    )


@dataclass
class SearchSettings:
    """Web search backend."""

    # "duckduckgo" needs no API key. "serpapi" needs SERPAPI_API_KEY in .env.
    provider: str = "duckduckgo"
    max_results: int = 4


@dataclass
class MemorySettings:
    """Long-term memory (a local Chroma vector database)."""

    enabled: bool = True
    path: str = str(DEFAULT_HOME / "memory")
    # Save every question and answer automatically, not only "remember ..." notes.
    auto_save: bool = False
    recall_results: int = 3


@dataclass
class VoiceSettings:
    """Wake word, speech-to-text and text-to-speech."""

    enabled: bool = True
    wake_word: str = "nova"
    # faster-whisper model size: tiny, base, small. Bigger = more accurate, slower.
    whisper_model: str = "base"
    # Part of a system voice name or language tag to prefer, for example
    # "Irish", "en-IE" or "Hazel". The first installed voice that matches is used.
    tts_voice: str = "en-IE"
    tts_rate: int = 175
    # Seconds of silence that end a spoken request.
    pause_seconds: float = 0.8
    # Longest single request NOVA will record, in seconds.
    max_phrase_seconds: float = 12.0
    greeting: str = "Greetings Dixon. NOVA is online and awaiting queries."


@dataclass
class Settings:
    """All of NOVA's settings, grouped by area."""

    model: ModelSettings = field(default_factory=ModelSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    search: SearchSettings = field(default_factory=SearchSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    log_path: str = str(DEFAULT_HOME / "nova.log")


def _apply(section: Any, values: dict[str, Any], section_name: str) -> None:
    """Copy known keys from a TOML table onto a settings dataclass.

    Unknown keys raise an error, so a typo in nova.toml is caught right away
    instead of being silently ignored.
    """
    known = {f.name: f for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"Unknown setting [{section_name}] {key!r} in config file")
        current = getattr(section, key)
        # Allow ints where floats are expected (e.g. temperature = 1).
        if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if type(value) is not type(current):
            raise ValueError(
                f"Setting [{section_name}] {key} should be {type(current).__name__}, "
                f"got {type(value).__name__}"
            )
        setattr(section, key, value)


def find_config_file(explicit: str | None = None) -> Path | None:
    """Return the config file to use, or None to run on defaults."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        return path
    for candidate in (Path("nova.toml"), DEFAULT_HOME / "nova.toml"):
        if candidate.is_file():
            return candidate
    return None


def load_settings(path: str | Path | None = None) -> Settings:
    """Build Settings from defaults, then the TOML file, then environment variables."""
    settings = Settings()
    config_file = find_config_file(str(path) if path else None)
    if config_file:
        data = tomllib.loads(config_file.read_text(encoding="utf-8"))
        for key, value in data.items():
            if key == "log_path":
                settings.log_path = str(value)
            elif isinstance(value, dict) and hasattr(settings, key):
                _apply(getattr(settings, key), value, key)
            else:
                raise ValueError(f"Unknown section {key!r} in config file")

    # A couple of handy overrides for one-off runs, e.g. NOVA_MODEL=llama3.2:3b
    if model := os.getenv("NOVA_MODEL"):
        settings.model.chat_model = model
    if url := os.getenv("OLLAMA_HOST"):
        settings.model.ollama_url = url if url.startswith("http") else f"http://{url}"
    return settings
