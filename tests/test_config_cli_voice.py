"""Settings loading, the command loop, wake-word matching and Windows startup."""

import pytest
from langchain_core.messages import AIMessage

from nova import startup
from nova.agent import NovaAgent
from nova.cli import EXIT_WORDS, ModeSwitch, handle_command, has_model, run_loop
from nova.config import load_settings
from nova.memory import KeywordMemory
from nova.voice import pick_voice, split_wake_word
from tests.conftest import ScriptedLLM


# --- config ---------------------------------------------------------------

def test_defaults_without_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NOVA_MODEL", raising=False)
    s = load_settings()
    assert s.model.chat_model == "llama3.1:8b"
    assert s.agent.max_steps == 5


def test_toml_overrides(tmp_path):
    cfg = tmp_path / "nova.toml"
    cfg.write_text('[model]\nchat_model = "llama3.2:3b"\ntemperature = 1\n'
                   '[voice]\ntts_voice = "Hazel"\n')
    s = load_settings(cfg)
    assert s.model.chat_model == "llama3.2:3b"
    assert s.model.temperature == 1.0
    assert s.voice.tts_voice == "Hazel"


def test_typo_in_config_is_reported(tmp_path):
    cfg = tmp_path / "nova.toml"
    cfg.write_text("[model]\nchat_modle = 'x'\n")
    with pytest.raises(ValueError, match="chat_modle"):
        load_settings(cfg)


def test_wrong_type_in_config_is_reported(tmp_path):
    cfg = tmp_path / "nova.toml"
    cfg.write_text("[agent]\nmax_steps = 'five'\n")
    with pytest.raises(ValueError, match="max_steps"):
        load_settings(cfg)


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOVA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    s = load_settings()
    assert s.model.chat_model == "qwen2.5:7b"
    assert s.model.ollama_url == "http://127.0.0.1:11434"


def test_has_model_matches_latest_tag():
    assert has_model(["nomic-embed-text:latest"], "nomic-embed-text")
    assert has_model(["llama3.1:8b"], "llama3.1:8b")
    assert not has_model(["llama3:latest"], "llama3.1:8b")


# --- commands and the main loop -------------------------------------------

def _agent(replies=None):
    return NovaAgent(ScriptedLLM(replies or []), [], persona="NOVA")


def test_remember_and_forget_commands():
    mem = KeywordMemory()
    agent = _agent()
    assert "remember" in handle_command("Remember that the van key is in drawer 2.", agent, mem)
    assert mem.count() == 1
    assert "drawer 2" in handle_command("forget the van key", agent, mem)
    assert mem.count() == 0


def test_commands_when_memory_is_off():
    assert "turned off" in handle_command("remember x", _agent(), None)


def test_normal_question_is_not_a_command():
    assert handle_command("What's the capital of Peru?", _agent(), KeywordMemory()) is None


def test_loop_answers_then_exits(settings):
    agent = _agent([AIMessage("Lima.")])
    inputs = iter(["What's the capital of Peru?", "exit"])
    replies = []
    run_loop(agent, None, settings, lambda: next(inputs), replies.append)
    assert replies == ["Lima.", "Shutting down. Goodbye."]


def test_loop_auto_saves_when_enabled(settings):
    settings.memory.auto_save = True
    mem = KeywordMemory()
    inputs = iter(["Capital of Peru?", "quit"])
    run_loop(_agent([AIMessage("Lima.")]), mem, settings, lambda: next(inputs), lambda r: None)
    assert "Lima" in mem.recall("capital peru")[0]


def test_loop_reports_model_errors(settings):
    class Broken(ScriptedLLM):
        def invoke(self, messages):
            raise ConnectionError("Ollama not running")
    agent = NovaAgent(Broken([]), [], persona="NOVA")
    inputs = iter(["hello", "exit"])
    replies = []
    run_loop(agent, None, settings, lambda: next(inputs), replies.append)
    assert "Ollama not running" in replies[0]


def test_mode_switch_is_signalled(settings):
    inputs = iter(["voice mode"])
    with pytest.raises(ModeSwitch) as info:
        run_loop(_agent(), None, settings, lambda: next(inputs), lambda r: None)
    assert info.value.mode == "voice"


def test_exit_words():
    assert {"exit", "quit"} <= EXIT_WORDS


# --- wake word ------------------------------------------------------------

@pytest.mark.parametrize("heard, expected", [
    ("Nova, what's the weather?", "what's the weather?"),
    ("hey nova set a reminder", "set a reminder"),
    ("Okay Nova. Who won the game", "Who won the game"),
    ("Nova.", ""),
    ("No va, tell me a joke", "tell me a joke"),
])
def test_wake_word_found(heard, expected):
    assert split_wake_word(heard, "nova") == (True, expected)


@pytest.mark.parametrize("heard", ["what's the weather", "casanova was here", ""])
def test_wake_word_not_found(heard):
    assert split_wake_word(heard, "nova")[0] is False


def test_pick_voice_prefers_matching_language():
    class V:
        def __init__(self, name, vid, languages):
            self.name, self.id, self.languages = name, vid, languages
    voices = [V("David", "en-US-David", ["en-us"]), V("Hazel", "en-IE-Hazel", ["en_IE"])]
    assert pick_voice(voices, "en-IE").name == "Hazel"
    assert pick_voice(voices, "Irish") is None


# --- Windows startup ------------------------------------------------------

def test_startup_task_runs_at_logon_without_admin():
    args = startup.install_args(python_exe=r"C:\Python311\python.exe")
    assert args[:3] == ["schtasks", "/Create", "/F"]
    assert "ONLOGON" in args and "LIMITED" in args
    command = args[args.index("/TR") + 1]
    assert r'"C:\Python311\python.exe" -m nova' in command


def test_startup_text_mode_flag():
    assert startup.task_command("py.exe", "--text").endswith("-m nova --text")


def test_startup_refuses_off_windows(monkeypatch):
    monkeypatch.setattr(startup.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="Windows"):
        startup.install()


def test_voice_docstring_examples():
    import doctest
    import nova.voice
    assert doctest.testmod(nova.voice).failed == 0
