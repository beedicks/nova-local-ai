"""Keyword memory store, the memory tools and the web search tool."""

from nova.memory import KeywordMemory, open_memory
from nova.tools import build_tools, format_results, make_memory_tools, make_search_tool


# --- memory ---------------------------------------------------------------

def test_remember_and_recall_by_shared_words():
    mem = KeywordMemory()
    mem.remember("My dog is named Biscuit")
    mem.remember("The tradeshow in Vegas starts March 3")
    hits = mem.recall("what is my dog's name?")
    assert len(hits) >= 1 and "Biscuit" in hits[0]


def test_notes_are_date_stamped():
    mem = KeywordMemory()
    mem.remember("Favorite color is teal")
    assert mem.recall("favorite color")[0].startswith("[20")


def test_forget_removes_best_match_only():
    mem = KeywordMemory()
    mem.remember("Parking spot is level 3")
    mem.remember("Wifi password lives in the binder")
    removed = mem.forget("parking spot")
    assert removed and "level 3" in removed
    assert mem.count() == 1


def test_forget_with_no_match_returns_none():
    mem = KeywordMemory()
    mem.remember("Something unrelated")
    assert mem.forget("zebra") is None
    assert mem.count() == 1


def test_keyword_memory_persists_to_disk(tmp_path):
    KeywordMemory(tmp_path).remember("Coffee order is a cortado")
    assert "cortado" in KeywordMemory(tmp_path).recall("coffee order")[0]


def test_open_memory_respects_disabled(settings):
    settings.memory.enabled = False
    assert open_memory(settings.memory, settings.model) is None


# --- memory tools ---------------------------------------------------------

def test_memory_tools_round_trip():
    mem = KeywordMemory()
    recall, remember = make_memory_tools(mem, k=3)
    assert remember.invoke({"note": "Load-in at the Orlando show is 6 AM"}) == "Saved to memory."
    assert "6 AM" in recall.invoke({"query": "Orlando load-in"})
    assert "Nothing related" in recall.invoke({"query": "zebra"})


# --- web search -----------------------------------------------------------

def test_search_tool_formats_results(settings):
    fake = {"duckduckgo": lambda q, n: [{"title": "Ollama", "body": "Run LLMs locally", "url": "https://ollama.com"}]}
    tool = make_search_tool(settings, providers=fake)
    out = tool.invoke({"query": "ollama"})
    assert "1. Ollama" in out and "https://ollama.com" in out


def test_search_failure_becomes_a_message_not_a_crash(settings):
    def offline(q, n):
        raise ConnectionError("no network")
    tool = make_search_tool(settings, providers={"duckduckgo": offline})
    assert tool.invoke({"query": "x"}).startswith("Search failed")


def test_unknown_search_provider_is_rejected(settings):
    settings.search.provider = "altavista"
    try:
        make_search_tool(settings)
    except ValueError as exc:
        assert "altavista" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_serpapi_without_key_fails_cleanly(settings, monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    settings.search.provider = "serpapi"
    assert "SERPAPI_API_KEY" in make_search_tool(settings).invoke({"query": "x"})


def test_format_results_empty():
    assert format_results([]) == "No results found."


def test_build_tools_lists_search_and_memory(settings):
    names = [t.name for t in build_tools(settings, KeywordMemory())]
    assert names == ["web_search", "recall", "remember"]
    assert [t.name for t in build_tools(settings, None)] == ["web_search"]
