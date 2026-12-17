"""Tools the language model can call while answering.

Each tool is a plain Python function wrapped with LangChain's ``StructuredTool``
so the model sees its name, description and arguments. The model decides when
to call one; the agent (``agent.py``) runs it and hands back the result.
"""

from __future__ import annotations

import os
from typing import Callable

from langchain_core.tools import BaseTool, StructuredTool

from .config import Settings
from .memory import MemoryStore


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------

def _duckduckgo(query: str, max_results: int) -> list[dict]:
    """Search DuckDuckGo. Free, no API key."""
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS
    results = DDGS().text(query, max_results=max_results)
    return [{"title": r.get("title", ""), "body": r.get("body", ""), "url": r.get("href", "")}
            for r in results]


def _serpapi(query: str, max_results: int) -> list[dict]:
    """Search Google through SerpAPI. Needs SERPAPI_API_KEY in the environment."""
    import json
    import urllib.parse
    import urllib.request

    key = os.getenv("SERPAPI_API_KEY")
    if not key:
        raise RuntimeError("SERPAPI_API_KEY is not set; add it to your .env file")
    url = "https://serpapi.com/search.json?" + urllib.parse.urlencode(
        {"q": query, "api_key": key, "num": max_results}
    )
    with urllib.request.urlopen(url, timeout=15) as response:
        data = json.load(response)
    return [{"title": r.get("title", ""), "body": r.get("snippet", ""), "url": r.get("link", "")}
            for r in data.get("organic_results", [])[:max_results]]


SEARCH_PROVIDERS: dict[str, Callable[[str, int], list[dict]]] = {
    "duckduckgo": _duckduckgo,
    "serpapi": _serpapi,
}


def format_results(results: list[dict]) -> str:
    """Turn search results into short text the model can read."""
    if not results:
        return "No results found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}\n   {r['body']}\n   Source: {r['url']}")
    return "\n".join(lines)


def make_search_tool(settings: Settings,
                     providers: dict[str, Callable] | None = None) -> BaseTool:
    """Build the web_search tool for the provider named in the settings."""
    providers = providers or SEARCH_PROVIDERS
    name = settings.search.provider
    if name not in providers:
        raise ValueError(f"Unknown search provider {name!r}; use one of {sorted(providers)}")
    search = providers[name]

    def web_search(query: str) -> str:
        """Search the web for current or factual information. Input: a short search query."""
        try:
            return format_results(search(query, settings.search.max_results))
        except Exception as exc:  # network down, rate limit, missing key...
            # Report the failure to the model instead of crashing, so it can still
            # answer from what it knows and tell the user search was unavailable.
            return f"Search failed ({exc}). Answer from your own knowledge and say so."

    return StructuredTool.from_function(web_search)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def make_memory_tools(memory: MemoryStore, k: int) -> list[BaseTool]:
    """Build the recall and remember tools on top of a memory store."""

    def recall(query: str) -> str:
        """Look up things the user told NOVA in earlier conversations. Input: what to look for."""
        notes = memory.recall(query, k=k)
        return "\n".join(notes) if notes else "Nothing related is stored in memory."

    def remember(note: str) -> str:
        """Save a fact the user explicitly asked NOVA to remember. Input: the fact, in one sentence."""
        memory.remember(note)
        return "Saved to memory."

    return [StructuredTool.from_function(recall), StructuredTool.from_function(remember)]


def build_tools(settings: Settings, memory: MemoryStore | None) -> list[BaseTool]:
    """Every tool NOVA can use with the current settings."""
    tools = [make_search_tool(settings)]
    if memory is not None:
        tools += make_memory_tools(memory, settings.memory.recall_results)
    return tools
