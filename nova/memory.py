"""Long-term memory for NOVA.

Two stores share one small interface (remember / recall / forget):

* ``ChromaMemory`` keeps notes in a local Chroma vector database and finds them
  by meaning, using an Ollama embedding model. This is the real store.
* ``KeywordMemory`` keeps notes in a JSON file and finds them by shared words.
  It needs no extra packages, so NOVA falls back to it when Chroma isn't
  installed, and the tests use it.

v0.5 bug fixed here: it created ``OllamaEmbeddings()`` with no model name,
so the memory store never worked. The embedding model is now set explicitly.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Protocol

from .config import MemorySettings, ModelSettings


class MemoryStore(Protocol):
    """What the agent and the tools need from any memory backend."""

    def remember(self, text: str) -> str:
        """Store a note and return its id."""

    def recall(self, query: str, k: int = 3) -> list[str]:
        """Return up to k stored notes most related to the query."""

    def forget(self, query: str) -> str | None:
        """Delete the note that best matches the query and return its text."""

    def count(self) -> int:
        """Number of notes stored."""


def _stamp(text: str) -> str:
    """Prefix a note with the date it was saved, so answers can say 'last week'."""
    return f"[{datetime.now():%Y-%m-%d}] {text.strip()}"


# ---------------------------------------------------------------------------
# Keyword store (no dependencies)
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9']+")
# Very common words that would make every note look related.
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "is", "are", "was",
    "my", "me", "i", "you", "it", "that", "this", "for", "with", "what", "do",
}


def _words(text: str) -> set[str]:
    """Lower-case content words, with possessives removed ("dog's" -> "dog")."""
    words = (w.removesuffix("'s").strip("'") for w in _WORD.findall(text.lower()))
    return {w for w in words if w and w not in _STOP}


def _overlap(query: set[str], note: set[str]) -> int:
    """Count query words that match a note word.

    Words also match on a shared start of 4+ letters, a cheap stand-in for
    stemming, so "name" matches "named" and "parking" matches "park".
    """
    def match(a: str, b: str) -> bool:
        short, long_ = sorted((a, b), key=len)
        return a == b or (len(short) >= 4 and long_.startswith(short))
    return sum(any(match(q, n) for n in note) for q in query)


class KeywordMemory:
    """Notes saved to a JSON file and matched by overlapping words."""

    def __init__(self, path: str | Path | None = None):
        # path=None keeps everything in memory only (used by the tests).
        self.path = Path(path) / "notes.json" if path else None
        self.notes: dict[str, str] = {}
        if self.path and self.path.exists():
            self.notes = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.notes, indent=2), encoding="utf-8")

    def _ranked(self, query: str) -> list[tuple[int, str]]:
        """Note ids sorted by how many words they share with the query."""
        q = _words(query)
        scored = [(_overlap(q, _words(text)), note_id) for note_id, text in self.notes.items()]
        return sorted((s for s in scored if s[0] > 0), reverse=True)

    def remember(self, text: str) -> str:
        note_id = uuid.uuid4().hex[:12]
        self.notes[note_id] = _stamp(text)
        self._save()
        return note_id

    def recall(self, query: str, k: int = 3) -> list[str]:
        return [self.notes[note_id] for _, note_id in self._ranked(query)[:k]]

    def forget(self, query: str) -> str | None:
        ranked = self._ranked(query)
        if not ranked:
            return None
        removed = self.notes.pop(ranked[0][1])
        self._save()
        return removed

    def count(self) -> int:
        return len(self.notes)


# ---------------------------------------------------------------------------
# Chroma store (semantic search)
# ---------------------------------------------------------------------------

class ChromaMemory:
    """Notes in a persistent Chroma collection, searched by meaning."""

    # Below this similarity a "forget" request is treated as not matching anything,
    # so a vague request can't delete an unrelated note.
    FORGET_MAX_DISTANCE = 0.6

    def __init__(self, memory: MemorySettings, model: ModelSettings):
        # Imported here so the rest of NOVA works without these packages.
        from langchain_chroma import Chroma
        from langchain_ollama import OllamaEmbeddings

        Path(memory.path).mkdir(parents=True, exist_ok=True)
        embeddings = OllamaEmbeddings(model=model.embedding_model, base_url=model.ollama_url)
        self.store = Chroma(
            collection_name="nova_memory",
            embedding_function=embeddings,
            persist_directory=memory.path,
            # Cosine distance: 0 = same meaning, 1 = unrelated.
            collection_metadata={"hnsw:space": "cosine"},
        )

    def remember(self, text: str) -> str:
        note_id = uuid.uuid4().hex[:12]
        self.store.add_texts([_stamp(text)], ids=[note_id])
        return note_id

    def recall(self, query: str, k: int = 3) -> list[str]:
        if self.count() == 0:
            return []
        docs = self.store.similarity_search(query, k=min(k, self.count()))
        return [d.page_content for d in docs]

    def forget(self, query: str) -> str | None:
        if self.count() == 0:
            return None
        doc, distance = self.store.similarity_search_with_score(query, k=1)[0]
        if distance > self.FORGET_MAX_DISTANCE or doc.id is None:
            return None
        self.store.delete(ids=[doc.id])
        return doc.page_content

    def count(self) -> int:
        return self.store._collection.count()


def open_memory(memory: MemorySettings, model: ModelSettings) -> MemoryStore | None:
    """Open the best available memory store, or None if memory is turned off."""
    if not memory.enabled:
        return None
    try:
        return ChromaMemory(memory, model)
    except ImportError:
        # Chroma isn't installed: keep working with the simple keyword store.
        return KeywordMemory(memory.path)
