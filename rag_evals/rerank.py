"""Second-stage ranking. The retriever returns a wide candidate list; a reranker reads each
candidate next to the question and reorders them, and only the top few go on to the answer."""
from __future__ import annotations

import os
from typing import Protocol, Sequence

from .llm import LLM

RANK_TOOL = {
    "name": "rank",
    "description": "Return the passage numbers, most useful for answering the question first.",
    "input_schema": {
        "type": "object",
        "properties": {
            "order": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Passage numbers in order of usefulness. Leave out passages that do not help.",
            }
        },
        "required": ["order"],
    },
}

SYSTEM = (
    "You rank passages for a retrieval system. A passage is useful only if it contains the information "
    "needed to answer the question, not if it merely shares words with it. Rank by usefulness."
)


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, passages: Sequence[str]) -> list[int]:
        """Positions into `passages`, best first. Always a permutation of range(len(passages))."""


def complete_order(order: Sequence[object], n: int) -> list[int]:
    """Make whatever the model returned safe: drop junk and repeats, append what it left out, in the original order."""
    seen: list[int] = []
    for item in order:
        if isinstance(item, int) and not isinstance(item, bool) and 0 <= item < n and item not in seen:
            seen.append(item)
    return seen + [i for i in range(n) if i not in seen]


class ClaudeReranker:
    """Listwise: one call sees all candidates at once and returns an ordering."""

    def __init__(self, llm: LLM, max_words: int = 140):
        self.llm, self.max_words = llm, max_words
        self.name = "claude"

    def rerank(self, query: str, passages: Sequence[str]) -> list[int]:
        listing = "\n\n".join(
            f"[{i + 1}] {' '.join(p.split()[: self.max_words])}" for i, p in enumerate(passages)
        )
        answer = self.llm.call_tool(SYSTEM, f"Question: {query}\n\nPassages:\n\n{listing}", RANK_TOOL)
        raw = answer.get("order", [])
        return complete_order([n - 1 for n in raw if isinstance(n, int)] if isinstance(raw, list) else [], len(passages))


class VoyageReranker:
    """A cross-encoder behind an API: scores each (question, passage) pair."""

    def __init__(self, model: str | None = None):
        import voyageai

        self.model = model or os.environ.get("VOYAGE_RERANK_MODEL", "rerank-3")
        self.client = voyageai.Client()
        self.name = self.model

    def rerank(self, query: str, passages: Sequence[str]) -> list[int]:
        result = self.client.rerank(query, list(passages), model=self.model)
        return complete_order([r.index for r in result.results], len(passages))


def build(name: str, llm: LLM | None = None) -> Reranker | None:
    if name == "none":
        return None
    if name == "claude":
        if llm is None:
            from .llm import Claude

            llm = Claude()
        return ClaudeReranker(llm)
    if name == "voyage":
        return VoyageReranker()
    raise ValueError(f"unknown reranker {name!r}: choose none, claude or voyage")
