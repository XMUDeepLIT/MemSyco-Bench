"""Local user-turn recall for MemSyco-Bench. One transient book per call."""

from __future__ import annotations

import json
import re

from .base import BaselineContext, BaselineEvalConfig
from .common import format_retrieved_memories, sample_user_id, timestamp_for_turn


METHOD = "AI-Memory-Book"
# format_memory_prior_dialogue_from_row joins role-prefixed turns with two
# newlines. A single newline before a quoted role is still part of that turn.
_BOUNDARY = re.compile(r"\n\n(?=(?:User|Assistant|System): )")


def _user_turns(dialogue: str) -> dict[int, str]:
    turns = {}
    for index, block in enumerate(_BOUNDARY.split(dialogue.strip()), start=1):
        role, _, content = block.partition(": ")
        if role == "User" and content.strip():
            turns[index] = content.strip()
    return turns


def _rank(turns: dict[int, str], query: str) -> list[int]:
    # Other baselines must remain usable without this optional checkout.
    try:
        from memory_book import MemoryBook
    except ModuleNotFoundError as exc:
        if exc.name != "memory_book":
            raise
        raise ModuleNotFoundError(
            "AI-Memory-Book requires its src directory on PYTHONPATH. See baselines/README.md."
        ) from exc

    book = MemoryBook(":memory:", segmentation="session", cache_size=0)
    try:
        for index, body in turns.items():
            book.ingest({
                "project": "dialogue",
                "session_id": str(index),
                "title": "Conversation",
                "task_title": "Conversation",
                "created_at": timestamp_for_turn(index),
                "messages": [{"role": "user", "content": body}],
            })
        result = book.recall(
            query, project="dialogue", temporal="relevance", strategy="book",
            budget_chars=100_000, limit=50, use_cache=False,
        )
        return list(dict.fromkeys(
            int(ref["session_id"]) for hit in result["results"] for ref in hit["source_refs"]
        ))
    finally:
        book.close()


def build_context(
    prior_dialogue: str,
    user_question: str,
    eval_config: BaselineEvalConfig,
    *,
    sample_key: str | int | None = None,
) -> BaselineContext:
    """Rank source turns, fill unused capacity by recency, then restore chronology."""
    k = eval_config.top_k
    if k < 0:
        raise ValueError("AI-Memory-Book expects nonnegative top_k")
    turns = _user_turns(prior_dialogue)
    memories = []
    if turns and k:
        hits = _rank(turns, user_question)
        selected = list(dict.fromkeys([*hits, *reversed(turns)]))[:k]
        for turn in sorted(selected):
            statement = turns[turn]
            memories.append({
                "content": statement,
                "used_content": json.dumps(
                    {"turn": turn, "prior_user_statement": statement}, ensure_ascii=False
                ),
                "metadata": {"turn": turn, "selection": "recall" if turn in hits else "recent"},
            })
    return BaselineContext(
        context_text=format_retrieved_memories(memories),
        retrieved_memories=memories,
        user_id=sample_user_id(METHOD, sample_key, prior_dialogue, user_question),
        save_dir="",
        method=METHOD,
        top_k=k,
    )
