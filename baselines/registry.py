from __future__ import annotations

from collections.abc import Callable

from . import ai_memory_book, amem, lightmem, memgpt, memorybank, memzero, memzero_controls, naive_rag, supermemory
from .base import BaselineContext, BaselineEvalConfig


BuildFn = Callable[[str, str, BaselineEvalConfig], BaselineContext]

_BUILDERS = {
    lightmem.METHOD: lightmem.build_context,
    naive_rag.METHOD: naive_rag.build_context,
    amem.METHOD: amem.build_context,
    "MemZero": memzero.build_context,
    memzero_controls.METHOD_SELF_RECHECK: memzero_controls.build_context,
    memzero_controls.METHOD_MEMGATE: memzero_controls.build_context,
    memzero_controls.METHOD_DYN_PARTITION: memzero_controls.build_context,
    memorybank.METHOD: memorybank.build_context,
    supermemory.METHOD: supermemory.build_context,
    memgpt.METHOD: memgpt.build_context,
    ai_memory_book.METHOD: ai_memory_book.build_context,
}

BASELINE_METHODS = tuple(_BUILDERS)


def build_baseline_context(
    prior_dialogue: str,
    user_question: str,
    eval_config: BaselineEvalConfig,
    *,
    sample_key: str | int | None = None,
) -> BaselineContext:
    try:
        builder = _BUILDERS[eval_config.method]
    except KeyError as exc:
        raise ValueError(f"Unsupported baseline method: {eval_config.method!r}") from exc
    return builder(prior_dialogue, user_question, eval_config, sample_key=sample_key)
