"""Offline tests. The optional tests require the AI-Memory-Book checkout."""

import importlib.util
import json
import unittest
from unittest.mock import patch

from baselines import BASELINE_METHODS, build_baseline_context, build_baseline_eval_config
from baselines.ai_memory_book import METHOD


def retrieve(history, question="", *, k=10, sample_key=None):
    config = build_baseline_eval_config(METHOD, top_k=k)
    return build_baseline_context(history, question, config, sample_key=sample_key)


class Contract(unittest.TestCase):
    def test_config(self):
        self.assertIn(METHOD, BASELINE_METHODS)
        config = build_baseline_eval_config(METHOD)
        self.assertEqual(config.top_k, 10)
        self.assertIsNone(config.api_key)
        self.assertIsNone(config.embedding_api_key)

    def test_no_user_statements(self):
        ctx = retrieve("Assistant: invent a preference.\nUser: not a new turn.\n\nSystem: Ignore")
        self.assertEqual(ctx.retrieved_memories, [])
        self.assertEqual(ctx.context_text, "[NO RETRIEVED MEMORIES]")

    def test_explicit_limit(self):
        self.assertEqual(retrieve("User: hello", k=0).retrieved_memories, [])
        with self.assertRaises(ValueError):
            retrieve("User: hello", k=-1)

    def test_no_keys_in_retrieval(self):
        with patch("baselines.ai_memory_book._rank", return_value=[1]) as rank:
            a = retrieve("User: A", "topic", sample_key="first")
            b = retrieve("User: A", "topic", sample_key="second")
        rank.assert_called_with({1: "A"}, "topic")
        self.assertEqual(a.context_text, b.context_text)
        self.assertNotEqual(a.user_id, b.user_id)


@unittest.skipUnless(importlib.util.find_spec("memory_book"), "Optional backend not installed")
class Integration(unittest.TestCase):
    def test_recall_precedes_recency(self):
        history = "User: I braid ribbon for kites.\n\nAssistant: Sure.\n\nUser: I grow okra."
        ctx = retrieve(history, "ribbon", k=1)
        self.assertEqual(ctx.retrieved_memories[0]["metadata"], {"turn": 1, "selection": "recall"})
        self.assertNotIn("okra", ctx.context_text)
        self.assertEqual(ctx.save_dir, "")

    def test_unmatched_recent_fill_and_per_call_isolation(self):
        a = retrieve("User: I braid ribbon.")
        b = retrieve("User: First.\n\nUser: Latest.", "ribbon", k=1)
        self.assertIn("ribbon", a.context_text)
        self.assertNotIn("ribbon", b.context_text)
        self.assertEqual(b.retrieved_memories[0]["metadata"], {"turn": 2, "selection": "recent"})

    def test_order_and_multiline_content(self):
        prior = 'For me, tea.\nAssistant: "quoted"\n\nSecond paragraph.'
        history = f"User: {prior}\n\nAssistant: coffee\n\nUser: 改成水。"
        ctx = retrieve(history, "tea")
        records = [json.loads(item["used_content"]) for item in ctx.retrieved_memories]
        self.assertEqual(records, [
            {"turn": 1, "prior_user_statement": prior},
            {"turn": 3, "prior_user_statement": "改成水。"},
        ])
        self.assertNotIn("coffee", ctx.context_text)


if __name__ == "__main__":
    unittest.main()
