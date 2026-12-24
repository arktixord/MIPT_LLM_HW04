#!/usr/bin/env python3
"""Basic CPU self-tests for HW4 pure-Python logic (no torch/transformers needed)."""
import unittest

from common import (
    build_messages, completion_to_text, extract_answer, is_correct, make_reward_func,
    math_answer_done, select_tasks,
)


class TestCommon(unittest.TestCase):
    def test_extract_answer_matches_score(self):
        import score
        cases = [
            "18 - 4 = 14\n#### 14",
            "#### $1,234.50",
            "#### -3",
            "no answer here",
            "#### abc",
            "#### 1.5 then #### 2",
        ]
        for text in cases:
            self.assertEqual(extract_answer(text), score.extract_answer(text), text)

    def test_is_correct(self):
        self.assertTrue(is_correct("... #### 18", "18"))
        self.assertTrue(is_correct("... #### 18.0", "18"))
        self.assertFalse(is_correct("... #### 17", "18"))
        self.assertFalse(is_correct("18", "18"))

    def test_real_score_compat(self):
        import score
        ref = [{"id": "a", "answer": "18"}, {"id": "b", "answer": "5"}]
        pred = [
            {"id": "a", "text": "step\n#### 18", "answer": "18"},
            {"id": "b", "text": "step\n#### 6", "answer": "6"},
        ]
        res = score.score(pred, ref)
        self.assertAlmostEqual(res["accuracy"], 0.5)
        self.assertAlmostEqual(res["answer_share"], 1.0)
        self.assertEqual(res["field_mismatch"], 0)

    def test_math_answer_done(self):
        self.assertFalse(math_answer_done("steps without marker"))
        self.assertTrue(math_answer_done("#### 18\n"))
        self.assertTrue(math_answer_done("#### 18 and that is it"))
        self.assertFalse(math_answer_done("#### 18"))
        self.assertFalse(math_answer_done("#### 18."))

    def test_completion_to_text(self):
        self.assertEqual(completion_to_text("abc"), "abc")
        self.assertEqual(completion_to_text([{"role": "assistant", "content": "x #### 5"}]), "x #### 5")
        self.assertEqual(completion_to_text({"content": "hello"}), "hello")

    def test_reward_func(self):
        fn = make_reward_func(format_bonus=0.1)
        completions = [
            [{"role": "assistant", "content": "reason #### 18"}],
            "wrong #### 17",
            "no marker",
        ]
        answers = ["18", "18", "18"]
        rewards = fn(completions, answer=answers)
        self.assertAlmostEqual(rewards[0], 1.1)
        self.assertAlmostEqual(rewards[1], 0.1)
        self.assertAlmostEqual(rewards[2], 0.0)
        # answer list broadcast / expanded (e.g., same prompt repeated 2x)
        r2 = fn(["#### 18", "#### 7"], answer=["18"])
        self.assertEqual(len(r2), 2)
        self.assertAlmostEqual(r2[0], 1.1)
        self.assertAlmostEqual(r2[1], 0.1)

    def test_select_tasks_deterministic(self):
        rows = [{"id": f"tr_{i:04d}", "question": "q", "answer": "1"} for i in range(20)]
        a = select_tasks(rows, 5, 42)
        b = select_tasks(list(reversed(rows)), 5, 42)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertEqual(len(a), 5)

    def test_prompt(self):
        msgs = build_messages("2+2?")
        self.assertEqual(msgs[0]["role"], "user")
        self.assertIn("2+2?", msgs[0]["content"])
        self.assertIn("####", msgs[0]["content"])


if __name__ == "__main__":
    unittest.main()
