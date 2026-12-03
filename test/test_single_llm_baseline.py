"""Single-LLM baseline (2026-12-03): the only post-processing of the model's
answer is removing one code fence around the whole document."""

from __future__ import annotations

import unittest

from src.baseline_single_llm.single_llm import strip_code_fence

DOC = "\\documentclass{article}\n\\begin{document}\nHi\n\\end{document}"


class StripCodeFenceTest(unittest.TestCase):
    def test_a_fenced_document_is_unwrapped(self) -> None:
        for fence in ("```latex", "```tex", "```"):
            with self.subTest(fence=fence):
                self.assertEqual(strip_code_fence(f"{fence}\n{DOC}\n```"), (DOC, True))
                self.assertEqual(strip_code_fence(f"  {fence}\n{DOC}\n```  \n"), (DOC, True))

    def test_anything_else_is_left_as_written(self) -> None:
        for text in (
            DOC,
            f"Here is the document:\n```latex\n{DOC}\n```",  # text outside the fence: not touched
            f"```latex\n{DOC}",  # unclosed fence
            "\\begin{verbatim}\n```\ncode\n```\n\\end{verbatim}",
        ):
            with self.subTest(text=text[:30]):
                self.assertEqual(strip_code_fence(text), (text, False))


if __name__ == "__main__":
    unittest.main()
