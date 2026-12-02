"""LaTeX commands that start with \\n or \\t must survive block parsing (2026-12-02).

In the G4 frozen run, 24 of 145 compiled documents had commands turned into
whitespace: "\\tau" became a TAB followed by "au", and "\\notin" became a
newline followed by "otin". The raw model responses held a correct JSON
"\\\\tau". The damage came from ``ContentBlock``'s content validator
(``unescape_literal_newlines_and_tabs``). It treats every \\n.../\\t... that
is not on its list of real commands as a double-escaped newline or tab, and
the list was missing tau, top, tilde, tag, therefore, nu, notin, neg and not.

These tests run the real parse path a writer response takes:
``LLMClient.extract_json_block`` -> ``json.loads`` -> ``ContentBlock``.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from llm_client import LLMClient  # noqa: E402

from src.agents.text_agent import MATH_ONLY_COMMANDS, UNICODE_MATH_SYMBOLS  # noqa: E402
from src.common.schemas import (  # noqa: E402
    _REAL_LATEX_COMMANDS_BY_LEADING_LETTER,
    ContentBlock,
    unescape_literal_newlines_and_tabs,
)

# every command the G4 run lost, with the count of damaged places
G4_DAMAGED = ["tau", "top", "nu", "tilde", "notin", "neg", "tag", "not", "therefore"]


def parse_block_content(raw_json_value: str) -> str:
    """The writer path: a model response whose block content is ``raw_json_value``
    (as it appears inside the JSON string, escapes and all)."""
    response = '{"content_blocks": [{"block_id": "b1", "type": "paragraph", "content": "%s"}]}' % raw_json_value
    data = json.loads(LLMClient.extract_json_block(response))
    return ContentBlock.model_validate(data["content_blocks"][0]).content


class CommandSurvivalTest(unittest.TestCase):
    def test_g4_damaged_commands_survive_a_correctly_escaped_response(self):
        for name in G4_DAMAGED:
            with self.subTest(command=name):
                # what the model actually wrote: "$\\tau$" in the JSON text
                content = parse_block_content(f"Let $\\\\{name}$ hold.")
                self.assertEqual(content, f"Let $\\{name}$ hold.")
                self.assertNotIn("\t", content)
                self.assertNotIn("\n", content)

    def test_g4_damaged_commands_survive_a_bare_backslash_response(self):
        # a model that forgets to escape the backslash ("$\tau$" in the JSON
        # text, a valid JSON tab escape) gets the same result
        for name in G4_DAMAGED:
            with self.subTest(command=name):
                self.assertEqual(parse_block_content(f"Let $\\{name}$ hold."), f"Let $\\{name}$ hold.")

    def test_observed_g4_contexts(self):
        cases = {
            r"Let $\\tau: V \\times W \\to V \\otimes W$ be the map.":
                r"Let $\tau: V \times W \to V \otimes W$ be the map.",
            r"$\\tilde{T}_n(x) = 2^{1-n} T_n(x)$": r"$\tilde{T}_n(x) = 2^{1-n} T_n(x)$",
            r"$x \\notin A \\cup B$": r"$x \notin A \cup B$",
            r"$Y = K^{\\alpha}\\tag{1}$": r"$Y = K^{\alpha}\tag{1}$",
            r"$A^\\top A$ and $\\neg p$, $\\nu$, $\\not\\equiv$, $\\therefore$":
                r"$A^\top A$ and $\neg p$, $\nu$, $\not\equiv$, $\therefore$",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_block_content(raw), expected)

    def test_writer_facing_command_lists_are_covered(self):
        # every n/t command the writer is told to use (Unicode replacement
        # hints) or that the bare-math check knows must be on the list,
        # otherwise the validator destroys it
        known = {cmd.lstrip("\\") for cmd in UNICODE_MATH_SYMBOLS.values()} | set(MATH_ONLY_COMMANDS)
        missing = sorted(
            name for name in known
            if name[0] in "nt" and name not in _REAL_LATEX_COMMANDS_BY_LEADING_LETTER[name[0]]
        )
        self.assertEqual(missing, [])


class WhitespaceRepairStillWorksTest(unittest.TestCase):
    """The reason the validator exists must keep working."""

    def test_json_newline_escape_is_a_newline(self):
        self.assertEqual(parse_block_content(r"First line.\nSecond line."), "First line.\nSecond line.")

    def test_double_escaped_newline_before_prose_is_a_newline(self):
        # observed in raw responses: "\\nThe", "\\nFinally", ...
        for word in ["The", "Finally", "Consider", "Using"]:
            with self.subTest(word=word):
                content = parse_block_content(f"Done.\\\\n{word} next step.")
                self.assertEqual(content, f"Done.\n{word} next step.")

    def test_latex_line_break_then_json_newline(self):
        # "a \\" + newline inside an align body
        self.assertEqual(parse_block_content(r"a &= b \\\\\nc &= d"), "a &= b \\\\\nc &= d")

    def test_list_lines_are_split(self):
        content = parse_block_content(r"\\begin{itemize}\n\\item $\\tau$\n\\item $\\nu$\n\\end{itemize}")
        self.assertEqual(content.split("\n"), [r"\begin{itemize}", r"\item $\tau$", r"\item $\nu$", r"\end{itemize}"])

    def test_idempotent(self):
        once = unescape_literal_newlines_and_tabs("x\\nThe $\\tau$ and $\\notin$\\tFoo")
        self.assertEqual(once, "x\nThe $\\tau$ and $\\notin$\tFoo")
        self.assertEqual(unescape_literal_newlines_and_tabs(once), once)
        block = ContentBlock(type="paragraph", content=once)
        self.assertEqual(ContentBlock.model_validate(block.model_dump()).content, once)


if __name__ == "__main__":
    unittest.main()
