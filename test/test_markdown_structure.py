"""markdown_structure check (2026-11-30).

Block content is compiled as LaTeX, so a Markdown list line, pipe-table row or
'#' heading prints literally. After the LaTeX-only prompt change, 5/16 pilot
documents still had Markdown list lines, all in first drafts. TextAgent now
detects them and sends the block back with a rewrite hint, at most
MARKDOWN_STRUCTURE_MAX_RETRIES (2) times. The generation after that is kept as
written, with the remaining lines recorded in
``metadata["markdown_structure_kept"]`` (user decision 2026-11-30: retry at
most twice, then keep the content).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agents.latex_assembler import (
    MARKDOWN_STRUCTURE_MAX_RETRIES,
    find_literal_markdown_structure,
    find_markdown_structure,
)
from src.agents.text_agent import DEFAULT_ENABLED_VALIDATORS, TextAgent
from src.common.schemas import ContentBlock, SemanticBlockType
from src.common.state import LayoutBlock, LayoutBlockKind
from test.test_math_mvp_scenarios import RecordingLLM, _block, _graph, _response

MARKDOWN = "Count each value:\n- $2$ appears $2$ times.\n- $3$ appears $1$ time."
LATEX = "Count each value:\n\\begin{itemize}\n\\item $2$ appears $2$ times.\n\\item $3$ appears $1$ time.\n\\end{itemize}"


def _saved_block(tmp: str, section: str = "sec") -> dict:
    return json.loads((Path(tmp) / "req" / "sections" / f"{section}.blocks.json").read_text())["blocks"][0]


class DetectorTest(unittest.TestCase):
    def test_list_items_pipe_rows_and_headings_are_found(self) -> None:
        text = "\n".join([
            "Intro sentence.",
            "- dash item", "* star item", "+ plus item", "\u2022 bullet item",
            "1. numbered", "2) numbered", "  3. indented numbered",
            "| a | b |", "|---|---|",
            "## A heading",
        ])
        kinds = [(f.line_number, f.kind) for f in find_markdown_structure(text)]
        self.assertEqual(kinds, [
            (2, "list_item"), (3, "list_item"), (4, "list_item"), (5, "list_item"),
            (6, "list_item"), (7, "list_item"), (8, "list_item"),
            (9, "pipe_table_row"), (10, "pipe_table_row"), (11, "heading"),
        ])

    def test_ordinary_latex_prose_is_not_flagged(self) -> None:
        for text in (
            "-3 degrees is colder than 3.5 percent of 2023.",
            "2023. was a year.",  # a 4-digit number is not a list marker (1-3 digits only)
            "(a) the first case and (b) the second.",
            "% - a LaTeX comment line",
            "\\begin{itemize}\n\\item - dash after item is inside a real list\n\\end{itemize}",
            "Display math:\n\\[\n- x^2 + 1\n\\]",
            "$$\n| x | = 1\n$$",
            "\\begin{align}\n- a &= b\n\\end{align}",
            "\\begin{tabularx}{\\linewidth}{@{}lX@{}}\n- & empty cell \\\\\n| a | & b \\\\\n\\end{tabularx}",
            "\\begin{verbatim}\n# not a heading\n- not a list\n\\end{verbatim}",
            "The value \\#1 and the set $|A|$ are fine.",
        ):
            with self.subTest(text=text):
                self.assertEqual(find_markdown_structure(text), [])


class OnlyMarkdownThatPrintsLiterallyCountsTest(unittest.TestCase):
    TABLE = "| Term | Meaning |\n|---|---|\n| $a$ | first |"

    def test_markdown_the_composer_converts_is_not_counted(self) -> None:
        # _render_list turns every line of a plain list block into \item;
        # a leading pipe table becomes a tabularx
        self.assertEqual(find_literal_markdown_structure("- one\n- two", "list"), [])
        for kind in ("table", "notation_table", "comparison"):
            with self.subTest(kind=kind):
                self.assertEqual(find_literal_markdown_structure("\n" + self.TABLE, kind), [])

    def test_markdown_printed_as_prose_in_those_blocks_is_still_counted(self) -> None:
        # prose after the table, a list block that mixes an environment
        # with Markdown lines, and a pipe table in a paragraph all print literally
        after = find_literal_markdown_structure(self.TABLE + "\n\nNotes:\n- caveat", "comparison")
        self.assertEqual([(f.line_number, f.kind) for f in after], [(6, "list_item")])
        mixed = "\\begin{itemize}\n\\item a\n\\end{itemize}\n- b"
        self.assertEqual(len(find_literal_markdown_structure(mixed, "list")), 1)
        self.assertEqual(len(find_literal_markdown_structure(self.TABLE, "paragraph")), 3)
        self.assertEqual(find_literal_markdown_structure("x = 1\n- y", "equation"), [])


class TextAgentSendsMarkdownBackTest(unittest.TestCase):
    def test_a_markdown_list_is_sent_back_with_the_rewrite_hint(self) -> None:
        llm = RecordingLLM([_response(_block("p1", MARKDOWN)), _response(_block("p1", LATEX))])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node("sec", _graph({"sec": ["p1"]}), "req", output_dir=tmp)
            self.assertIsNotNone(output)
            self.assertEqual(llm.calls, 2)
            self.assertIn("contains Markdown structure", llm.prompts[1])
            self.assertIn("line 2: '- $2$ appears $2$ times.' (Markdown list item)", llm.prompts[1])
            self.assertIn("\\begin{itemize} \\item ... \\item ... \\end{itemize}", llm.prompts[1])
            saved = _saved_block(tmp)
            self.assertEqual(saved["content"], LATEX)
            self.assertNotIn("markdown_structure_kept", saved.get("metadata") or {})

    def test_after_two_retries_the_markdown_block_is_kept_as_written(self) -> None:
        self.assertEqual(MARKDOWN_STRUCTURE_MAX_RETRIES, 2)
        third = MARKDOWN.replace("Count", "Tally")
        llm = RecordingLLM([
            _response(_block("p1", MARKDOWN)),
            _response(_block("p1", MARKDOWN)),
            _response(_block("p1", third)),
            _response(_block("p1", LATEX)),  # must never be requested
        ])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node(
                "sec", _graph({"sec": ["p1"]}), "req", output_dir=tmp, max_attempts=5,
            )
            self.assertIsNotNone(output)
            self.assertEqual(llm.calls, 3)  # first draft + 2 retries, even with 5 attempts allowed
            saved = _saved_block(tmp)
            self.assertEqual(saved["content"], third)
            kept = saved["metadata"]["markdown_structure_kept"]
            self.assertEqual(kept["rejections"], 2)
            self.assertEqual([f["line_number"] for f in kept["findings"]], [2, 3])
            failed = sorted((Path(tmp) / "req" / "sections").glob("sec.failed_attempt_*.json"))
            self.assertEqual(len(failed), 2)

    def test_markdown_alone_never_fails_a_section_on_its_last_attempt(self) -> None:
        # regenerate-style budget: 2 attempts -> 1 retry, then kept
        llm = RecordingLLM([_response(_block("p1", MARKDOWN)), _response(_block("p1", MARKDOWN))])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node(
                "sec", _graph({"sec": ["p1"]}), "req", output_dir=tmp, max_attempts=2,
            )
            self.assertIsNotNone(output)
            self.assertEqual(_saved_block(tmp)["metadata"]["markdown_structure_kept"]["rejections"], 1)

    def test_a_kept_block_still_fails_for_its_other_errors(self) -> None:
        llm = RecordingLLM([
            _response(_block("p1", MARKDOWN)),
            _response(_block("p1", MARKDOWN)),
            _response(_block("p1", MARKDOWN + " Here \u03b1 is raw.")),  # markdown waived, Unicode is not
            _response(_block("p1", MARKDOWN + " Here $\\alpha$ is fine.")),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node(
                "sec", _graph({"sec": ["p1"]}), "req", output_dir=tmp, max_attempts=4,
            )
            self.assertIsNotNone(output)
            self.assertEqual(llm.calls, 4)
            self.assertIn("raw Unicode math symbol", llm.prompts[3])
            self.assertTrue(_saved_block(tmp)["content"].endswith("$\\alpha$ is fine."))

    def test_a_retry_that_showed_a_different_error_does_not_use_up_the_budget(self) -> None:
        # one error is shown per block (the last one); on attempt 1 that is
        # the Unicode error, so the writer was not told about the Markdown yet
        llm = RecordingLLM([
            _response(_block("p1", MARKDOWN + " \u03b1")),
            _response(_block("p1", MARKDOWN)),
            _response(_block("p1", MARKDOWN)),
            _response(_block("p1", MARKDOWN)),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node(
                "sec", _graph({"sec": ["p1"]}), "req", output_dir=tmp, max_attempts=6,
            )
            self.assertIsNotNone(output)
            self.assertEqual(llm.calls, 4)
            self.assertEqual(_saved_block(tmp)["metadata"]["markdown_structure_kept"]["rejections"], 2)

    def test_only_the_markdown_block_is_regenerated(self) -> None:
        llm = RecordingLLM([
            _response(_block("p1", "Clean prose."), _block("p2", MARKDOWN)),
            _response(_block("p2", LATEX)),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node("sec", _graph({"sec": ["p1", "p2"]}), "req", output_dir=tmp)
            self.assertEqual([b.content for b in output.blocks], ["Clean prose.", LATEX])
            self.assertEqual(llm.calls, 2)

    def test_the_check_can_be_disabled_and_equation_blocks_are_exempt(self) -> None:
        self.assertTrue(DEFAULT_ENABLED_VALIDATORS["markdown_structure"])
        llm = RecordingLLM([_response(_block("p1", MARKDOWN))])
        with tempfile.TemporaryDirectory() as tmp:
            TextAgent(llm_client=llm, enabled_validators={"markdown_structure": False}).process_node(
                "sec", _graph({"sec": ["p1"]}), "req", output_dir=tmp,
            )
            self.assertEqual(llm.calls, 1)
        agent = TextAgent(llm_client=RecordingLLM([]))
        equation = ContentBlock(block_id="e", type=SemanticBlockType.EQUATION, content="x = 1\n- y")
        codes = [e.code for e in agent._validate_one_block(equation, LayoutBlock(id="e", kind=LayoutBlockKind.EQUATION))]
        self.assertNotIn("markdown_structure", codes)


class RunReportTest(unittest.TestCase):
    def test_rejections_kept_blocks_and_final_markdown_are_counted(self) -> None:
        import sys
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from run_full_pipeline import _markdown_structure_report  # slow import, so only here
        with tempfile.TemporaryDirectory() as tmp:
            sections = Path(tmp) / "sections"
            sections.mkdir()
            (sections / "s1.failed_attempt_1.json").write_text(json.dumps({
                "error_message": "2 block(s) failed validation: [b1:markdown_structure] x; [b2:table_columns] y",
            }))
            (sections / "s1.failed_attempt_2.json").write_text(json.dumps({
                "error_message": "1 block(s) failed validation: [b1:markdown_structure] x",
            }))
            kept = {"rejections": 2, "findings": [{"line_number": 2, "kind": "list_item", "line": "- a"}]}
            (sections / "s1.blocks.json").write_text(json.dumps({"blocks": [
                {"block_id": "b1", "type": "paragraph", "content": "x\n- a", "metadata": {"markdown_structure_kept": kept}},
                {"block_id": "b2", "type": "paragraph", "content": "clean"},
                {"block_id": "b3", "type": "equation", "content": "- x = 1"},
            ]}))
            (sections / "s1.pre_repair_1.blocks.json").write_text(json.dumps({"blocks": [
                {"block_id": "b2", "type": "paragraph", "content": "- old snapshot"},
            ]}))
            report = _markdown_structure_report(Path(tmp))
        self.assertEqual(report["rejections"], 2)
        self.assertEqual(report["kept_blocks"], [{"section_id": "s1", "block_id": "b1", "rejections": 2, "lines": 1}])
        self.assertEqual(report["final_blocks_with_markdown"], 1)


if __name__ == "__main__":
    unittest.main()
