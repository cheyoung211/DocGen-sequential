"""LaTeX-only writer output (2026-11-29).

In the v1 full run, 53/107 documents printed Markdown list lines ("- item") as
one run-on paragraph with literal hyphens. The causes:
- The writer prompt allowed Markdown in list/table/comparison blocks.
- Prose blocks had no LaTeX way to write a list (forbidden_environment
  rejected itemize/enumerate there).

These tests pin the fix:
- The prompt asks for LaTeX only.
- Every prose block type accepts itemize/enumerate.
- LaTeX tables get a column-count / bare-'%' check (the counterpart of the
  Markdown table check), so a broken table is retried at generation time
  instead of failing the compile.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from src.agents.latex_assembler import (
    LatexAssembler,
    validate_fragment_environments,
    validate_latex_table_columns,
)
from src.agents.text_agent import SYSTEM_PROMPT, TextAgent
from src.common.schemas import ContentBlock, SemanticBlockType
from src.common.state import LayoutBlock, LayoutBlockKind
from test.test_math_mvp_scenarios import RecordingLLM, _block, _graph, _response

PROSE_TYPES = [
    SemanticBlockType.PARAGRAPH,
    SemanticBlockType.KEY_TAKEAWAY,
    SemanticBlockType.WARNING,
    SemanticBlockType.CASE_STUDY,
    SemanticBlockType.DEFINITION,
    SemanticBlockType.THEOREM,
    SemanticBlockType.PROOF_SKETCH,
    SemanticBlockType.COMPARISON,
]

GOOD_TABLE = r"""\begin{tabularx}{\linewidth}{@{}lXX@{}}
\toprule
\textbf{Term} & \textbf{Meaning} & \textbf{Example} \\
\midrule
$a_n$ & the $n$-th term, $\begin{pmatrix}1 & 2\end{pmatrix}$ & 5\% \& more \\
\multicolumn{3}{l}{a note spanning the row} \\
\bottomrule
\end{tabularx}"""


class PromptAsksForLatexOnlyTest(unittest.TestCase):
    def test_the_writer_is_told_content_is_latex_and_markdown_prints_literally(self) -> None:
        self.assertIn("<Output format: LaTeX only, never Markdown>", SYSTEM_PROMPT)
        self.assertIn("It is NOT plain text, and it is NOT Markdown", SYSTEM_PROMPT)
        self.assertIn(r"\begin{itemize} \item ... \item ... \end{itemize}", SYSTEM_PROMPT)
        self.assertIn("<LaTeX tables>", SYSTEM_PROMPT)

    def test_no_block_type_is_offered_a_markdown_format_any_more(self) -> None:
        rules = SYSTEM_PROMPT[SYSTEM_PROMPT.index("<Content rules by block type>"):SYSTEM_PROMPT.index("<LaTeX tables>")]
        self.assertNotIn("Markdown", rules)
        self.assertNotIn("pipe table", SYSTEM_PROMPT.replace('a pipe table such as "| a | b |"', ""))
        # the prompt itself no longer demonstrates Markdown table rows
        self.assertIsNone(re.search(r"^\s*\|.*\|\s*$", SYSTEM_PROMPT, re.M))

    def test_a_table_cell_placeholder_is_shown_with_latex_cell_boundaries(self) -> None:
        self.assertIn(r"`[[calc:tot]] &` or `[[calc:tot]] \\`", SYSTEM_PROMPT)


class ListsAllowedInProseBlocksTest(unittest.TestCase):
    LIST_CONTENT = "Parameters:\n\\begin{itemize}\n\\item $s = 0.2$\n\\item $n = 0.01$\n\\end{itemize}\n" \
                   "Steps:\n\\begin{enumerate}\n\\item first\n\\item second\n\\end{enumerate}"

    def test_every_prose_type_accepts_itemize_and_enumerate(self) -> None:
        for block_type in PROSE_TYPES:
            with self.subTest(block_type=block_type):
                validate_fragment_environments(block_type, self.LIST_CONTENT, "b")

    def test_tables_display_math_and_boxes_are_still_refused_in_a_paragraph(self) -> None:
        for content in (
            r"\begin{tabular}{l} x \end{tabular}",
            r"\begin{align} x &= 1 \end{align}",
            r"\begin{tcolorbox} x \end{tcolorbox}",
        ):
            with self.subTest(content=content), self.assertRaises(ValueError):
                validate_fragment_environments(SemanticBlockType.PARAGRAPH, content, "b")

    def test_a_list_in_a_case_study_renders_as_a_real_list_inside_its_box(self) -> None:
        layout = LayoutBlock(id="cs", kind=LayoutBlockKind.CASE_STUDY)
        block = ContentBlock(block_id="cs", type=SemanticBlockType.CASE_STUDY,
                             content="Assume 5% growth & more:\n" + self.LIST_CONTENT)
        rendered = LatexAssembler()._render_semantic_block(layout, block)
        self.assertIn("\\begin{itemize}\n\\item $s = 0.2$", rendered)
        self.assertIn("\\end{enumerate}", rendered)
        self.assertIn(r"5\% growth \& more", rendered)  # prose around it is still escaped

    def test_enumitem_is_always_loaded(self) -> None:
        graph = _graph({"sec": ["p1"]})  # no `list` block anywhere
        self.assertIn("enumitem", LatexAssembler()._required_packages(graph.blueprint))


class LatexTableColumnsTest(unittest.TestCase):
    def test_a_well_formed_table_passes(self) -> None:
        validate_latex_table_columns(GOOD_TABLE, "t")  # matrix '&' in math and \multicolumn are not miscounted

    def test_a_row_with_a_missing_or_extra_cell_is_rejected(self) -> None:
        missing = GOOD_TABLE.replace(r"& 5\% \& more", r"5\% \& more")
        extra = GOOD_TABLE.replace(r"& 5\% \& more", r"& 5\% & more")
        for content in (missing, extra):
            with self.subTest(content=content[:0]), self.assertRaisesRegex(ValueError, "declares 3 column"):
                validate_latex_table_columns(content, "t")

    def test_a_bare_percent_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "bare '%'"):
            validate_latex_table_columns(GOOD_TABLE.replace(r"5\%", "5%"), "t")

    def test_repeat_and_p_columns_are_counted(self) -> None:
        validate_latex_table_columns(r"\begin{tabular}{*{2}{l}p{3cm}} a & b & c \\ \end{tabular}", "t")
        with self.assertRaises(ValueError):
            validate_latex_table_columns(r"\begin{tabular}{*{2}{l}p{3cm}} a & b \\ \end{tabular}", "t")

    def test_an_unreadable_column_spec_skips_the_check(self) -> None:
        validate_latex_table_columns(r"\begin{tabular}{\mycols} a & b & c & d \\ \end{tabular}", "t")

    def test_markdown_and_prose_are_not_this_checks_business(self) -> None:
        validate_latex_table_columns("| a | b |\n|---|---|\n| 1 | 2 |", "t")
        validate_latex_table_columns("Just prose with 5% and & in it.", "t")


class TextAgentRetriesABrokenLatexTableTest(unittest.TestCase):
    def test_the_table_is_regenerated_with_the_column_error_as_feedback(self) -> None:
        broken = GOOD_TABLE.replace(r"& 5\% \& more", r"5\% \& more")
        llm = RecordingLLM([
            _response(_block("t1", broken, block_type="table")),
            _response(_block("t1", GOOD_TABLE, block_type="table")),
        ])
        graph = _graph({"sec": [("t1", "table")]})
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node("sec", graph, "req", output_dir=tmp)
            self.assertIsNotNone(output)
            self.assertEqual(llm.calls, 2)
            self.assertIn("declares 3 column(s)", llm.prompts[1])
            self.assertIn("Rewrite the table as a LaTeX tabularx fragment", llm.prompts[1])
            saved = json.loads((Path(tmp) / "req" / "sections" / "sec.blocks.json").read_text())
            self.assertEqual(saved["blocks"][0]["content"], GOOD_TABLE)


if __name__ == "__main__":
    unittest.main()
