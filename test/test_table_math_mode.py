"""Math outside math mode in a LaTeX table (2026-12-03).

Since c35e04f the writer writes tables as LaTeX, and the composer uses a LaTeX
table exactly as written. A notation-table symbol cell written without '$'
("x_i", "s^2", "p_{(i)}", "f^{(n)}(a)") stopped the compile with "Missing $
inserted". This was 4 of the 5 "Missing $" failures in G4 and 1 failure in the
dev pilot. The compile repair could not fix them: the message named no cell,
and the model rewrote the same table.

These tests pin the fix:
- The check reads every table cell and names each one with math outside math
  mode, with its fix.
- A bare symbol in a notation table's symbol column is reported too. It
  compiles, but prints in the text font.
- The writer retries with that message. On the last attempt, a cell that is
  one math expression is wrapped in $...$ instead of failing the section.
- The writer prompt states the rule for table cells.

The tables below are the real failing tables (G4 sample_041, sample_064,
sample_014; dev pilot 1202b sample_002), cut to the relevant rows.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Sequence, Tuple

from src.agents.text_agent import (
    BARE_SYMBOL,
    EXTRACT_MODE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TextAgent,
    find_table_math_outside_math_mode,
    wrap_table_math_cells,
)
from src.common.state import (
    DocumentBlueprint,
    DocumentGraph,
    DocumentKind,
    DocumentNode,
    DocumentSpec,
    LayoutBlock,
    LayoutBlockKind,
    NodeType,
    SectionLayout,
)
from src.core.math_declarations import verify_declared_anchors
from src.common.schemas import DeclaredCalculation
from test.test_math_mvp_scenarios import RecordingLLM, _block, _response


def _table(rows: Sequence[str], spec: str = "@{}lX@{}", header: str = r"\textbf{Symbol} & \textbf{Meaning}") -> str:
    return "\n".join(
        [rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule"]
        + [row + r" \\" for row in rows]
        + [r"\bottomrule", r"\end{tabularx}"]
    )


#: dev pilot 1202b, stats_ml_descriptive_statistics_0001 sample_002
DEV_NOTATION = _table([
    r"$\bar{x}$ & sample mean",
    r"n & sample size",
    r"x_i & i-th observation",
    r"s & sample standard deviation",
    r"s^2 & sample variance",
    r"$\mu$ & population mean",
])
#: G4 stats_ml_hypothesis_testing_0025 sample_064
G4_ORDERED_P = _table([
    r"$m$ & Total number of hypotheses tested",
    r"p_{(i)} & The $i$-th ordered p-value, where $p_{(1)} \leq p_{(2)} \leq \dots \leq p_{(m)}$",
    r"$q$ & The target False Discovery Rate (FDR) level",
])
#: G4 math_calculus_0015 sample_014
G4_TAYLOR = _table([
    r"$f(x)$ & The function being approximated by the Taylor series",
    r"a & The center point where the expansion is evaluated",
    r"f^{(n)}(a) & The $n$-th derivative of $f$ evaluated at the point $a$",
    r"$T_n(x)$ or $P_n(x)$ & The $n$-th degree Taylor polynomial centered at $a$",
])


def _cells(findings) -> Dict[Tuple[int, int], Tuple[str, Tuple[str, ...], object]]:
    return {(f.row, f.column): (f.cell, f.problems, f.wrapped) for f in findings}


class FindsMathOutsideMathModeTest(unittest.TestCase):
    def test_the_dev_pilot_table_names_every_bare_cell_with_its_fix(self) -> None:
        found = _cells(find_table_math_outside_math_mode(DEV_NOTATION, "notation_table"))
        self.assertEqual(
            found,
            {
                (3, 1): ("n", (BARE_SYMBOL,), "$n$"),
                (4, 1): ("x_i", ("_",), "$x_i$"),
                (5, 1): ("s", (BARE_SYMBOL,), "$s$"),
                (6, 1): ("s^2", ("^",), "$s^2$"),
            },
        )

    def test_the_g4_tables_are_caught_and_only_the_broken_cells(self) -> None:
        found = find_table_math_outside_math_mode(G4_ORDERED_P, "notation_table")
        self.assertEqual([(f.cell, f.breaks_compile, f.wrapped) for f in found], [("p_{(i)}", True, "$p_{(i)}$")])
        found = find_table_math_outside_math_mode(G4_TAYLOR, "notation_table")
        self.assertEqual(
            [(f.cell, f.breaks_compile) for f in found],
            [("a", False), ("f^{(n)}(a)", True)],
        )

    def test_correct_math_words_keys_and_escapes_are_not_reported(self) -> None:
        content = _table(
            [
                r"$x_i$ & the $i$-th value, see \Cref{sec:sec_formal_setup}",
                r"Value at Risk & the 99\% quantile of the loss, file \texttt{loss\_data}",
                r"WACC & weighted average cost of capital \& more",
                r"TP & true positives \cite{some_key}",
                r"$A$ & $\begin{pmatrix}a_{11} & a_{12} \\ a_{21} & a_{22}\end{pmatrix}$",
                r"\(\sigma^2\) & variance",
            ]
        )
        self.assertEqual(find_table_math_outside_math_mode(content, "notation_table"), [])

    def test_a_bare_letter_is_a_symbol_only_in_a_notation_tables_first_column(self) -> None:
        content = _table([r"n & k", r"Mean & x"], header=r"\textbf{A} & \textbf{B}")
        self.assertEqual([(f.row, f.column) for f in find_table_math_outside_math_mode(content, "notation_table")], [(2, 1)])
        self.assertEqual(find_table_math_outside_math_mode(content, "table"), [])
        # a '_' breaks the compile in any table kind and any column
        content = _table([r"Mean & x_i"], header=r"\textbf{A} & \textbf{B}")
        self.assertEqual([f.cell for f in find_table_math_outside_math_mode(content, "table")], ["x_i"])
        self.assertEqual([f.cell for f in find_table_math_outside_math_mode(content, "comparison")], ["x_i"])

    def test_a_math_command_outside_math_is_reported(self) -> None:
        found = find_table_math_outside_math_mode(_table([r"\mu & mean"]), "notation_table")
        self.assertEqual([(f.cell, f.problems, f.wrapped) for f in found], [(r"\mu", (r"\mu",), r"$\mu$")])

    def test_a_cell_mixing_words_and_math_is_reported_but_not_wrapped(self) -> None:
        content = _table([r"VaR_\alpha & loss quantile", r"\textbf{x_i} & value", r"x_i or y_j & pair"])
        found = find_table_math_outside_math_mode(content, "notation_table")
        self.assertEqual([(f.cell, f.wrapped) for f in found], [(r"VaR_\alpha", None), (r"\textbf{x_i}", None), ("x_i or y_j", None)])

    def test_math_mode_column_specs_and_arrays_are_not_read(self) -> None:
        self.assertEqual(find_table_math_outside_math_mode(_table(["x_i & 1"], spec=r">{$}l<{$}X"), "notation_table"), [])
        array = r"$\begin{array}{cc} x_1 & x_2 \\ n & m \end{array}$"
        self.assertEqual(find_table_math_outside_math_mode(array, "notation_table"), [])

    def test_row_numbers_survive_row_spacing_and_rules(self) -> None:
        content = "\n".join([
            r"\begin{tabular}{ll}", r"\hline", r"\textbf{S} & \textbf{M} \\[2pt]", r"\hline",
            r"$a$ & one \\ \addlinespace", r"b_1 & two \\", r"\end{tabular}",
        ])
        self.assertEqual([(f.row, f.column, f.cell) for f in find_table_math_outside_math_mode(content, "table")], [(3, 1, "b_1")])


class WrapTest(unittest.TestCase):
    def test_wrapping_changes_only_the_named_cells(self) -> None:
        found = find_table_math_outside_math_mode(DEV_NOTATION, "notation_table")
        wrapped, done = wrap_table_math_cells(DEV_NOTATION, found)
        self.assertEqual(len(done), 4)
        self.assertEqual(wrapped, DEV_NOTATION.replace("\nn &", "\n$n$ &").replace("x_i &", "$x_i$ &")
                         .replace("\ns &", "\n$s$ &").replace("s^2 &", "$s^2$ &"))
        self.assertEqual(find_table_math_outside_math_mode(wrapped, "notation_table"), [])

    def test_an_unwrappable_cell_is_left_as_written(self) -> None:
        content = _table([r"VaR_\alpha & loss quantile", "n & size"])
        wrapped, done = wrap_table_math_cells(content, find_table_math_outside_math_mode(content, "notation_table"))
        self.assertEqual([f.cell for f in done], ["n"])
        self.assertIn(r"VaR_\alpha & loss", wrapped)


@unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
class CompilesTest(unittest.TestCase):
    """The real engine: the failing tables fail with "Missing $" as written
    and compile once wrapped."""

    def _compile(self, table: str) -> subprocess.CompletedProcess:
        document = (
            "\\documentclass{article}\n\\usepackage{amsmath,booktabs,tabularx}\n\\begin{document}\n"
            + table + "\n\\end{document}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "main.tex"
            tex.write_text(document, encoding="utf-8")
            return subprocess.run(["tectonic", str(tex)], cwd=tmp, capture_output=True, text=True, timeout=300)

    def test_the_failing_tables_compile_once_wrapped(self) -> None:
        for table in (DEV_NOTATION, G4_ORDERED_P, G4_TAYLOR):
            with self.subTest(table=table.splitlines()[5][:30]):
                broken = self._compile(table)
                self.assertNotEqual(broken.returncode, 0)
                self.assertIn("Missing $ inserted", broken.stdout + broken.stderr)
                fixed, _ = wrap_table_math_cells(table, find_table_math_outside_math_mode(table, "notation_table"))
                result = self._compile(fixed)
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])


def _graph() -> DocumentGraph:
    layout = SectionLayout(
        section_id="sec_notation",
        title="Notation",
        blocks=[LayoutBlock(id="blo_notation_table", kind=LayoutBlockKind.NOTATION_TABLE)],
    )
    graph = DocumentGraph()
    graph.add_node(DocumentNode(id="sec_notation", type=NodeType.SECTION, title="Notation"))
    graph.set_blueprint(
        DocumentBlueprint(
            document=DocumentSpec(kind=DocumentKind.ARTICLE, title="Table math"),
            document_class="article",
            sections=[layout],
        )
    )
    return graph


def _reply(content: str, **extra) -> str:
    return _response(_block("blo_notation_table", content, "notation_table", **extra))


class WriterLoopTest(unittest.TestCase):
    def _run(self, replies, **agent_kwargs):
        llm = RecordingLLM(list(replies))
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm, **agent_kwargs).process_node("sec_notation", _graph(), "req", output_dir=tmp)
            saved = None
            path = Path(tmp) / "req" / "sections" / "sec_notation.blocks.json"
            if path.exists():
                saved = json.loads(path.read_text())
        return llm, output, saved

    def test_the_writer_is_told_each_cell_and_its_fix_and_its_fix_is_kept(self) -> None:
        fixed = wrap_table_math_cells(DEV_NOTATION, find_table_math_outside_math_mode(DEV_NOTATION, "notation_table"))[0]
        llm, output, saved = self._run([_reply(DEV_NOTATION), _reply(fixed)])
        self.assertIsNotNone(output)
        self.assertEqual(llm.calls, 2)
        self.assertIn("row 4, column 1: 'x_i' -> '$x_i$'", llm.prompts[1])
        self.assertIn("row 6, column 1: 's^2' -> '$s^2$'", llm.prompts[1])
        self.assertIn("stops the whole document from compiling", llm.prompts[1])
        self.assertEqual(saved["blocks"][0]["content"], fixed)
        self.assertNotIn("table_math_wrapped", saved["blocks"][0]["metadata"])

    def test_on_the_last_attempt_a_whole_cell_is_wrapped_and_recorded(self) -> None:
        llm, output, saved = self._run([_reply(DEV_NOTATION)] * 3)
        self.assertIsNotNone(output)
        self.assertEqual(llm.calls, 3)
        block = saved["blocks"][0]
        self.assertIn("$x_i$ & i-th observation", block["content"])
        self.assertEqual(
            [(w["cell"], w["wrapped"], w["problems"]) for w in block["metadata"]["table_math_wrapped"]],
            [("n", "$n$", [BARE_SYMBOL]), ("x_i", "$x_i$", ["_"]), ("s", "$s$", [BARE_SYMBOL]), ("s^2", "$s^2$", ["^"])],
        )

    def test_a_mixed_cell_the_writer_never_fixes_still_fails_the_section(self) -> None:
        broken = _table([r"VaR_\alpha & loss quantile"])
        llm, output, _ = self._run([_reply(broken)] * 3)
        self.assertIsNone(output)
        self.assertEqual(llm.calls, 3)

    def test_with_the_check_disabled_the_table_is_kept_as_written(self) -> None:
        llm, output, saved = self._run([_reply(DEV_NOTATION)], enabled_validators={"bare_math_notation": False})
        self.assertIsNotNone(output)
        self.assertEqual(llm.calls, 1)
        self.assertEqual(saved["blocks"][0]["content"], DEV_NOTATION)

    def test_wrapping_before_rendering_keeps_calculation_anchors_valid(self) -> None:
        table = _table(
            ["n & [[calc:tot#0]]", "x_i & [[calc:tot#1]]", "$c$ & [[calc:tot#2]]", "$T$ & [[calc:tot]]"],
            header=r"\textbf{Symbol} & \textbf{Value}",
        )
        claim = {"claim_id": "tot", "operation": "sum", "operands": [12, 15, 8], "result": 35}
        llm = RecordingLLM([_reply(table, math_claims=[claim])])
        with tempfile.TemporaryDirectory() as tmp:
            output = TextAgent(llm_client=llm).process_node("sec_notation", _graph(), "req", output_dir=tmp, max_attempts=1)
        self.assertIsNotNone(output)
        block = output.blocks[0]
        self.assertEqual([w["cell"] for w in block.metadata["table_math_wrapped"]], ["n", "x_i"])
        self.assertIn("$x_i$ & 15", block.content)
        claims = [DeclaredCalculation.model_validate(c.model_dump()) for c in block.math_claims]
        self.assertEqual(verify_declared_anchors(block.content, claims), [])


class PromptTest(unittest.TestCase):
    def test_both_writer_prompts_state_the_table_cell_rule(self) -> None:
        for prompt in (SYSTEM_PROMPT, EXTRACT_MODE_SYSTEM_PROMPT):
            self.assertIn("A symbol or formula is math wherever it appears", prompt)
            self.assertIn("The table is compiled exactly as you write it", prompt)
            self.assertIn("right: `$x_i$ & the $i$-th value`, `$n$ & sample size`", prompt)
            self.assertIn("every\n  cell of the symbol column is math", prompt)
            # '\_' is for an underscore in a word, not for a subscript
            self.assertIn("and `\\_` for an underscore in a word", prompt)


if __name__ == "__main__":
    unittest.main()
