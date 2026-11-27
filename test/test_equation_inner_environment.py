"""Equation blocks use only environments that open math mode themselves.

Real failure (pilot ``math_pilot_d_r2``/``r3``, stats sample, ``derivation``
section, 3 of 16 runs): the planner asked for a derivation as an
``align``/``aligned`` environment, the model wrote
``\\begin{aligned}...\\end{aligned}`` as the equation block's whole content,
and ``_render_equation`` emitted it bare -- outside math mode. tectonic:
"\\begin{aligned} allowed only in math mode".

User decision 2026-11-27: write several aligned lines as one ``align`` (which
opens math mode itself) and never ``aligned``/``split``. The planner and
TextAgent ask for ``align``; TextAgent refuses ``aligned``/``split`` in an
equation block while generating (the writer gets a retry). The assembler
still wraps a body that does not open with a display environment
(``cases``, a matrix, or an ``aligned`` that slipped through with the
validator disabled) in ``equation``, so it never compiles outside math mode.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.agents.latex_assembler import (
    ALLOWED_ENVIRONMENTS,
    DISPLAY_MATH_ENVIRONMENTS,
    INNER_ALIGNMENT_ENVIRONMENTS,
    LatexAssembler,
)
from src.agents.planner import PLANNER_STRATEGY_PROMPT
from src.agents.text_agent import REMEDIATION_HINTS, SYSTEM_PROMPT, TextAgent
from src.common.schemas import ContentBlock, SemanticBlockType
from src.common.state import LayoutBlock, LayoutBlockKind

_LINES = (
    "\\text{Error} &= E\\left[(y - \\hat{f}(x))^2\\right] \\\\\n"
    "&= E\\left[(y - E[\\hat{f}(x)] + E[\\hat{f}(x)] - \\hat{f}(x))^2\\right] \\\\\n"
    "&= E\\left[(y - E[\\hat{f}(x)])^2\\right] + E\\left[(E[\\hat{f}(x)] - \\hat{f}(x))^2\\right] \\\\\n"
    "&= \\text{Bias}^2(\\hat{f}(x)) + \\text{Var}(\\hat{f}(x)) + \\sigma^2\n"
)
#: Verbatim content of the failing block (math_pilot_d_r2, derivation_equation).
PILOT_DERIVATION = "\\begin{aligned}\n" + _LINES + "\\end{aligned}"
#: The same lines as the environment the user asked for.
ALIGN_DERIVATION = "\\begin{align}\n" + _LINES + "\\end{align}"


def _render(content: str) -> str:
    assembler = LatexAssembler()
    assembler._rendered_labels = set()
    return assembler._render_equation(
        LayoutBlock(id="derivation_equation", kind=LayoutBlockKind.EQUATION),
        ContentBlock(block_id="derivation_equation", type=SemanticBlockType.EQUATION, content=content),
    )


class _NoLLM:
    model_name = "none"


def _errors(content: str) -> list:
    agent = TextAgent(llm_client=_NoLLM())
    block = ContentBlock(block_id="eq", type=SemanticBlockType.EQUATION, content=content)
    return agent._validate_one_block(block, LayoutBlock(id="eq", kind=LayoutBlockKind.EQUATION))


class OnlySelfOpeningEnvironmentsTest(unittest.TestCase):
    def test_aligned_and_split_are_refused_while_generating_and_told_to_use_align(self) -> None:
        for name in ("aligned", "split"):
            with self.subTest(name=name):
                errors = _errors(f"\\begin{{{name}}}\na &= b \\\\\n&= c\n\\end{{{name}}}")
                [error] = [e for e in errors if e.code == "forbidden_environment"]
                self.assertIn("\\begin{align}...\\end{align}", str(error))
        self.assertIn("never `aligned` or `split`", REMEDIATION_HINTS["forbidden_environment"])

    def test_align_and_the_other_display_environments_pass(self) -> None:
        for content in (ALIGN_DERIVATION, "\\begin{gather}\nx = 1\n\\end{gather}", "E = mc^2",
                        "f(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & \\text{otherwise} \\end{cases}"):
            with self.subTest(content=content[:30]):
                self.assertEqual(_errors(content), [])

    def test_the_inner_alignment_environments_are_not_allowed_in_equation_blocks(self) -> None:
        allowed = ALLOWED_ENVIRONMENTS[SemanticBlockType.EQUATION]
        self.assertEqual(allowed & INNER_ALIGNMENT_ENVIRONMENTS, set())
        self.assertLessEqual(DISPLAY_MATH_ENVIRONMENTS, allowed)

    def test_the_prompts_ask_for_align(self) -> None:
        self.assertIn("one complete `align`\n       environment, which opens math mode itself; never `aligned`",
                      PLANNER_STRATEGY_PROMPT)
        self.assertNotIn("\b", PLANNER_STRATEGY_PROMPT)  # non-raw string: no stray backspace
        self.assertIn("write `\\begin{align}...\\end{align}`; never `aligned` or `split`", SYSTEM_PROMPT)


class LabelPlacementTest(unittest.TestCase):
    def test_a_multiline_align_gets_its_label_right_after_begin(self) -> None:
        rendered = _render(ALIGN_DERIVATION)
        self.assertTrue(rendered.startswith("\\begin{align}\n\\label{eq:derivation_equation}\n\\text{Error}"))
        self.assertNotIn("\\begin{equation}", rendered)

    def test_a_one_line_align_keeps_its_label_inside_the_environment(self) -> None:
        rendered = _render("\\begin{align} x &= 1 \\end{align}")
        self.assertEqual(rendered, "\\begin{align}\n\\label{eq:derivation_equation} x &= 1 \\end{align}")


class AssemblerFallbackTest(unittest.TestCase):
    """What the assembler does with a body that does not open math mode."""

    def test_an_aligned_body_that_slipped_through_is_wrapped_not_emitted_bare(self) -> None:
        rendered = _render(PILOT_DERIVATION)
        self.assertTrue(rendered.startswith("\\begin{equation}\n\\begin{aligned}"))
        self.assertTrue(rendered.endswith("\\label{eq:derivation_equation}\n\\end{equation}"))

    def test_cases_and_matrices_are_wrapped(self) -> None:
        for content in (
            "\\begin{cases} 1 & x > 0 \\\\ 0 & \\text{otherwise} \\end{cases}",
            "\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}",
            "f(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & \\text{otherwise} \\end{cases}",
        ):
            with self.subTest(content=content):
                rendered = _render(content)
                self.assertTrue(rendered.startswith("\\begin{equation}\n"))
                self.assertTrue(rendered.endswith("\\end{equation}"))


class EquationBodyCheckedAtGenerationTest(unittest.TestCase):
    """Pilot math_pilot_f_r4 (stats, derivation): an aligned body followed by a
    prose paragraph with inline math reached the assembler, which raised an
    integration error -- a stage with no repair. The same rule now rejects
    the block while it is generated, so the writer gets a retry."""

    def test_a_body_followed_by_prose_is_rejected_while_generating(self) -> None:
        content = "x = \\frac{a}{b}\n\nThe derivation begins with $E[(y - \\hat{f}(x))^2]$ and expands it."
        self.assertIn("equation_shape", [e.code for e in _errors(content)])
        with self.assertRaises(ValueError):
            _render(content)  # the assembler applies the same rule


@unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
class CompilesTest(unittest.TestCase):
    def _compile(self, body: str) -> None:
        document = (
            "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n"
            "\\section{Derivation}\n" + body + "\nSee Eq.~\\eqref{eq:derivation_equation}.\n\\end{document}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "main.tex"
            tex.write_text(document, encoding="utf-8")
            result = subprocess.run(
                ["tectonic", "--keep-logs", str(tex)], cwd=tmp, capture_output=True, text=True, timeout=300
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            log = (Path(tmp) / "main.log").read_text(encoding="utf-8", errors="replace")
            # LaTeX warns "Reference `eq:...' on page N undefined" when the label is not inside a numbered env
            self.assertNotIn("eq:derivation_equation' on page", log)

    def test_the_pilot_derivation_written_as_align_compiles_and_is_citable(self) -> None:
        self._compile(_render(ALIGN_DERIVATION))

    def test_a_one_line_align_compiles(self) -> None:
        self._compile(_render("\\begin{align} x &= 1 \\end{align}"))

    def test_the_wrapped_fallback_compiles(self) -> None:
        self._compile(_render(PILOT_DERIVATION))


if __name__ == "__main__":
    unittest.main()
