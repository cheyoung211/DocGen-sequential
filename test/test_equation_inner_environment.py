"""An equation block whose body is an inner amsmath environment.

Real failure (pilot `math_pilot_d_r2`/`r3`, stats sample, `derivation` section,
3 of 16 runs): the planner asked for a derivation as an `aligned` environment,
the model wrote ``\\begin{aligned}...\\end{aligned}`` as the equation block's
whole content, and ``_render_equation`` emitted it bare -- outside math mode --
because any ``\\begin{...}`` counted as a complete environment. tectonic:
"\\begin{aligned} allowed only in math mode".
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
    LatexAssembler,
)
from src.agents.planner import PLANNER_STRATEGY_PROMPT
from src.agents.text_agent import SYSTEM_PROMPT
from src.common.schemas import ContentBlock, SemanticBlockType
from src.common.state import LayoutBlock, LayoutBlockKind

# Verbatim content of the failing block (math_pilot_d_r2, derivation_equation).
PILOT_DERIVATION = (
    "\\begin{aligned}\n"
    "\\text{Error} &= E\\left[(y - \\hat{f}(x))^2\\right] \\\\\n"
    "&= E\\left[(y - E[\\hat{f}(x)] + E[\\hat{f}(x)] - \\hat{f}(x))^2\\right] \\\\\n"
    "&= E\\left[(y - E[\\hat{f}(x)])^2\\right] + E\\left[(E[\\hat{f}(x)] - \\hat{f}(x))^2\\right] \\\\\n"
    "&= \\text{Bias}^2(\\hat{f}(x)) + \\text{Var}(\\hat{f}(x)) + \\sigma^2\n"
    "\\end{aligned}"
)


def _render(content: str) -> str:
    assembler = LatexAssembler()
    assembler._rendered_labels = set()
    return assembler._render_equation(
        LayoutBlock(id="derivation_equation", kind=LayoutBlockKind.EQUATION),
        ContentBlock(block_id="derivation_equation", type=SemanticBlockType.EQUATION, content=content),
    )


class InnerEnvironmentWrappingTest(unittest.TestCase):
    def test_aligned_body_is_wrapped_in_one_labeled_equation(self) -> None:
        rendered = _render(PILOT_DERIVATION)
        self.assertTrue(rendered.startswith("\\begin{equation}\n\\begin{aligned}"))
        self.assertTrue(rendered.endswith("\\label{eq:derivation_equation}\n\\end{equation}"))
        self.assertEqual(rendered.count("\\label{"), 1)

    def test_other_inner_environments_are_wrapped_too(self) -> None:
        for content in (
            "\\begin{split} a &= b \\\\ &= c \\end{split}",
            "\\begin{cases} 1 & x > 0 \\\\ 0 & \\text{otherwise} \\end{cases}",
            "\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}",
            # an inner environment that does not open the body
            "f(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & \\text{otherwise} \\end{cases}",
        ):
            with self.subTest(content=content):
                rendered = _render(content)
                self.assertTrue(rendered.startswith("\\begin{equation}\n"))
                self.assertTrue(rendered.endswith("\\end{equation}"))

    def test_display_environment_is_still_left_as_its_own_environment(self) -> None:
        rendered = _render("\\begin{gather}\nx = 1\n\\end{gather}")
        self.assertTrue(rendered.startswith("\\begin{gather}\n\\label{eq:derivation_equation}"))
        self.assertNotIn("\\begin{equation}", rendered)

    def test_dollar_wrapped_aligned_body_is_unwrapped_then_wrapped(self) -> None:
        rendered = _render("$$\\begin{aligned} a &= b \\end{aligned}$$")
        self.assertNotIn("$", rendered)
        self.assertTrue(rendered.startswith("\\begin{equation}\n\\begin{aligned}"))

    def test_every_allowed_equation_environment_is_classified(self) -> None:
        # Every EQUATION-allowed environment is either display (opens math
        # mode itself) or inner (gets wrapped); the display set must not name
        # anything the block type does not allow.
        self.assertLessEqual(DISPLAY_MATH_ENVIRONMENTS, ALLOWED_ENVIRONMENTS[SemanticBlockType.EQUATION])
        self.assertNotIn("aligned", DISPLAY_MATH_ENVIRONMENTS)


class PromptsAskForAlignedTest(unittest.TestCase):
    def test_planner_asks_for_aligned_not_align(self) -> None:
        self.assertIn("one `aligned`\n       environment body, not `align`", PLANNER_STRATEGY_PROMPT)
        self.assertNotIn("`align`/`aligned`", PLANNER_STRATEGY_PROMPT)
        self.assertNotIn("\b", PLANNER_STRATEGY_PROMPT)  # non-raw string: no stray backspace

    def test_text_agent_asks_for_aligned_not_align(self) -> None:
        self.assertIn("\\begin{aligned}...\\end{aligned}", SYSTEM_PROMPT)
        self.assertIn("Do not use `align`", SYSTEM_PROMPT)


class EquationBodyCheckedAtGenerationTest(unittest.TestCase):
    """Pilot math_pilot_f_r4 (stats, derivation): an aligned body followed by a
    prose paragraph with inline math reached the assembler, which raised an
    integration error -- a stage with no repair. The same rule now rejects
    the block while it is generated, so the writer gets a retry."""

    def _codes(self, content: str) -> list:
        from src.agents.text_agent import TextAgent

        class _NoLLM:
            model_name = "none"

        agent = TextAgent(llm_client=_NoLLM())
        block = ContentBlock(block_id="eq", type=SemanticBlockType.EQUATION, content=content)
        return [e.code for e in agent._validate_one_block(block, LayoutBlock(id="eq", kind=LayoutBlockKind.EQUATION))]

    def test_an_aligned_body_followed_by_prose_is_rejected_while_generating(self) -> None:
        content = PILOT_DERIVATION + "\n\nThe derivation begins with $E[(y - \\hat{f}(x))^2]$ and expands it."
        self.assertIn("equation_shape", self._codes(content))
        with self.assertRaises(ValueError):
            _render(content)  # the assembler applies the same rule

    def test_a_plain_aligned_body_still_passes(self) -> None:
        self.assertNotIn("equation_shape", self._codes(PILOT_DERIVATION))


@unittest.skipUnless(shutil.which("tectonic"), "tectonic not installed")
class PilotDerivationCompilesTest(unittest.TestCase):
    def test_pilot_derivation_compiles(self) -> None:
        body = _render(PILOT_DERIVATION)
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
            self.assertTrue((Path(tmp) / "main.pdf").exists())


if __name__ == "__main__":
    unittest.main()
