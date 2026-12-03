"""Source-based contract satisfaction (2026-12-03): the same rules for a
pipeline document and a single-LLM document, read from main.tex alone."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.dataset.schemas import BenchmarkItem, ComponentType
from src.evaluation.metrics.contract_tex import (
    COMPONENT_RULES,
    TexDocument,
    evaluate_contract_tex,
    expand_source,
    named_categories,
    split_sections,
)

BENCH = Path(__file__).resolve().parents[1] / "dataset2/long_benchmark/benchmark_v2_long.jsonl"


def doc(preamble: str, body: str) -> TexDocument:
    return TexDocument.from_source(f"\\documentclass{{article}}\n{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}")


def holds(kind: ComponentType, d: TexDocument, description: str = "") -> bool:
    return COMPONENT_RULES[kind][1](d, description)


class SourceReadingTest(unittest.TestCase):
    def test_inputs_are_expanded_and_comments_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sections").mkdir()
            (root / "main.tex").write_text("\\begin{document}\n\\input{sections/a}\n% \\section{Hidden}\n\\end{document}\n")
            (root / "sections" / "a.tex").write_text("\\section{Shown} text 50\\% done % a comment\n")
            source = expand_source(root)
        self.assertIn("\\section{Shown} text 50\\% done", source)
        self.assertNotIn("Hidden", source)
        self.assertNotIn("a comment", source)

    def test_sections_are_chapters_and_sections(self) -> None:
        body = "\\chapter{1. Intro}\nA\n\\section*{Key Result: $f$}\nB\n\\subsection{Inner}\nC\n"
        self.assertEqual([t for t, _ in split_sections(body)], ["Intro", "Key Result:"])
        self.assertIn("Inner", split_sections(body)[1][1])


class PreambleEnvironmentTest(unittest.TestCase):
    def test_a_box_the_document_defines_is_a_box(self) -> None:
        for preamble in ("\\newtcolorbox{riskbox}{colback=red!5}",
                         "\\newtcolorbox[auto counter]{riskbox}[1][]{title=#1}",
                         "\\newmdenv[linewidth=1pt]{riskbox}",
                         "\\newenvironment{riskbox}{\\begin{tcolorbox}}{\\end{tcolorbox}}",
                         "\\newenvironment{riskbox}[1]{\\par\\fbox\\bgroup}{\\egroup}"):
            with self.subTest(preamble=preamble[:30]):
                d = doc(preamble, "\\begin{riskbox}Watch out.\\end{riskbox}")
                self.assertTrue(holds(ComponentType.RISK_CALLOUT, d))
                self.assertTrue(holds(ComponentType.BOXED_RESULT, d))

    def test_an_environment_that_draws_no_box_is_not_a_box(self) -> None:
        d = doc("\\newenvironment{riskbox}{\\par\\textbf{Risk.}}{\\par}", "\\begin{riskbox}Watch out.\\end{riskbox}")
        self.assertFalse(holds(ComponentType.RISK_CALLOUT, d))
        self.assertFalse(holds(ComponentType.RISK_CALLOUT, doc("", "\\textbf{Risk Considerations:} watch out.")))

    def test_a_theorem_environment_counts_by_its_printed_name(self) -> None:
        d = doc("\\newtheorem{dfn}[thm]{Definition}\n\\newtheorem{thm}{Theorem}", "\\begin{dfn}A set is...\\end{dfn}")
        self.assertTrue(holds(ComponentType.DEFINITION, d))
        self.assertFalse(holds(ComponentType.THEOREM, d))
        self.assertFalse(holds(ComponentType.DEFINITION, doc("", "We define the system as a set.")))

    def test_a_tcb_theorem_is_a_box_and_a_label(self) -> None:
        d = doc("\\newtcbtheorem[number within=section]{mydef}{Definition}{}{def}", "\\begin{mydef}{Limit}{lim}x\\end{mydef}")
        self.assertTrue(holds(ComponentType.DEFINITION, d))
        self.assertTrue(holds(ComponentType.CALLOUT, d))


def table(caption: str, rows: str) -> str:
    return f"\\begin{{table}}\\caption{{{caption}}}\\begin{{tabular}}{{ll}}{rows}\\end{{tabular}}\\end{{table}}"


class TableRuleTest(unittest.TestCase):
    FRAMEWORK = "Present the categorical framework in a table, using the exact category names and order used throughout the document."

    def test_a_categorical_framework_request_takes_a_classification_table(self) -> None:
        d = doc("", table("Categorical Framework of Complexity Classes", "Class & Example \\\\ P & sorting \\\\"))
        self.assertTrue(holds(ComponentType.COMPARISON_TABLE, d, self.FRAMEWORK))
        self.assertFalse(holds(ComponentType.COMPARISON_TABLE, d, "Compare The Bootstrap to a related method or setting in a table."))

    def test_a_terminology_table_may_be_shown_by_the_categories_it_defines(self) -> None:
        description = "Define the categories market risk, credit risk, liquidity risk, operational risk in a terminology table."
        self.assertEqual(named_categories(description), ["market risk", "credit risk", "liquidity risk", "operational risk"])
        two = doc("", table("Key Financial Risk Categories", "Market Risk & loss \\\\ Credit Risk & default \\\\"))
        one = doc("", table("Key Financial Risk Categories", "Market Risk & loss \\\\ Interest & rate \\\\"))
        self.assertTrue(holds(ComponentType.TERMINOLOGY_TABLE, two, description))
        self.assertFalse(holds(ComponentType.TERMINOLOGY_TABLE, one, description))
        self.assertTrue(holds(ComponentType.TERMINOLOGY_TABLE, doc("", table("Glossary", "a & b \\\\")), description))

    def test_named_categories_needs_the_request_pattern(self) -> None:
        self.assertEqual(named_categories(self.FRAMEWORK), [])
        self.assertEqual(named_categories("Compare the categories CAPM, systematic risk, beta in a table using the same order."),
                         ["CAPM", "systematic risk", "beta"])


class EvaluateTest(unittest.TestCase):
    def test_no_document_gives_an_empty_result(self) -> None:
        item = BenchmarkItem.model_validate(json.loads(BENCH.read_text().splitlines()[0]))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(evaluate_contract_tex(Path(tmp), item).overall)

    def test_a_document_scores_every_category(self) -> None:
        item = BenchmarkItem.model_validate(json.loads(BENCH.read_text().splitlines()[0]))
        body = "\n".join(f"\\section{{{s.title}}}\n" + " ".join(s.required_points) for s in item.required_sections)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "main.tex").write_text(f"\\documentclass{{article}}\\begin{{document}}{body}\\end{{document}}")
            result = evaluate_contract_tex(Path(tmp), item)
        self.assertEqual(result.required_sections, 1.0)
        self.assertIsNotNone(result.required_components)
        self.assertEqual(len(result.details["required_components"]), len(item.required_components))


if __name__ == "__main__":
    unittest.main()
