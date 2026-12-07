"""LLM-judged contract satisfaction (2026-12-04): quote checking, voting, the
DOC-ALIGN checklist, and the two-phase SEC-POINT flow, with a scripted judge."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from src.dataset.schemas import BenchmarkItem, DependencyRelation
from src.evaluation.metrics.contract_semantic import (
    SYSTEM_PROMPT,
    doc_checklist,
    doc_checklist_v3,
    doc_prompt_fingerprint,
    evaluate_contract_semantic,
    evaluate_document_alignment,
    is_self_description,
    purpose_parts,
    evidence_found,
    evidence_match,
    normalize_for_quote,
    overview_parts,
    parse_answer,
    prompt_fingerprint,
    rescore_result,
    ShownText,
    _entries,
    _verdict,
    vote,
)
from src.evaluation.schemas import SemanticJudgeConfig, SemanticSample, SemanticVerdict

BENCH = Path(__file__).resolve().parents[1] / "dataset2/long_benchmark/benchmark_v2_long.jsonl"
ITEMS = [BenchmarkItem.model_validate(json.loads(line)) for line in BENCH.read_text().splitlines() if line.strip()]


class QuoteTest(unittest.TestCase):
    SOURCE = normalize_for_quote(r"Let $x_n \to L$ as $n\to\infty$, and we assume the series converges absolutely.")

    def test_a_quote_matches_its_source_or_its_rendering(self) -> None:
        self.assertTrue(evidence_found("we assume the series converges absolutely", self.SOURCE))
        self.assertTrue(evidence_found(r"Let $x_n \to L$ as $n\to\infty$, and we assume", self.SOURCE))
        self.assertTrue(evidence_found("Let x_n → L as n→∞, and we assume", self.SOURCE))

    def test_a_quote_may_join_passages_that_are_apart(self) -> None:
        source = normalize_for_quote("First we fix the prior distribution. Then many other words follow here. "
                                     "Finally the posterior is proportional to the product.")
        self.assertTrue(evidence_found("Let ... we assume the series converges", self.SOURCE))
        self.assertTrue(evidence_found("First we fix the prior distribution. Finally the posterior is proportional", source))
        self.assertTrue(evidence_found("First we fix the prior distribution | the posterior is proportional", source))
        self.assertFalse(evidence_found("First we fix the prior distribution. Finally the prior is proportional", source))

    def test_a_json_line_break_left_in_a_quote_is_a_break(self) -> None:
        source = normalize_for_quote("\\section{Common Pitfalls}\\label{sec:p}\nOne of the most pervasive errors is $\\nabla f$ here.")
        self.assertTrue(evidence_found("Common Pitfalls\\n\\n\\label{sec:p}\\n\\nOne of the most pervasive errors", source))
        self.assertTrue(evidence_found("the most pervasive errors is $\\nabla f$ here", source))
        self.assertTrue(evidence_found("Common Pitfalls\\nthe most pervasive errors is", normalize_for_quote("Common Pitfalls\nthe most pervasive errors is")))

    def test_a_formula_quote_is_compared_character_for_character(self) -> None:
        shown = ShownText.of("Then \\begin{align} \\pi(\\theta|y) &= \\frac{P(y|\\theta)\\pi(\\theta)}{P(y)} \\end{align} holds.")
        self.assertTrue(evidence_found("\\pi(\\theta|y) &= \\frac{P(y|\\theta)\\pi(\\theta)}{P(y)}", shown))
        self.assertTrue(evidence_found("$\\pi(\\theta|y) &= \\frac{P(y|\\theta) \\pi(\\theta)}{P(y)}$", shown))
        self.assertFalse(evidence_found("\\pi(\\theta|y) &= \\frac{P(\\theta)}{P(y)}", shown))
        self.assertFalse(evidence_found("$\\pi(y)$", shown))

    def test_a_formula_quote_may_join_the_rows_of_an_align(self) -> None:
        shown = ShownText.of("\\begin{align} \\pi(\\theta|y) &= \\frac{P(y|\\theta)\\pi(\\theta)}{P(y)} \\label{eq:b} \\\\\n"
                             " &= \\frac{\\mathcal{L}(\\theta)\\pi(\\theta)}{\\int \\mathcal{L}(\\theta)\\pi(\\theta)\\,d\\theta} \\end{align}")
        self.assertTrue(evidence_found("$\\pi(\\theta|y) = \\frac{P(y|\\theta)\\pi(\\theta)}{P(y)} = "
                                       "\\frac{\\mathcal{L}(\\theta)\\pi(\\theta)}{\\int \\mathcal{L}(\\theta)\\pi(\\theta)\\,d\\theta}$", shown))

    def test_a_loosely_copied_quote_is_near_and_another_text_is_not(self) -> None:
        shown = ShownText.of("The weighted average cost of capital serves as the foundational metric for corporate "
                             "valuation and capital budgeting, representing the blended opportunity cost of the firm.")
        exact = "serves as the foundational metric for corporate valuation and capital budgeting"
        loose = ("The weighted average cost of capital serves as the foundational benchmark for corporate valuation "
                 "and capital budgeting, representing the blended opportunity cost of the firm.")
        other = "The cost of equity is estimated with the capital asset pricing model and a market risk premium."
        self.assertEqual(evidence_match(exact, shown), "verbatim")
        self.assertEqual(evidence_match(loose, shown), "near")
        self.assertIsNone(evidence_match(other, shown))
        self.assertFalse(evidence_found(loose, shown))

    def test_a_rendered_symbol_matches_its_latex(self) -> None:
        source = normalize_for_quote("captured by the likelihood function, $\\mathcal{L}(\\theta)$, which is proportional to")
        self.assertTrue(evidence_found("captured by the likelihood function, ℒ(θ), which is proportional to", source))

    def test_a_short_or_invented_quote_is_not_evidence(self) -> None:
        self.assertFalse(evidence_found("converges absolutely", self.SOURCE))
        self.assertFalse(evidence_found("we assume the sequence is bounded", self.SOURCE))
        self.assertFalse(evidence_found("", self.SOURCE))


class AnswerTest(unittest.TestCase):
    def test_latex_in_a_quote_survives_parsing(self) -> None:
        text = 'Here: {"points": [{"id": "P1", "verdict": "pass", "evidence": "so \\frac{a}{b} = \\alpha holds", "reason": "ok"}]}'
        self.assertEqual(parse_answer(text)["points"][0]["evidence"], "so \\frac{a}{b} = \\alpha holds")
        self.assertIsNone(parse_answer("no json here"))
        self.assertIsNone(parse_answer(""))

    def test_ids_and_verdicts_are_read_loosely(self) -> None:
        answer = {"points": [{"id": "p1", "verdict": "Pass."}, {"id": 2, "verdict": "FAILED"}, {"verdict": "pass"}, "junk"]}
        entries = _entries(answer, "points", "P")
        self.assertEqual(sorted(entries), ["P1", "P2", "P3"])
        self.assertEqual([_verdict(entries[k]["verdict"]) for k in ("P1", "P2", "P3")], ["pass", "fail", "pass"])
        self.assertIsNone(_verdict("partially"))
        self.assertEqual(_entries({"points": "none"}, "points", "P"), {})

    def test_n_a_is_a_verdict_only_where_allowed(self) -> None:
        self.assertEqual(_verdict("N/A", allow_na=True), "n/a")
        self.assertEqual(_verdict("not applicable", allow_na=True), "n/a")
        self.assertIsNone(_verdict("n/a"))
        na = SemanticSample(verdict="n/a", valid=True)
        p = SemanticSample(verdict="pass", valid=True)
        self.assertEqual(vote([na, na, p])[0], SemanticVerdict.NOT_APPLICABLE)
        self.assertEqual(vote([na, p])[0], SemanticVerdict.UNKNOWN)
        self.assertEqual(vote([na, p, p])[2], {"pass": 2, "fail": 0, "invalid": 0, "n/a": 1})

    def test_the_majority_of_valid_samples_decides(self) -> None:
        p, f, bad = (SemanticSample(verdict="pass", valid=True), SemanticSample(verdict="fail", valid=True),
                     SemanticSample(verdict="pass", valid=False))
        self.assertEqual(vote([p, p, f])[0], SemanticVerdict.PASS)
        self.assertEqual(vote([p, f, bad]), (SemanticVerdict.UNKNOWN, None, {"pass": 1, "fail": 1, "invalid": 1}))
        self.assertEqual(vote([])[0], SemanticVerdict.UNKNOWN)


class ChecklistTest(unittest.TestCase):
    def test_every_overview_follows_the_template(self) -> None:
        for item in ITEMS:
            parts = overview_parts(item)
            self.assertIsNotNone(parts, item.sample_id)
            self.assertTrue(2 <= len(parts["concepts"]) <= 4, (item.sample_id, parts["concepts"]))

    def test_a_title_containing_for_is_cut_at_the_audience(self) -> None:
        item = next(i for i in ITEMS if i.title == "Newton's Method for Root Finding")
        self.assertTrue(all(" for " not in c for c in overview_parts(item)["concepts"]))

    def test_the_checklist_has_topic_concepts_purpose_and_audience(self) -> None:
        ids = [d.target_id for d in doc_checklist(ITEMS[0])]
        self.assertEqual(ids[0], "title")
        self.assertEqual(ids[-2:], ["purpose", "audience"])
        self.assertTrue(all(i.startswith("cover#") for i in ids[1:-2]))
        self.assertFalse(any("compile-ready" in d.text for d in doc_checklist(ITEMS[0])))

    def test_the_fingerprint_is_stable(self) -> None:
        self.assertEqual(prompt_fingerprint(), prompt_fingerprint())


# --- a scripted judge -----------------------------------------------------------------

def _shown(user: str) -> List[str]:
    return re.findall(r"<<<\n(.*?)\n>>>", user, re.S)


def _quote(text: str, words: int = 8) -> str:
    body = text.split("\n", 1)[1] if "\n" in text else text
    return " ".join(body.split()[:words])


class ScriptedJudge:
    def __init__(self, answer: Callable[[str], List[dict]]) -> None:
        self.answer, self.calls = answer, []
        self.config = SemanticJudgeConfig(judge_model="scripted", base_url="", prompt_version="test",
                                          n_samples=3, temperature=0.0, max_tokens=0)

    def ask(self, system: str, user: str) -> Tuple[List[str], Dict[str, int]]:
        self.calls.append(user)
        return [json.dumps(a) for a in self.answer(user)], {"calls": 1}


MARKER = "Every listed requirement is met by this marker passage in the closing section."


def answer(user: str) -> List[dict]:
    if user.startswith("Document contract:"):
        n = len(re.findall(r"^D\d+\. ", user, re.M))
        good = {"items": [{"id": f"D{k}", "verdict": "pass", "evidence": _quote(_shown(user)[0]), "reason": ""} for k in range(1, n + 1)]}
        invented = {"items": [{"id": f"D{k}", "verdict": "pass", "evidence": "a sentence the document never contains at all", "reason": ""}
                              for k in range(1, n + 1)]}
        return [good, good, invented]
    if "Contract rule:" in user:
        source, target = _shown(user)
        return [{"verdict": "fail", "target_evidence": _quote(target), "source_evidence": _quote(source), "reason": "overreach"}] * 3
    if "ANY part of the document" in user:
        keys = re.findall(r"^(Q\d+)\. ", user, re.M)
        return [{"points": [{"id": k, "verdict": "pass", "evidence": MARKER, "reason": ""} for k in keys]}] * 3
    text = _shown(user)[0]
    n = len(re.findall(r"^P\d+\. ", user, re.M))
    points = [{"id": "P1", "verdict": "pass", "evidence": _quote(text), "reason": ""}]
    points += [{"id": f"P{k}", "verdict": "fail", "evidence": "", "reason": ""} for k in range(2, n + 1)]
    return [{"points": points, "purpose": {"verdict": "pass", "evidence": _quote(text), "reason": ""}}] * 3


def write_document(root: Path, item: BenchmarkItem, skip: Tuple[str, ...] = ()) -> None:
    parts = []
    for n, section in enumerate(item.required_sections):
        if section.section_id in skip:
            continue
        parts.append(f"\\section{{{section.title}}}\nThis is the body of section number {n} with plain words for the judge to quote.\n")
    parts.append(f"\\section{{Closing}}\n{MARKER}\n")
    (root / "main.tex").write_text("\\documentclass{article}\n\\begin{document}\n" + "\n".join(parts) + "\\end{document}\n")


class EvaluateTest(unittest.TestCase):
    ITEM = next(i for i in ITEMS if any(d.relation == DependencyRelation.MUST_BE_CONSISTENT_WITH for d in i.cross_section_dependencies))

    def run_on(self, skip: Tuple[str, ...] = ()):
        judge = ScriptedJudge(answer)
        with tempfile.TemporaryDirectory() as tmp:
            write_document(Path(tmp), self.ITEM, skip)
            return evaluate_contract_semantic(Path(tmp), self.ITEM, judge), judge

    def test_a_point_failed_in_its_section_passes_when_met_elsewhere(self) -> None:
        result, judge = self.run_on()
        points = {j.target_id: j for j in result.judgments if j.criterion_id == "SEC-POINT"}
        self.assertEqual(len(points), sum(len(s.required_points) for s in self.ITEM.required_sections))
        first = self.ITEM.required_sections[0]
        self.assertEqual(points[f"{first.section_id}#p1"].verdict, SemanticVerdict.PASS)
        self.assertFalse(points[f"{first.section_id}#p1"].elsewhere)
        second = points[f"{first.section_id}#p2"]
        self.assertEqual((second.verdict, second.elsewhere, second.location), (SemanticVerdict.PASS, True, "Closing"))
        self.assertEqual(second.votes, {"section_pass": 0, "section_fail": 3, "section_invalid": 0, "pass": 3, "fail": 0, "invalid": 0})
        self.assertEqual(result.sec_point, 1.0)
        self.assertEqual(sum(1 for c in judge.calls if "ANY part of the document" in c), 1)

    def test_consistency_and_document_items_are_voted_on_checked_quotes(self) -> None:
        result, _ = self.run_on()
        cons = [j for j in result.judgments if j.criterion_id == "DEP-CONS"]
        self.assertTrue(cons and all(j.verdict == SemanticVerdict.FAIL for j in cons))
        self.assertTrue(all("::" in j.target_id for j in cons))
        self.assertEqual(result.dep_cons, 0.0)
        doc = [j for j in result.judgments if j.criterion_id == "DOC-ALIGN"]
        self.assertEqual([j.target_id for j in doc], [d.target_id for d in doc_checklist(self.ITEM)])
        self.assertTrue(all(j.votes == {"pass": 2, "fail": 0, "invalid": 1} for j in doc))
        self.assertEqual(result.doc_alignment, 1.0)
        self.assertEqual(result.sec_purpose, 1.0)

    def test_a_missing_section_fails_without_a_call_and_its_points_go_to_the_document(self) -> None:
        dep = next(d for d in self.ITEM.cross_section_dependencies if d.relation == DependencyRelation.MUST_BE_CONSISTENT_WITH)
        result, judge = self.run_on(skip=(dep.target_sections[0],))
        purpose = {j.target_id: j for j in result.judgments if j.criterion_id == "SEC-PURPOSE"}
        self.assertEqual(purpose[dep.target_sections[0]].verdict, SemanticVerdict.FAIL)
        self.assertEqual(purpose[dep.target_sections[0]].samples, [])
        cons = next(j for j in result.judgments if j.target_id == f"{dep.dependency_id}::{dep.target_sections[0]}")
        self.assertIn("no matching heading", cons.reason)
        self.assertFalse(any("Contract rule:" in c for c in judge.calls))
        missing = next(s for s in self.ITEM.required_sections if s.section_id == dep.target_sections[0])
        if missing.required_points:
            point = next(j for j in result.judgments if j.target_id == f"{missing.section_id}#p1")
            self.assertTrue(point.elsewhere)

    def test_rescoring_the_same_answers_gives_the_same_verdicts(self) -> None:
        judge = ScriptedJudge(answer)
        with tempfile.TemporaryDirectory() as tmp:
            write_document(Path(tmp), self.ITEM)
            result = evaluate_contract_semantic(Path(tmp), self.ITEM, judge)
            again = rescore_result(result, Path(tmp), self.ITEM)
        self.assertEqual([(j.target_id, j.verdict, j.elsewhere, j.votes) for j in again.judgments],
                         [(j.target_id, j.verdict, j.elsewhere, j.votes) for j in result.judgments])
        self.assertEqual((again.sec_point, again.dep_cons, again.doc_alignment), (result.sec_point, result.dep_cons, result.doc_alignment))
        self.assertEqual(again.judge.extra["evidence_rule"], "verbatim_or_trigram0.8")

    def test_a_conditional_point_that_does_not_arise_is_n_a_and_out_of_the_score(self) -> None:
        def na_answer(user: str) -> List[dict]:
            if "Required section:" in user:
                text = _shown(user)[0]
                n = len(re.findall(r"^P\d+\. ", user, re.M))
                points = [{"id": f"P{k}", "verdict": "pass", "evidence": _quote(text), "reason": ""} for k in range(1, n)]
                points.append({"id": f"P{n}", "verdict": "n/a", "evidence": "", "reason": "no such case"})
                return [{"points": points, "purpose": {"verdict": "pass", "evidence": _quote(text), "reason": ""}}] * 3
            return answer(user)
        judge = ScriptedJudge(na_answer)
        with tempfile.TemporaryDirectory() as tmp:
            write_document(Path(tmp), self.ITEM)
            result = evaluate_contract_semantic(Path(tmp), self.ITEM, judge)
        na = [j for j in result.judgments if j.verdict == SemanticVerdict.NOT_APPLICABLE]
        self.assertEqual(len(na), sum(1 for s in self.ITEM.required_sections if s.required_points))
        self.assertFalse(any("ANY part of the document" in c for c in judge.calls))
        self.assertEqual(result.sec_point, 1.0)
        self.assertEqual(result.not_applicable["SEC-POINT"], len(na))
        self.assertIn("Reading rules:", SYSTEM_PROMPT)

    def test_no_document_gives_an_empty_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate_contract_semantic(Path(tmp), self.ITEM, ScriptedJudge(answer))
        self.assertIsNone(result.overall)
        self.assertEqual(result.errors, ["no main.tex body"])


if __name__ == "__main__":
    unittest.main()


# --- DOC-ALIGN v3 (content-only) -------------------------------------------------------

class DocAlignV3Test(unittest.TestCase):
    ITEM = ITEMS[3]

    def test_every_purpose_splits_into_three_parts_and_there_is_no_audience_item(self) -> None:
        for item in ITEMS:
            parts = purpose_parts(item)
            self.assertIsNotNone(parts, item.sample_id)
            self.assertEqual(len(parts), 3)
            ids = [d.target_id for d in doc_checklist_v3(item)]
            self.assertEqual(ids[0], "title")
            self.assertNotIn("audience", ids)
            self.assertEqual([i for i in ids if i.startswith("purpose:")], [f"purpose:{p}" for p, _ in parts])
        self.assertNotEqual(doc_prompt_fingerprint(), prompt_fingerprint())

    def test_self_description_is_told_from_content(self) -> None:
        for quote in ("This report provides a rigorous analysis of Discounted Cash Flow Valuation.",
                      "Section 5 derived the estimator and Section 6 interpreted it.",
                      "In Section~\\ref{sec:proof} we present a proof sketch of the theorem.",
                      "We derived the mean and variance of each distribution.",
                      "In summary, the lemma gives the most powerful test."):
            self.assertTrue(is_self_description(quote), quote)
        for quote in ("A boxplot displays the median, the quartiles and the whiskers of a sample.",
                      "We derive the variance by differentiating the moment generating function twice.",
                      "By Theorem 2, the sequence converges to the same limit.",
                      "This report provides an overview. A boxplot displays the median and the quartiles."):
            self.assertFalse(is_self_description(quote), quote)

    def test_passes_resting_on_summary_front_matter_or_self_description_become_fails(self) -> None:
        summary = next(s for s in self.ITEM.required_sections if s.section_id == "summary")
        others = [s for s in self.ITEM.required_sections if s.section_id != "summary"]
        front = "Front matter sentence that tells the reader what lies ahead in plain words."
        selfdesc = "This report provides a careful analysis of the whole topic for its readers."
        summary_body = "Body of the summary section with plain words that recap the results."
        parts = [f"\\section{{{others[0].title}}}\n{selfdesc}\nPlain body text of the first section with several words.\n"]
        parts += [f"\\section{{{s.title}}}\nPlain text of a middle section number {n} with words.\n" for n, s in enumerate(others[1:])]
        parts += [f"\\section{{{summary.title}}}\n{summary_body}\n", f"\\section{{Closing}}\n{MARKER}\n"]
        tex = "\\documentclass{article}\n\\begin{document}\n" + front + "\n" + "\n".join(parts) + "\\end{document}\n"
        quotes = [MARKER, summary_body, selfdesc, front, "", MARKER, MARKER]

        def scripted(user: str) -> List[dict]:
            self.assertIn("is NOT evidence", user)
            items = [{"id": f"D{k}", "verdict": "pass" if q else "fail", "evidence": q, "reason": "r"}
                     for k, q in enumerate(quotes, start=1)]
            return [{"items": items}] * 3

        judge = ScriptedJudge(scripted)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "main.tex").write_text(tex)
            result = evaluate_document_alignment(Path(tmp), self.ITEM, judge)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(result.judge.prompt_version, "doc_v3")
        got = {j.target_id: j for j in result.judgments}
        self.assertEqual(list(got), [d.target_id for d in doc_checklist_v3(self.ITEM)])
        verdicts = [j.verdict for j in got.values()]
        self.assertEqual(verdicts, [SemanticVerdict.PASS, SemanticVerdict.FAIL, SemanticVerdict.FAIL, SemanticVerdict.FAIL,
                                    SemanticVerdict.FAIL, SemanticVerdict.PASS, SemanticVerdict.PASS])
        reasons = [j.reason for j in got.values()][1:4]
        for reason, why in zip(reasons, ("summary", "self-description", "front matter")):
            self.assertTrue(reason.startswith(f"[content-only rule: {why}]"), reason)
        self.assertAlmostEqual(result.doc_alignment, 3 / 7)
        self.assertIsNone(result.sec_point)
