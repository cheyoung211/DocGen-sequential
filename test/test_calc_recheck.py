"""Expression claims, the independent recheck's building blocks, and the
out-of-scope split of the math summary (user decisions 2026-12-02).

- Real calculation errors must be fixed. On the G4 dev items every "the
  text's arithmetic is wrong" confirmation was a misreading of a calculation
  the named operations cannot state ((1 + 2) / 2 as sum, 2^3 - 2 - 2, a
  square root). An ``expr:`` claim states it; the text is rewritten only
  when two independent readings agree (``TextAgent._recheck_claim``, tested
  end to end in ``test_calc_extraction.ExtractModeRuntimeTest``).
- Out of scope is separated from unresolved.
"""

from __future__ import annotations

import tempfile
import unittest

from test.test_math_mvp_scenarios import _DEFINE_N, _Harness, _block, _consistency_report, _response
from src.common.schemas import DeclaredCalculation, MathAnchor
from src.core.math_declarations import (
    expression_claim_from_refs,
    number_candidates,
    numeric_context_problem,
    rewrite_claim_result,
    shows_value,
    verify_declared_anchors,
)
from src.core.recompute_ops import (
    compute_operation,
    evaluate_expression,
    is_supported_operation,
    operation_arity,
)


def _ref(text: str, literal: str, occurrence: int = 0) -> str:
    return [c.ref for c in number_candidates(text) if c.text == literal][occurrence]


class ExpressionEvaluatorTest(unittest.TestCase):
    def test_the_dev_item_calculations(self) -> None:
        self.assertEqual(compute_operation("expr:(x0 + x1) / x2", [1, 2, 2]), 1.5)
        self.assertEqual(compute_operation("expr:x0 ** x1 - x2 - x3", [2, 3, 2, 2]), 4.0)
        self.assertAlmostEqual(compute_operation("expr:sqrt(x0 / x1) * x2", [1, 12, 0.05]), 0.0144337567, places=9)
        self.assertEqual(compute_operation("expr:100 - x0", [99]), 1.0)
        self.assertEqual(compute_operation("expr:-x0 + +x1", [2, 5]), 3.0)

    def test_anything_but_arithmetic_is_refused_and_nothing_is_executed(self) -> None:
        for bad in [
            '__import__("os").system("true")', "x0.real", "[x0][0]", "x0 if x0 else x1", "lambda: x0",
            "abs(x0)", "sqrt(x0, x1)", "sqrt", "x0 // x1", "x0 % x1", "x0 @ x1", "'1' + x0", "True + x0",
            "y + x0", "x0 < x1", "(x0 := 1)", "{x0}", "x0; x1", "",
        ]:
            with self.subTest(expression=bad):
                self.assertFalse(is_supported_operation("expr:" + bad))
                with self.assertRaises(ValueError):
                    evaluate_expression(bad, [1.0, 2.0])

    def test_non_finite_results_are_errors(self) -> None:
        for bad, operands in [("x0 / (x1 - x1)", [1, 2]), ("10 ** 10 ** 10 + x0", [1]),
                              ("(-x0) ** 0.5", [8]), ("sqrt(-x0)", [4]), ("sqrt((-x0) ** 0.5)", [8])]:
            with self.subTest(expression=bad), self.assertRaises(ValueError):
                compute_operation("expr:" + bad, operands)

    def test_an_expression_takes_exactly_its_variables(self) -> None:
        self.assertEqual(operation_arity("expr:(x0 + x1) / 2"), 2)
        self.assertEqual(operation_arity("ratio"), 2)
        with self.assertRaises(ValueError):
            compute_operation("expr:x0 + x2", [1, 2, 3])  # x1 unused
        with self.assertRaises(ValueError):
            compute_operation("expr:x0 + x1", [1])
        self.assertEqual(len("expr:" + "x0+" * 200), 605)
        self.assertFalse(is_supported_operation("expr:" + "x0+" * 200 + "x0"))  # length bound


class ExpressionClaimTest(unittest.TestCase):
    _TEXT = "The midpoint is $c_1 = (1 + 2) / 2 = 1.5$, and the bound is $2^3 - 2 - 2 = 4$."

    def _claim(self, expression_refs: str, result: str, occurrence: int = 0):
        candidates = number_candidates(self._TEXT)
        return expression_claim_from_refs(self._TEXT, candidates, expression_refs, _ref(self._TEXT, result, occurrence), "c1")

    def test_operands_are_the_literals_in_text_order_and_anchored(self) -> None:
        t = self._TEXT
        n = lambda lit, occ=0: _ref(t, lit, occ)  # noqa: E731
        claim = self._claim(f"({n('2')} + {n('1')}) / {n('2', 1)}", "1.5")
        self.assertEqual(claim.operation, "expr:(x1 + x0) / x2")
        self.assertEqual(claim.operands, [1.0, 2.0, 2.0])
        self.assertEqual((claim.result, claim.decimals), (1.5, 1))
        self.assertEqual(verify_declared_anchors(t, [claim]), [])
        self.assertTrue(shows_value(claim, compute_operation(claim.operation, claim.operands)))

    def test_a_power_written_with_a_caret(self) -> None:
        t = self._TEXT
        n = lambda lit, occ=0: _ref(t, lit, occ)  # noqa: E731
        claim = self._claim(f"{n('2', 2)}^{n('3')} - {n('2', 3)} - {n('2', 4)}", "4")
        self.assertEqual(compute_operation(claim.operation, claim.operands), 4.0)

    def test_a_power_of_one_still_depends_on_its_exponent(self) -> None:
        # dev pilot 2026-12-02: "$f(1) = 1^3 - 1 - 2 = -2$" was refused because
        # changing the 3 does not change 1^3 at the text's own numbers
        text = r"We get $f(1) = 1^3 - 1 - 2 = -2$ at the lower end."
        c = number_candidates(text)
        ref = lambda lit, occ=0: [x.ref for x in c if x.text == lit][occ]  # noqa: E731
        claim = expression_claim_from_refs(
            text, c, f"{ref('1', 1)}^{ref('3')} - {ref('1', 2)} - {ref('2')}", ref("-2"), "c1")
        self.assertEqual(compute_operation(claim.operation, claim.operands), -2.0)

    def test_refusals(self) -> None:
        t = self._TEXT
        n = lambda lit, occ=0: _ref(t, lit, occ)  # noqa: E731
        cases = {
            "n99 + n1": "unknown number ref(s) ['n99']",
            f"{n('1.5')} * 2": "cannot also be one of its operands",
            "3 / 2": "uses no number of the block",
            f"{n('1')} * 0 + 1.5": "does not change the value",
            f"{n('1')} - {n('1')} + 1.5": "does not change the value",
            f"abs({n('1')})": "the only function is sqrt",
        }
        for expression, reason in cases.items():
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError) as ctx:
                    self._claim(expression, "1.5")
                self.assertIn(reason, str(ctx.exception))

    def test_an_operand_the_checker_cannot_anchor_is_refused(self) -> None:
        text = "The margin is 0.40 of 1000, which is 400."
        with self.assertRaises(ValueError) as ctx:
            expression_claim_from_refs(text, number_candidates(text), f"{_ref(text, '0.40')} * {_ref(text, '1000')}",
                                       _ref(text, "400"), "c1")
        self.assertIn("written '0.40'", str(ctx.exception))


class NumericContextTest(unittest.TestCase):
    """Contexts from the first real recheck pilot (2026-12-02, dev items):
    two agreeing readings rewrote the first and the last text; the others are
    real numeric calculations and must stay checkable."""

    CASES = [
        # (text, expression with {a}.. for literals, operand literals (literal, occurrence), result, symbolic?)
        (r"examine $|x_n - y_n| = \left| \frac{1}{n} - \frac{1}{n+1} \right| = \frac{1}{n(n+1)}$. As",
         "{a} - {b}", [("1", 0), ("1", 1)], ("1", 3), True),
        (r"converging to $x=0$, which is not a root ($f(0) = -4$). This", "{a} - 4", [("0", 0)], ("-4", 0), True),
        (r"$\frac{1}{R_p} = \frac{1}{20} + \frac{1}{30} = \frac{5}{60}$  Thus, $R_p = 12$ ohms.",
         "1 / (1 / {a} + 1 / {b})", [("20", 0), ("30", 0)], ("12", 0), False),
        (r"The currents are $I_2 = \frac{V_p}{R_2} = \frac{54.55}{20} \approx 2.727$ amperes",
         "{a} / {b}", [("54.55", 0), ("20", 0)], ("2.727", 0), False),
        (r"We calculate the midpoint $c_1 = \frac{1 + 2}{2} = 1.5$. Evaluating",
         "({a} + {b}) / {c}", [("1", 0), ("2", 0), ("2", 1)], ("1.5", 0), False),
        (r"we calculate $f(2) = 2^3 - 2 - 2 = 8 - 4 = 4$. Since",
         "{a}^{b} - {c} - {d}", [("2", 1), ("3", 0), ("2", 2), ("2", 3)], ("4", 1), False),
        (r"A voltage of $54.55\,\text{V}$ over $20\,\mathrm{ohm}$ gives $2.7275$ amperes",
         "{a} / {b}", [("54.55", 0), ("20", 0)], ("2.7275", 0), False),
        ("Revenue of 500 minus costs of 300 leaves a profit of 200.", "{a} - {b}", [("500", 0), ("300", 0)], ("200", 0), False),
    ]

    def test_symbolic_text_is_flagged_and_numeric_text_is_not(self) -> None:
        for text, expression, operands, result, symbolic in self.CASES:
            with self.subTest(text=text[:50]):
                refs = {k: _ref(text, *o) for k, o in zip("abcd", operands)}
                claim = expression_claim_from_refs(
                    text, number_candidates(text), expression.format(**refs), _ref(text, *result), "c1")
                problem = numeric_context_problem(text, claim)
                self.assertEqual(problem is not None, symbolic, problem)

    def test_numbers_far_apart_or_across_paragraphs_are_flagged(self) -> None:
        text = "We start from 12 and 15.\n\nMuch later the total is 27."
        claim = expression_claim_from_refs(text, number_candidates(text), "n1 + n2", "n3", "c1")
        self.assertIn("different paragraphs", numeric_context_problem(text, claim))
        text = "We start from 12 and 15. " + "Filler words go here. " * 20 + "The total is 27."
        claim = expression_claim_from_refs(text, number_candidates(text), "n1 + n2", "n3", "c1")
        self.assertIn("characters apart", numeric_context_problem(text, claim))

    def test_a_single_number_is_not_a_calculation(self) -> None:
        text = "The value $x = 2$ is used again: 2."
        for expression in ("n1", "-n1", "(n1)", "+ n1"):
            with self.subTest(expression=expression), self.assertRaises(ValueError) as ctx:
                expression_claim_from_refs(text, number_candidates(text), expression, "n2", "c1")
            self.assertIn("a single number is not a calculation", str(ctx.exception))


def _claim(claim_id, operation, operands, result, decimals, result_offset, operand_offsets):
    return DeclaredCalculation(
        claim_id=claim_id, operation=operation, operands=operands, result=result, decimals=decimals,
        result_anchors=[MathAnchor(line=1, offset=result_offset)],
        operand_anchors=[[MathAnchor(line=1, offset=o)] for o in operand_offsets],
    )


class RewriteResultTest(unittest.TestCase):
    _CHAIN = "Revenue of 500 minus costs of 300 leaves a profit of 250, a margin of 50 percent."

    def _claims(self):
        t = self._CHAIN
        c1 = _claim("c1", "difference", [500.0, 300.0], 250.0, 0, t.index("250"), [t.index("500"), t.index("300")])
        c2 = _claim("c2", "percentage", [250.0, 500.0], 50.0, 0, t.index("50 percent"), [t.index("250"), t.index("500")])
        return c1, c2

    def test_only_the_result_changes_and_a_claim_reading_it_follows(self) -> None:
        c1, c2 = self._claims()
        fixed = c1.model_copy(update={"result": 200.0})
        patched = rewrite_claim_result(self._CHAIN, [c1, c2], "c1", fixed)
        self.assertEqual(patched.errors, [])
        self.assertEqual(patched.content, self._CHAIN.replace("250", "200"))
        new_c2 = patched.claims[1]
        self.assertEqual(new_c2.operands, [200.0, 500.0])  # the number it reads changed
        self.assertEqual(new_c2.result, 50.0)  # ... and its own result did not
        self.assertEqual(verify_declared_anchors(patched.content, patched.claims), [])

    def test_a_longer_number_shifts_the_anchors_after_it(self) -> None:
        c1, c2 = self._claims()
        patched = rewrite_claim_result(self._CHAIN, [c1, c2], "c1", c1.model_copy(update={"result": 2000.0}))
        self.assertEqual(patched.errors, [])
        self.assertIn("profit of 2000, a margin of 50 percent", patched.content)
        self.assertEqual(patched.claims[1].result_anchors[0].offset, self._CHAIN.index("50 percent") + 1)

    def test_refused_when_the_position_is_another_claims_result(self) -> None:
        c1, _ = self._claims()
        twin = c1.model_copy(update={"claim_id": "c3"})
        patched = rewrite_claim_result(self._CHAIN, [c1, twin], "c1", c1.model_copy(update={"result": 200.0}))
        self.assertIn("also claim 'c3''s result", "; ".join(patched.errors))
        self.assertEqual(patched.content, self._CHAIN)

    def test_refused_when_the_block_does_not_match_its_declarations(self) -> None:
        c1, c2 = self._claims()
        stale = self._CHAIN.replace("300", "301")
        patched = rewrite_claim_result(stale, [c1, c2], "c1", c1.model_copy(update={"result": 200.0}))
        self.assertTrue(patched.errors)
        self.assertEqual(patched.content, stale)


class SharedValueConflictStaysUnresolvedTest(unittest.TestCase):
    """Out of scope = no comparable numeric declaration. Declarations that
    exist but disagree with each other are an open problem in scope."""

    def test_conflicting_declarations_are_unresolved_not_out_of_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples, $n = 10$ again.", shared_values=[
                        dict(_DEFINE_N, unit="samples"), dict(_DEFINE_N, unit="trials")])),
                    _response(_block("t1", "With $n = 10$ we go on.", shared_values=[{"symbol": "n", "role": "use"}])),
                ],
                {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            summary = h.runtime.finalize()
            self.assertIn("shared_value_declaration_conflict", {u.kind for u in summary.unresolved})
            self.assertNotIn("shared_value_not_checked", {u.kind for u in summary.out_of_scope})
            self.assertEqual(summary.status, "unresolved")


class ValuelessSourceDeclarationTest(unittest.TestCase):
    """Pilot 3 (2026-12-02): the source declared ``define n`` for "the sample
    size n" but its text states no value; the check came back UNKNOWN and
    kept the document unresolved. Nothing numeric to compare -> out of scope,
    and no constraint is registered (the controller would read an UNKNOWN as
    open)."""

    def test_a_source_that_states_no_value_is_not_compared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n$ denote the sample size.", shared_values=[_DEFINE_N])),
                    _response(_block("t1", "With $n = 10$ we go on.", shared_values=[{"symbol": "n", "role": "use"}])),
                ],
                {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            summary = h.runtime.finalize()
            self.assertEqual(summary.unresolved, [])
            self.assertEqual(summary.shared_value_unknown, 0)
            [item] = [u for u in summary.out_of_scope if u.kind == "shared_value_not_checked"]
            self.assertIn("states no value", item.detail)

    def test_a_source_that_states_a_value_is_still_compared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),
                    _response(_block("t1", "With $n = 12$ we go on.", shared_values=[{"symbol": "n", "role": "use"}])),
                ],
                {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            self.assertEqual(h.runtime.finalize().shared_value_fail, 1)


if __name__ == "__main__":
    unittest.main()
