"""I1 round 2: the LLM controller policy (src/core/controller_mode.py).

Design: docs/av_stage4_i1_controller_design.md §9. The LLM picks one of the
rule policy's candidate actions (A1 is always the rule's own choice); what a
check covers and how a repair is made stay the shared path's. These tests
pin that: picking A1 every time reproduces the rule episode; a different
pick is carried out as listed; FINISH is not offered while a check is
pending, and finishing with a repair left is reported; a bad answer falls back to the rule's choice
and is counted; one candidate means no LLM call; every call is charged on
the episode's ledger and the run's usage sink.
"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Callable, List

from scripts.llm_client import LLMClient
from test.test_controller_mode import _check_calls, _mirror
from test.test_math_mvp_scenarios import _SUM_TEXT, _Harness, _block, _claim_reply, _response, _sum_claim
from src.core.controller_mode import ControllerModeRunner, LLM_CONTROLLER_SYSTEM_PROMPT


class _Chooser:
    """Scripted controller model: ``pick(user_prompt) -> raw answer``."""

    def __init__(self, pick: Callable[[str], str]) -> None:
        self._pick = pick
        self.prompts: List[str] = []
        self.system_prompts: List[str] = []

    def generate(self, system_prompt, user_prompt, usage_sink=None, **kwargs):
        self.system_prompts.append(system_prompt)
        self.prompts.append(user_prompt)
        if usage_sink is not None:
            usage_sink.append({"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})
        return self._pick(user_prompt)

    @staticmethod
    def extract_json_block(text: str) -> str:
        return LLMClient.extract_json_block(text)


def _choose(choice: str) -> Callable[[str], str]:
    return lambda prompt: json.dumps({"choice": choice, "reason": "scripted"})


def _choose_kind(kind: str) -> Callable[[str], str]:
    """The first listed action of ``kind`` (e.g. "FINISH")."""

    def pick(prompt: str) -> str:
        match = re.search(rf"^(A\d+)\. (?:{kind})\b", prompt, re.M)
        assert match, prompt
        return json.dumps({"choice": match.group(1), "reason": f"take {kind}"})

    return pick


def _wrong_sum(tmp: str, *replies: str) -> _Harness:
    h = _Harness(tmp, [_response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(36)])), *replies], {"sec": ["b1"]})
    _mirror(h, "sec")
    h.runtime._usage_sink = []
    return h


def _llm_runner(h: _Harness, chooser: _Chooser, **kwargs) -> ControllerModeRunner:
    return ControllerModeRunner(h.runtime, policy="llm", generator=chooser, model_name="ctl-model", **kwargs)


class SameChoicesAsRuleTest(unittest.TestCase):
    def test_always_a1_reproduces_the_rule_episode(self) -> None:
        outcomes = {}
        for policy in ("rule", "llm"):
            with tempfile.TemporaryDirectory() as tmp:
                h = _wrong_sum(tmp, _claim_reply(_sum_claim(35)))
                chooser = _Chooser(_choose("A1"))
                runner = (_llm_runner(h, chooser) if policy == "llm" else ControllerModeRunner(h.runtime))
                report = runner.run_episode("after drafting")
                summary = h.runtime.summary()
                outcomes[policy] = (
                    report.history, report.finish_reason,
                    (summary.claims_pass, summary.claims_fail, summary.repairs_succeeded, summary.checks_executed),
                )
                if policy == "llm":
                    # CHECK alone (FINISH is not offered while a check is pending) -> no call;
                    # repair vs finish -> one call; FINISH alone -> no call
                    self.assertEqual(len(chooser.prompts), 1)
                    self.assertEqual(report.llm_decision_counts, {"llm": 1, "single_candidate": 2})
                    self.assertTrue(all(d.same_as_rule for d in report.llm_decisions))
                    self.assertEqual(report.policy, "llm")
        self.assertEqual(outcomes["rule"], outcomes["llm"])


class OtherChoiceTest(unittest.TestCase):
    def test_finish_is_not_offered_while_a_check_is_pending(self) -> None:
        """Design §11: stopping with a check pending only leaves it unrun."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(36)]),
                           _block("b2", _SUM_TEXT, math_claims=[_sum_claim(35)]))],
                {"sec": ["b1", "b2"]},
            )
            _mirror(h, "sec")
            h.runtime._usage_sink = []
            chooser = _Chooser(_choose_kind("FINISH|CHECK"))
            report = _llm_runner(h, chooser).run_episode("after drafting")
            for prompt in chooser.prompts:
                if re.search(r"^A\d+\. CHECK", prompt, re.M):
                    self.assertNotRegex(prompt, re.compile(r"^A\d+\. FINISH", re.M))
            # every registered check ran before the episode could end
            self.assertEqual((report.registered_checks, report.checks_with_live_verdict), (2, 2))
            self.assertEqual(report.llm_decision_counts.get("fallback"), None)
            self.assertEqual(report.history[-1], "finish:stopped_with_pending_actions")  # a repair was left

    def test_finishing_with_a_repair_left_is_carried_out_and_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _wrong_sum(tmp)
            report = _llm_runner(h, _Chooser(_choose_kind("FINISH"))).run_episode("after drafting")
            self.assertEqual(report.history, ["check:b1@1", "finish:stopped_with_pending_actions"])
            self.assertEqual(report.unresolved_artifact_ids, ["b1"])
            self.assertEqual((report.registered_checks, report.checks_with_live_verdict), (1, 1))
            self.assertEqual(report.llm_decision_counts, {"single_candidate": 1, "llm": 1, "llm_differs_from_rule": 1})
            summary = h.runtime.summary()
            self.assertEqual((summary.claims_fail, summary.repairs_attempted), (1, 0))
            self.assertFalse(summary.verified)

    def test_a_non_first_pick_is_the_action_carried_out(self) -> None:
        """Two blocks with a pending check each: picking A2 checks the second first."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(35)]),
                           _block("b2", _SUM_TEXT, math_claims=[_sum_claim(35)]))],
                {"sec": ["b1", "b2"]},
            )
            _mirror(h, "sec")
            picks = iter(["A2", "A1"])
            chooser = _Chooser(lambda prompt: json.dumps({"choice": next(picks), "reason": "scripted"}))
            report = _llm_runner(h, chooser).run_episode("after drafting")
            self.assertEqual(report.history, ["check:b2@1", "check:b1@1", "finish:resolved"])
            self.assertFalse(report.llm_decisions[0].same_as_rule)
            self.assertEqual(report.llm_decisions[0].chosen_kind, "check")
            self.assertTrue(h.runtime.summary().verified)


class FallbackTest(unittest.TestCase):
    def test_an_unusable_answer_takes_the_rule_choice_and_is_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _wrong_sum(tmp, _claim_reply(_sum_claim(35)))
            answers = iter(["not json", json.dumps({"choice": "A9"})])
            chooser = _Chooser(lambda prompt: next(answers))
            report = _llm_runner(h, chooser, llm_max_attempts=2).run_episode("after drafting")
            # CHECK alone; repair vs finish: two bad answers -> fallback (the rule's REPAIR); FINISH alone
            self.assertEqual(report.history, ["check:b1@1", "patch:b1@1", "finish:resolved"])
            self.assertEqual(report.llm_decision_counts, {"fallback": 1, "single_candidate": 2})
            self.assertIn("A9", report.llm_decisions[1].error)
            self.assertEqual(report.llm_decisions[1].chosen_kind, "repair")
            self.assertEqual(len(chooser.prompts), 2)


class CostAndPromptTest(unittest.TestCase):
    def test_each_call_is_charged_and_its_tokens_reach_the_usage_sink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _wrong_sum(tmp, _claim_reply(_sum_claim(35)))
            chooser = _Chooser(_choose("A1"))
            _llm_runner(h, chooser).run_episode("after drafting")
            costs = [c for c in h.runtime.store.log.costs if c.stage == "llm_controller_decision"]
            self.assertEqual(len(costs), 1)
            self.assertEqual(sum(c.total_tokens for c in costs), 110)
            self.assertEqual(len(h.runtime._usage_sink), 1)
            # the text agent's own calls were not routed through the controller model
            self.assertEqual(h.llm.calls, 2)

    def test_the_prompt_lists_the_candidates_and_the_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _wrong_sum(tmp, _claim_reply(_sum_claim(35)))
            chooser = _Chooser(_choose("A1"))
            _llm_runner(h, chooser).run_episode("after drafting")
            [second] = chooser.prompts  # the CHECK step had one candidate, no call
            self.assertRegex(second, r"A2\. FINISH: stop now")
            self.assertIn("FAIL 1", second)
            # after the FAIL: the failure, its repair budget, and the routed repair
            self.assertIn("FAIL", second)
            self.assertIn("repairs spent on b1: 0 of 2", second)
            self.assertRegex(second, r"A1\. REPAIR block b1 \(v1\) .*claim-level repair .*repair 1 of 2")
            self.assertIn("step 0: check:b1@1", second)
            self.assertEqual(set(chooser.system_prompts), {LLM_CONTROLLER_SYSTEM_PROMPT})

    def test_the_llm_policy_needs_a_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _wrong_sum(tmp)
            with self.assertRaises(ValueError):
                ControllerModeRunner(h.runtime, policy="llm")
            with self.assertRaises(ValueError):
                ControllerModeRunner(h.runtime, policy="random")


class PipelineTest(unittest.TestCase):
    def test_the_pipeline_records_the_policy_and_the_llm_decisions(self) -> None:
        """Through DocGenPipeline.run: the controller model is the text model's client."""
        from test.test_math_pilot import _pipeline

        with tempfile.TemporaryDirectory() as tmp:
            a1 = json.dumps({"choice": "A1", "reason": "follow the list"})
            pipeline = _pipeline(
                tmp,
                [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(36)])), a1, _claim_reply(_sum_claim(35))],
                {"src": ["s1"]},
            )
            pipeline.dependency_verification_enabled = False
            pipeline.execution_mode = "controller"
            pipeline.controller_policy = "llm"
            pipeline.assembler.assemble = lambda *a, **k: None
            pipeline.run("write it", "run1", iterations=1)
            metadata = json.loads((Path(tmp) / "run1" / "run_result.json").read_text())["additional_verifier_metadata"]
            self.assertEqual((metadata["execution_mode"], metadata["controller_policy"]), ("controller", "llm"))
            [episode] = metadata["controller_episodes"]
            self.assertEqual(episode["policy"], "llm")
            self.assertEqual(episode["llm_decision_counts"], {"llm": 1, "single_candidate": 2})
            self.assertEqual(episode["finish_reason"], "resolved")
            self.assertTrue(metadata["math_verification_summary"]["verified"])

    def test_legacy_runs_record_no_policy(self) -> None:
        from test.test_math_pilot import _pipeline

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)]))], {"src": ["s1"]})
            pipeline.dependency_verification_enabled = False
            pipeline.execution_mode = "legacy"
            pipeline.assembler.assemble = lambda *a, **k: None
            pipeline.run("write it", "run1", iterations=1)
            metadata = json.loads((Path(tmp) / "run1" / "run_result.json").read_text())["additional_verifier_metadata"]
            self.assertIsNone(metadata["controller_policy"])


if __name__ == "__main__":
    unittest.main()
