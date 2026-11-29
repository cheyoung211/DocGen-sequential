"""Section word budgets (2026-11-29): the Planner splits the requested length
across sections by importance, and TextAgent is told its section's share.

Covers:
- the shared measure (``count_prose_words``) and the normalization rule;
- the Planner, through the real ``generate_plan`` on the legacy (no structured
  output) path that the local Qwen model uses;
- the structured-output wire shape;
- TextAgent's budget line, for a full draft and for a partial regeneration;
- the pipeline end to end: ``target_length`` reaches the Planner, the budget
  reaches TextAgent's prompt, and ``word_budget_report`` lands in run_result.json.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_full_pipeline as rfp  # noqa: E402
from src.agents.planner import PlannerAgent, _wire_output_to_plan_data  # noqa: E402
from src.agents.text_agent import TextAgent  # noqa: E402
from src.common.schemas import ContentBlock, PlannerInput, PlannerOutput, TemplateSpec  # noqa: E402
from src.common.word_budget import (  # noqa: E402
    MIN_SECTION_WORDS,
    budget_target_total,
    count_prose_words,
    normalize_section_budgets,
)
from src.dataset.schemas import BenchmarkItem, TargetLength  # noqa: E402
from test.test_math_mvp_scenarios import RecordingLLM, _block, _graph, _response  # noqa: E402
from test.test_math_pilot import _pipeline  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _words(n: int, word: str = "word") -> str:
    return " ".join([word] * n)


class CountProseWordsTest(unittest.TestCase):
    def test_counts_prose_and_drops_math_refs_and_environment_names(self) -> None:
        text = (
            r"The limit $\lim_{n \to \infty} a_n = L$ exists, as \Cref{sec:sec_formal_definition} shows."
            "\n\\begin{equation}\n x^2 + y^2 = z^2 \\label{eq:blo_pyth}\n\\end{equation}\n"
            r"We call this \textbf{convergence} \[ \sum_i x_i \]."
        )
        # The, limit, exists, as, shows, We, call, this, convergence
        self.assertEqual(count_prose_words(text), 9)

    def test_empty(self) -> None:
        self.assertEqual(count_prose_words(""), 0)


class NormalizeSectionBudgetsTest(unittest.TestCase):
    def test_total_inside_the_range_is_kept_exactly(self) -> None:
        budgets, record = normalize_section_budgets({"a": 200, "b": 900, "c": 300}, 1000, 2000)
        self.assertEqual(budgets, {"a": 200, "b": 900, "c": 300})
        self.assertEqual(record["adjustments"], [])
        self.assertEqual((record["planned_total"], record["final_total"]), (1400, 1400))

    def test_out_of_range_total_is_rescaled_to_the_midpoint_keeping_the_planners_ratios(self) -> None:
        budgets, record = normalize_section_budgets({"a": 100, "b": 400, "c": 100}, 1000, 2000)
        self.assertEqual(record["adjustments"], ["rescaled_to_target_total"])
        self.assertEqual(budgets, {"a": 250, "b": 1000, "c": 250})
        self.assertEqual(record["final_total"], budget_target_total(1000, 2000))
        self.assertEqual(record["planned"], {"a": 100, "b": 400, "c": 100})

    def test_too_long_plan_is_scaled_down_too(self) -> None:
        budgets, _ = normalize_section_budgets({"a": 3000, "b": 3000}, 1000, 2000)
        self.assertEqual(budgets, {"a": 750, "b": 750})

    def test_missing_values_are_filled_with_the_mean_of_the_given_ones(self) -> None:
        budgets, record = normalize_section_budgets({"a": 400, "b": None, "c": 800}, 1000, 2000)
        self.assertEqual(budgets, {"a": 400, "b": 600, "c": 800})
        self.assertEqual(record["adjustments"], ["filled_missing_with_mean"])

    def test_no_values_at_all_split_the_target_evenly(self) -> None:
        budgets, record = normalize_section_budgets({"a": None, "b": 0, "c": -5}, 1200, 1800)
        self.assertEqual(budgets, {"a": 500, "b": 500, "c": 500})
        self.assertEqual(record["adjustments"], ["all_missing_equal_split"])

    def test_rescaling_never_drops_a_section_below_the_floor(self) -> None:
        budgets, _ = normalize_section_budgets({"a": 1, "b": 5000}, 1000, 2000)
        self.assertEqual(budgets["a"], MIN_SECTION_WORDS)


# --------------------------------------------------------------------- Planner

def _plan_json(target_words: Dict[str, Optional[int]]) -> str:
    sections = []
    nodes = []
    for index, (section_id, words) in enumerate(target_words.items()):
        nodes.append({
            "id": section_id, "type": "SECTION", "title": f"Topic {index}",
            "spec": {"instruction": "write", "key_points": ["k"]},
            "contextual_role": "role", "required_tools": [],
        })
        layout = {
            "section_id": section_id, "title": f"Topic {index}", "level": "section",
            "blocks": [{"id": f"{section_id}_p1", "kind": "paragraph", "component": "plain",
                        "title": None, "instructions": "x", "asset_id": None}],
        }
        if words is not None:
            layout["target_words"] = words
        sections.append(layout)
    return json.dumps({
        "nodes_to_create": nodes,
        "hierarchy_edges": [],
        "global_context": "ctx",
        "blueprint": {
            "document": {"kind": "article", "title": "Budget test", "language": "en"},
            "document_class": "article",
            "packages": [],
            "sections": sections,
            "figure_slots": {},
            "layout_policy": {},
        },
    })


class _LegacyLLM:
    """No structured output, like the local Qwen/vLLM provider."""

    model_name = "fake-legacy"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.system_prompts: List[str] = []

    def supports_structured_output(self) -> bool:
        return False

    def generate(self, system_prompt, user_prompt, temperature=0.2, max_new_tokens=None, usage_sink=None):
        self.system_prompts.append(system_prompt)
        return self.reply

    @staticmethod
    def extract_json_block(text: str) -> str:
        return text


def _planner_input(target_length: Optional[TargetLength]) -> PlannerInput:
    return PlannerInput(
        request_id="r1", user_query="q", template=TemplateSpec(name="default", main_tex_template="main.tex"),
        allow_figures=False, target_length=target_length,
    )


class PlannerWordBudgetTest(unittest.TestCase):
    LENGTH = TargetLength(target_pages=4, min_words=1000, max_words=2000, min_sections=3, max_sections=5)

    def test_prompt_states_the_range_and_target_and_the_plans_split_is_kept_when_in_range(self) -> None:
        llm = _LegacyLLM(_plan_json({"sec_intro": 200, "sec_core": 900, "sec_sum": 300}))
        plan = PlannerAgent(llm_client=llm).generate_plan(_planner_input(self.LENGTH))

        prompt = llm.system_prompts[0]
        self.assertIn("### Length Budget", prompt)
        self.assertIn("1000-2000 words of prose; plan for about 1500 words", prompt)
        self.assertIn('"target_words": 400', prompt)  # the legacy output format shows the field
        self.assertEqual([s.target_words for s in plan.blueprint.sections], [200, 900, 300])
        self.assertEqual(plan.blueprint.word_budget["adjustments"], [])
        self.assertEqual(plan.blueprint.word_budget["final_total"], 1400)

    def test_a_short_plan_is_rescaled_without_costing_a_planner_attempt(self) -> None:
        llm = _LegacyLLM(_plan_json({"sec_intro": 100, "sec_core": 400, "sec_sum": 100}))
        plan = PlannerAgent(llm_client=llm).generate_plan(_planner_input(self.LENGTH))
        self.assertEqual(len(llm.system_prompts), 1)
        self.assertEqual([s.target_words for s in plan.blueprint.sections], [250, 1000, 250])
        self.assertEqual(plan.blueprint.word_budget["adjustments"], ["rescaled_to_target_total"])

    def test_a_plan_without_target_words_still_gets_budgets(self) -> None:
        llm = _LegacyLLM(_plan_json({"sec_intro": None, "sec_core": None}))
        plan = PlannerAgent(llm_client=llm).generate_plan(_planner_input(self.LENGTH))
        self.assertEqual([s.target_words for s in plan.blueprint.sections], [750, 750])

    def test_without_a_target_length_nothing_is_asked_or_changed(self) -> None:
        llm = _LegacyLLM(_plan_json({"sec_intro": 123, "sec_core": None}))
        plan = PlannerAgent(llm_client=llm).generate_plan(_planner_input(None))
        self.assertNotIn("### Length Budget", llm.system_prompts[0])
        self.assertEqual([s.target_words for s in plan.blueprint.sections], [123, None])
        self.assertIsNone(plan.blueprint.word_budget)

    def test_structured_output_wire_shape_carries_target_words_onto_the_layout(self) -> None:
        section = {
            "id": "sec_a", "type": "SECTION", "title": "A", "spec": {"instruction": "i", "key_points": []},
            "contextual_role": "r", "required_tools": [], "level": "section", "blocks": [], "target_words": 640,
        }
        wire = {
            "section_nodes": [section], "asset_nodes": [], "hierarchy_edges": [], "global_context": "c",
            "blueprint": {"document": {}, "document_class": "article", "packages": [], "figure_slots": [],
                          "layout_policy": {}},
        }
        data = _wire_output_to_plan_data(wire)
        self.assertEqual(data["blueprint"]["sections"][0]["target_words"], 640)


# ------------------------------------------------------------------- TextAgent

def _budget_graph(target_words: Optional[int]):
    graph = _graph({"sec": ["b1", "b2", "b3"]})
    graph.blueprint.sections[0].target_words = target_words
    return graph


class TextAgentBudgetNoticeTest(unittest.TestCase):
    def test_full_draft_gets_the_whole_budget_and_its_range(self) -> None:
        graph = _budget_graph(500)
        notice = TextAgent._word_budget_notice("sec", graph, graph.blueprint.sections[0].blocks, {})
        self.assertIn("about 500 words of prose in total", notice)
        self.assertIn("acceptable range 425-575", notice)

    def test_partial_regeneration_gets_what_is_left_after_the_approved_blocks(self) -> None:
        graph = _budget_graph(500)
        accepted = {
            "b1": ContentBlock(block_id="b1", type="paragraph", content=_words(200)),
            "b2": ContentBlock(block_id="b2", type="paragraph", content=_words(100) + " $x = 1$"),
        }
        pending = [graph.blueprint.sections[0].blocks[2]]
        notice = TextAgent._word_budget_notice("sec", graph, pending, accepted)
        self.assertIn("hold about 300", notice)
        self.assertIn("should add about 200 words", notice)

    def test_partial_regeneration_with_the_budget_already_used_does_not_ask_for_more(self) -> None:
        graph = _budget_graph(500)
        accepted = {"b1": ContentBlock(block_id="b1", type="paragraph", content=_words(490))}
        notice = TextAgent._word_budget_notice("sec", graph, graph.blueprint.sections[0].blocks[1:], accepted)
        self.assertIn("stay proportionate", notice)
        self.assertNotIn("should add about", notice)

    def test_no_budget_means_no_line(self) -> None:
        graph = _budget_graph(None)
        self.assertEqual(TextAgent._word_budget_notice("sec", graph, graph.blueprint.sections[0].blocks, {}), "")


# -------------------------------------------------------------------- pipeline

class _BudgetPlanner:
    """Stands in for PlannerAgent: records the PlannerInput and returns a plan
    whose budget was normalized the same way PlannerAgent does it."""

    def __init__(self) -> None:
        self.enabled_validators: Dict[str, bool] = {}
        self.planner_in: Optional[PlannerInput] = None

    def generate_plan(self, planner_in, event_logger=None, usage_sink=None):
        self.planner_in = planner_in
        graph = _graph({"sec_a": ["a1"], "sec_b": ["b1"]})
        plan = PlannerOutput(
            request_id=planner_in.request_id,
            nodes_to_create=[{"id": sid, "type": "SECTION", "title": sid} for sid in ("sec_a", "sec_b")],
            hierarchy_edges=[],
            global_context="ctx",
            blueprint=graph.blueprint,
        )
        # The real Planner is only asked for target_words when there is a
        # target_length (PLANNER_WORD_BUDGET_PROMPT); the legacy-path reply
        # then carries none.
        if planner_in.target_length is not None:
            plan.blueprint.sections[0].target_words = 300
            plan.blueprint.sections[1].target_words = 900
        PlannerAgent._apply_word_budget(plan, planner_in.target_length)
        return plan


def _benchmark_item() -> BenchmarkItem:
    with open(REPO / "data" / "benchmark" / "benchmark_v1.jsonl", encoding="utf-8") as handle:
        return BenchmarkItem.model_validate(json.loads(handle.readline()))  # basic: 1200-2200 words


class PipelineWordBudgetTest(unittest.TestCase):
    def test_target_length_reaches_the_planner_the_budget_reaches_the_prompt_and_the_report_is_written(self) -> None:
        item = _benchmark_item()
        replies = [
            _response(_block("a1", _words(250, "alpha"))),
            _response(_block("b1", _words(450, "beta"))),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, replies, {"sec_a": ["a1"], "sec_b": ["b1"]}, enabled=False)
            planner = _BudgetPlanner()
            pipeline.planner = planner
            pipeline.run("write it", "run1", iterations=1, benchmark_item=item)

            self.assertEqual(
                (planner.planner_in.target_length.min_words, planner.planner_in.target_length.max_words),
                (1200, 2200),
            )
            prompts = pipeline.llm.prompts
            self.assertIn("about 300 words of prose in total", prompts[0])
            self.assertIn("about 900 words of prose in total", prompts[1])

            run_result = json.loads((Path(tmp) / "run1" / "run_result.json").read_text())
            report = run_result["additional_verifier_metadata"]["word_budget_report"]
            self.assertEqual((report["min_words"], report["max_words"]), (1200, 2200))
            self.assertEqual(report["final_total"], 1200)
            self.assertEqual(
                [(s["section_id"], s["target_words"], s["actual_words"]) for s in report["sections"]],
                [("sec_a", 300, 250), ("sec_b", 900, 450)],
            )
            self.assertEqual(report["actual_total"], 700)
            self.assertAlmostEqual(report["actual_vs_target_of_drafted"], 0.583, places=3)

    def test_a_run_without_a_benchmark_item_has_no_budget_line_and_no_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(
                tmp, [_response(_block("a1", "short")), _response(_block("b1", "short"))],
                {"sec_a": ["a1"], "sec_b": ["b1"]}, enabled=False,
            )
            planner = _BudgetPlanner()
            pipeline.planner = planner
            pipeline.run("write it", "run1", iterations=1)
            self.assertIsNone(planner.planner_in.target_length)
            self.assertNotIn("Length budget", pipeline.llm.prompts[0])
            run_result = json.loads((Path(tmp) / "run1" / "run_result.json").read_text())
            self.assertIsNone(run_result["additional_verifier_metadata"]["word_budget_report"])


if __name__ == "__main__":
    unittest.main()
