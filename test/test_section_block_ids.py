"""Section and block ids are told apart (user decision 2026-11-27).

Pilot ``math_pilot_f_r3`` (no_trigger, finance): the planner named a block of
section ``gross_margin_analysis`` ``gross_margin_analysis`` too. Sections and
blocks share the artifact store's id space, so that section's verification
could not run ("previously stored as kind block; got section"). Now the
planner deterministically prefixes every section/subsection id with ``sec_``
and every block id with ``blo_``, rewriting every reference with the same map.
"""
from __future__ import annotations

import unittest

from src.agents.planner import PlannerAgent, _sanitize_plan_identifiers
from src.common.schemas import PlannerOutput
from src.common.state import DocumentBlueprint, DocumentKind, DocumentSpec, SectionLayout, LayoutBlock, LayoutBlockKind
from src.dataset.schemas import CrossSectionDependency, DependencyRelation, RequiredSection
from src.evaluation.metrics.contract_satisfaction import _match_required_section


def _raw_plan() -> dict:
    """A planner answer with the pilot's collision, a figure slot and an
    already-prefixed id."""
    return {
        "nodes_to_create": [
            {"id": "revenue_growth", "type": "SECTION", "title": "Revenue Growth"},
            {"id": "gross_margin_analysis", "type": "SECTION", "title": "Gross Margin Analysis"},
            {"id": "sec_summary", "type": "SECTION", "title": "Summary"},
            {"id": "margin_chart", "type": "FIGURE", "title": "Margin chart"},
        ],
        "hierarchy_edges": [["gross_margin_analysis", "margin_chart"]],
        "global_context": "Test.",
        "blueprint": {
            "document": {"kind": "article", "title": "Ids"},
            "document_class": "article",
            "sections": [
                {"section_id": "revenue_growth", "title": "Revenue Growth",
                 "blocks": [{"id": "rg_intro", "kind": "paragraph"}]},
                {"section_id": "gross_margin_analysis", "title": "Gross Margin Analysis",
                 "blocks": [{"id": "gross_margin_analysis", "kind": "paragraph"},
                            {"id": "gm_figure", "kind": "figure", "asset_id": "margin_chart"}]},
                {"section_id": "sec_summary", "title": "Summary",
                 "blocks": [{"id": "blo_summary_text", "kind": "paragraph"}]},
            ],
            "figure_slots": {
                "margin_chart": {"figure_id": "margin_chart", "owner_section": "gross_margin_analysis",
                                 "anchor_after_block": "gross_margin_analysis"},
            },
        },
    }


class PrefixTest(unittest.TestCase):
    def test_the_pilot_collision_becomes_two_distinct_ids_and_every_reference_follows(self) -> None:
        plan = _sanitize_plan_identifiers(_raw_plan())
        nodes = [n["id"] for n in plan["nodes_to_create"]]
        self.assertEqual(nodes, ["sec_revenue_growth", "sec_gross_margin_analysis", "sec_summary", "margin_chart"])
        sections = plan["blueprint"]["sections"]
        self.assertEqual([s["section_id"] for s in sections], nodes[:3])
        self.assertEqual(
            [b["id"] for s in sections for b in s["blocks"]],
            ["blo_rg_intro", "blo_gross_margin_analysis", "blo_gm_figure", "blo_summary_text"],
        )
        self.assertEqual(sections[1]["blocks"][1]["asset_id"], "margin_chart")  # a figure id, not a block
        self.assertEqual(plan["hierarchy_edges"], [["sec_gross_margin_analysis", "margin_chart"]])
        slot = plan["blueprint"]["figure_slots"]["margin_chart"]
        self.assertEqual((slot["owner_section"], slot["anchor_after_block"]),
                         ("sec_gross_margin_analysis", "blo_gross_margin_analysis"))

    def test_the_prefixed_plan_is_valid(self) -> None:
        plan = PlannerOutput.model_validate(_sanitize_plan_identifiers(_raw_plan()))
        PlannerAgent(llm_client=object())._validate_blueprint(plan)
        section_ids = {s.section_id for s in plan.blueprint.sections}
        block_ids = {b.id for s in plan.blueprint.sections for b in s.blocks}
        self.assertEqual(section_ids & block_ids, set())

    def test_a_second_pass_changes_nothing(self) -> None:
        once = _sanitize_plan_identifiers(_raw_plan())
        self.assertEqual(_sanitize_plan_identifiers(once), _sanitize_plan_identifiers(_raw_plan()))


class RequiredSectionMatchingTest(unittest.TestCase):
    def _blueprint(self, *section_ids: str) -> DocumentBlueprint:
        return DocumentBlueprint(
            document=DocumentSpec(kind=DocumentKind.ARTICLE, title="t"), document_class="article",
            sections=[SectionLayout(section_id=s, title=f"Unrelated title {i}",
                                    blocks=[LayoutBlock(id=f"blo_{s}", kind=LayoutBlockKind.PARAGRAPH)])
                      for i, s in enumerate(section_ids)],
        )

    def test_a_benchmark_section_id_matches_its_prefixed_section_exactly(self) -> None:
        req = RequiredSection(section_id="formal_setup", title="Formal Setup", purpose="Define it.", target_words=100)
        matched, via = _match_required_section(req, self._blueprint("sec_intro", "sec_formal_setup"), set(), set())
        self.assertEqual((matched.section_id, via), ("sec_formal_setup", "section_id"))

    def test_cross_section_dependencies_are_wired_onto_the_prefixed_nodes(self) -> None:
        raw = _raw_plan()
        plan = PlannerOutput.model_validate(_sanitize_plan_identifiers(raw))
        required = [
            RequiredSection(section_id="revenue_growth", title="Revenue Growth", purpose="Growth.", target_words=100),
            RequiredSection(section_id="gross_margin_analysis", title="Gross Margin Analysis", purpose="Margin.",
                            target_words=100),
        ]
        dependency = CrossSectionDependency(
            dependency_id="reuse_growth", source_section="revenue_growth", target_sections=["gross_margin_analysis"],
            relation=DependencyRelation.MUST_REUSE, description="Reuse the growth figures.",
        )
        PlannerAgent(llm_client=object())._validate_blueprint(
            plan, required_sections=required, cross_section_dependencies=[dependency]
        )
        target = next(n for n in plan.nodes_to_create if n["id"] == "sec_gross_margin_analysis")
        self.assertEqual(target["dependencies"], ["sec_revenue_growth"])


if __name__ == "__main__":
    unittest.main()
