"""Fix C / C4-C5 on the REAL execution path (the legacy CLI's
``MathVerificationRuntime``), organised by the plan's C5 list:

    필수 인용 누락, 잘못된 label, 허용된 section 참조, 인용만 있고 재사용은
    없는 경우, 여러 target 중 하나만 누락, source 내용과 다른 요약, 값 변경,
    forward reference ... 정상 block 보존과 최종 미해결 목록까지

plus C4's routing (missing citation -> the target; order -> no block patch),
version binding / invalidation, and the budget-cutoff case. Every test goes
through the real ``TextAgent`` (scripted LLM) -> ``MathVerificationRuntime``
-> ``ToolExecutor`` -> ``BasicConstraintChecker._check_dependency``.

Before this round only the controller-mode tests (``test/core/
test_dependency_controller_integration.py``, ``test_dependency_c5_end_to_end.
py``) called these checks; the CLI never did. Scripted LLMs are not a pilot
(I2): whether a real model writes the citation it is asked for is unmeasured
here.

"source 내용과 다른 요약" is deliberately NOT here as a detection test: the
dependency verifier has no semantic comparison, and
``test_a_summary_that_misstates_its_source_is_not_claimed_as_checked`` pins
that it says so instead of passing it."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from test.test_math_mvp_scenarios import (  # noqa: E402
    _SUM_TEXT,
    _Harness,
    _block,
    _claim_reply,
    _response,
    _sum_claim,
)
from src.common.schemas import ContentBlock, SemanticBlockType  # noqa: E402
from src.agents.text_agent import TextAgent  # noqa: E402
from src.core.artifact_graph import ArtifactGraphStore  # noqa: E402
from src.core.dependency_mapping import (  # noqa: E402
    CrossSectionObligation,
    DependencyMappingReport,
    MappingStatus,
)
from src.core.math_runtime import choose_citing_block  # noqa: E402
from src.core.schemas import CheckOutcome  # noqa: E402
from src.dataset.schemas import DependencyRelation  # noqa: E402

REF = DependencyRelation.MUST_REFERENCE


def _obligation(
    dependency_id: str = "cite_src",
    *,
    relation: DependencyRelation = REF,
    source: str = "src",
    target: str = "tgt",
    allowed: Optional[List[str]] = None,
    order_hint: Optional[Tuple[int, int]] = None,
    status: MappingStatus = MappingStatus.MATCHED,
    description: str = "the summary must cite the derivation of the total",
) -> CrossSectionObligation:
    matched = status == MappingStatus.MATCHED
    return CrossSectionObligation(
        dependency_id=dependency_id, relation=relation, description=description,
        source_section_id=source, target_section_id=target, status=status,
        matched_source_section_id=source if matched else None,
        matched_target_section_id=target if matched else None,
        allowed_labels=allowed if allowed is not None else [f"sec:{source}"],
        order_hint=order_hint, reason="" if matched else "target_section 'tgt' did not resolve",
    )


def _report(*obligations: CrossSectionObligation) -> DependencyMappingReport:
    return DependencyMappingReport(
        section_mappings=[], component_mappings=[], cross_section_obligations=list(obligations),
        component_dependency_obligations=[],
    )


def _harness(tmp: str, responses: List[str], sections, report, *, math: bool = True, dependency: bool = True,
             dependencies=None, record_snapshots: bool = False) -> _Harness:
    h = _Harness(tmp, responses, sections, dependencies=dependencies, report=report,
                 record_snapshots=record_snapshots)
    h.runtime.math_checks_enabled = math
    h.runtime.dependency_checks_enabled = dependency
    return h


def _draft(h: _Harness, *sections: str) -> None:
    """Draft and locally verify, in order -- what ``DocGenPipeline.run``
    does for every section (the local verify is also what mirrors a
    section into the store, so a source drafted first exists when its
    target is checked)."""
    for section in sections:
        h.draft(section)
        h.runtime.verify_and_repair_section(section)


def _blocks(tmp: str, section_id: str) -> dict:
    path = Path(tmp) / "req" / "sections" / f"{section_id}.blocks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {b["block_id"]: b for b in data["blocks"]}


_TABLE = "| Item | Amount |\n|---|---|\n| A | 12 |\n| B | 15 |"
_CITED = "As derived in \\Cref{sec:src}, the total is fixed."
_UNCITED = "As derived earlier, the total is fixed."
_SRC = "The total is derived here."


# ---------------------------------------------------------------------------
# 필수 인용 누락 / 잘못된 label / 허용된 참조
# ---------------------------------------------------------------------------


class MissingAndWrongCitationTest(unittest.TestCase):
    def _run_missing(self, target_text: str):
        tmp = tempfile.mkdtemp()
        h = _harness(
            tmp,
            [
                _response(_block("s1", _SRC)),
                _response(_block("t1", "Overview of the result."), _block("t2", target_text),
                          _block("tbl", _TABLE, "table")),
                _response(_block("t2", "The total, derived in \\Cref{sec:src}, is fixed.")),
            ],
            {"src": ["s1"], "tgt": ["t1", "t2", ("tbl", "table")]},
            _report(_obligation(description="cite the derivation of the total")),
        )
        _draft(h, "src")
        h.draft("tgt")
        before = _blocks(tmp, "tgt")
        changed = h.runtime.verify_and_repair_section("tgt")
        return tmp, h, before, changed

    def test_a_missing_required_citation_is_repaired_in_one_prose_block_and_the_rest_is_kept(self) -> None:
        tmp, h, before, changed = self._run_missing(_UNCITED)
        self.assertTrue(changed)
        after = _blocks(tmp, "tgt")
        self.assertIn("\\Cref{sec:src}", after["t2"]["content"])
        # 정상 block 보존: the other prose block and the table are untouched
        self.assertEqual(after["t1"], before["t1"])
        self.assertEqual(after["tbl"], before["tbl"])
        # the repair prompt named the exact label and the requirement
        self.assertIn("\\Cref{sec:src}", h.llm.prompts[-1])
        self.assertIn("cite the derivation of the total", h.llm.prompts[-1])
        summary = h.runtime.dependency_summary()
        self.assertEqual((summary.reference_pass, summary.reference_fail), (1, 0))
        self.assertEqual(summary.repairs_attempted, 1)
        self.assertEqual(summary.repairs_succeeded, 1)
        self.assertEqual(summary.unresolved, [])
        self.assertTrue(summary.verified)

    def test_the_block_chosen_is_the_one_about_the_source_not_simply_the_first(self) -> None:
        # t2 shares "total"/"derived" with the description; t1 (earlier) does not.
        tmp, h, before, _ = self._run_missing(_UNCITED)
        after = _blocks(tmp, "tgt")
        self.assertEqual(after["t1"], before["t1"])
        self.assertNotEqual(after["t2"], before["t2"])

    def test_a_citation_of_a_real_but_not_allowed_label_is_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SRC)),
                    _response(_block("o1", "Other.")),
                    _response(_block("t1", "As shown in \\Cref{sec:other}, it holds.")),
                    _response(_block("t1", "As shown in \\Cref{sec:src}, it holds.")),
                ],
                {"src": ["s1"], "other": ["o1"], "tgt": ["t1"]},
                _report(_obligation()),
            )
            _draft(h, "src", "other", "tgt")
            first = [
                e for e in h.runtime.store.evidence_history("tgt") if e.constraint_id == "cite_src::tgt"
            ][0]
            # \\Cref{sec:other} is a real, valid label -- just not one this
            # obligation allows; citing something is not citing the source.
            self.assertEqual(first.outcome, CheckOutcome.FAIL)
            self.assertIn("['sec:src']", first.detail)
            self.assertEqual(h.llm.calls, 4)
            self.assertTrue(h.runtime.dependency_summary().verified)

    def test_an_allowed_section_or_block_label_passes_with_no_repair_and_no_model_call(self) -> None:
        for cited, allowed in (("sec:src", None), ("eq:s_eq", ["sec:src", "eq:s_eq"])):
            with self.subTest(cited=cited), tempfile.TemporaryDirectory() as tmp:
                h = _harness(
                    tmp,
                    [_response(_block("s1", _SRC)), _response(_block("t1", f"By \\Cref{{{cited}}} it holds."))],
                    {"src": ["s1"], "tgt": ["t1"]},
                    _report(_obligation(allowed=allowed)),
                )
                _draft(h, "src", "tgt")
                self.assertEqual(h.llm.calls, 2)
                summary = h.runtime.dependency_summary()
                self.assertEqual(summary.reference_pass, 1)
                self.assertEqual(summary.repairs_attempted, 0)

    def test_a_citation_the_model_never_writes_ends_unresolved_within_the_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _UNCITED))]
                + [_response(_block("t1", "Still no citation here."))] * 2,
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation()),
            )
            _draft(h, "src", "tgt")
            # the local loop ended on its round limit: it says so itself (a run
            # whose closing pass never repairs again must not lose the reason)
            self.assertIn("repair_budget_exhausted", {u.kind for u in h.runtime.dependency_summary().unresolved})
            h.runtime.finalize()
            self.assertEqual(h.llm.calls, 4)  # 2 drafts + max_repair_rounds(2) repairs, then it stops
            summary = h.runtime.dependency_summary()
            kinds = {u.kind for u in summary.unresolved}
            self.assertEqual(kinds, {"reference_fail", "repair_budget_exhausted"})
            self.assertFalse(summary.verified)
            # budget cutoff / resume: a checkpoint restored later still holds the
            # live FAIL -- the old verdict is never read back as a PASS
            restored = ArtifactGraphStore.from_checkpoint(h.runtime.store.save_checkpoint(), branch_id="req")
            live = [e for e in restored.live_evidence("tgt") if e.constraint_id == "cite_src::tgt"]
            self.assertEqual([e.outcome for e in live], [CheckOutcome.FAIL])


# ---------------------------------------------------------------------------
# 여러 target 중 하나만 누락 / forward reference / 순서 / 미매핑
# ---------------------------------------------------------------------------


class TargetsOrderAndMappingTest(unittest.TestCase):
    def test_only_the_target_that_is_missing_the_citation_is_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SRC)),
                    _response(_block("a1", _CITED)),
                    _response(_block("b1", _UNCITED)),
                    _response(_block("b1", _CITED)),
                ],
                {"src": ["s1"], "ta": ["a1"], "tb": ["b1"]},
                _report(_obligation("d", target="ta"), _obligation("d", target="tb")),
            )
            _draft(h, "src", "ta")
            ta_version = h.runtime.store.latest("ta").ref.version
            _draft(h, "tb")
            h.runtime.finalize()
            summary = h.runtime.dependency_summary()
            self.assertEqual((summary.reference_obligations, summary.reference_pass), (2, 2))
            self.assertEqual(summary.repairs_attempted, 1)
            self.assertEqual(h.llm.calls, 4)
            self.assertEqual(h.runtime.store.latest("ta").ref.version, ta_version)  # the cited target is untouched
            self.assertIn("\\Cref{sec:src}", _blocks(tmp, "tb")["b1"]["content"])

    def test_a_forward_reference_is_not_failed_before_its_source_exists_and_is_checked_once_it_does(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("t1", "See \\Cref{sec:later} for the proof.")), _response(_block("l1", "Proof."))],
                {"tgt": ["t1"], "later": ["l1"]},
                _report(_obligation(source="later", allowed=["sec:later"])),
            )
            h.draft("tgt")
            h.runtime.verify_and_repair_section("tgt")
            local = [e for e in h.runtime.store.evidence_history("tgt") if e.constraint_id == "cite_src::tgt"]
            self.assertEqual([e.outcome for e in local], [CheckOutcome.UNKNOWN])  # source not drafted yet
            h.draft("later")
            h.runtime.verify_and_repair_section("later")
            h.runtime.finalize()
            summary = h.runtime.dependency_summary()
            self.assertEqual((summary.reference_pass, summary.reference_unknown), (1, 0))
            self.assertEqual(h.llm.calls, 2)

    def test_a_missing_forward_reference_is_repaired_at_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("t1", "The proof comes later.")),
                    _response(_block("l1", "Proof.")),
                    _response(_block("t1", "The proof is in \\Cref{sec:later}.")),
                ],
                {"tgt": ["t1"], "later": ["l1"]},
                _report(_obligation(source="later", allowed=["sec:later"], description="point to the proof")),
            )
            h.draft("tgt")
            h.runtime.verify_and_repair_section("tgt")
            self.assertEqual(h.llm.calls, 1)  # UNKNOWN locally: nothing to repair yet
            h.draft("later")
            h.runtime.verify_and_repair_section("later")
            h.runtime.finalize()
            self.assertEqual(h.llm.calls, 3)
            self.assertTrue(h.runtime.dependency_summary().verified)

    def test_an_order_violation_is_unresolved_and_never_sent_to_a_block_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(
                    _obligation(),
                    _obligation("src_first", relation=DependencyRelation.MUST_PRECEDE, order_hint=(1, 0)),
                ),
            )
            _draft(h, "src", "tgt")
            h.runtime.finalize()
            self.assertEqual(h.llm.calls, 2)
            summary = h.runtime.dependency_summary()
            self.assertEqual((summary.order_obligations, summary.order_fail), (1, 1))
            self.assertEqual(summary.repairs_attempted, 0)
            order = [u for u in summary.unresolved if u.kind == "order_fail"]
            self.assertEqual(len(order), 1)
            self.assertIn("no replan step", order[0].detail)
            self.assertFalse(summary.verified)

    def test_an_obligation_that_did_not_map_is_listed_not_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation(), _obligation("lost", status=MappingStatus.AMBIGUOUS)),
            )
            h.draft("src")
            h.draft("tgt")
            h.runtime.finalize()
            summary = h.runtime.dependency_summary()
            self.assertEqual((summary.obligations_total, summary.unmapped_obligations), (2, 1))
            self.assertEqual([u.kind for u in summary.unresolved], ["dependency_unmapped"])
            self.assertFalse(summary.verified)


# ---------------------------------------------------------------------------
# 인용만 있고 재사용은 없는 경우 / source 내용과 다른 요약 / 값 변경
# ---------------------------------------------------------------------------


class CitationIsNotReuseTest(unittest.TestCase):
    def test_a_citation_passes_the_reference_and_leaves_the_reuse_obligation_unchecked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation(), _obligation("reuse_def", relation=DependencyRelation.MUST_REUSE)),
            )
            _draft(h, "src", "tgt")
            h.runtime.finalize()
            dependency = h.runtime.dependency_summary()
            math = h.runtime.summary()
            self.assertEqual(dependency.reference_pass, 1)
            self.assertEqual(dependency.shared_value_obligations_in_math_summary, 1)
            self.assertTrue(dependency.verified)  # its scope: references/order only
            self.assertIn("must_reuse/must_be_consistent_with", dependency.scope)
            # 2026-11-27: the reuse takes the source's state; the source has no
            # checked calculation -- 2026-12-02: so the reuse is out of scope,
            # neither unresolved nor inherited
            self.assertNotIn("reuse_source_unverified", {u.kind for u in math.unresolved})
            self.assertIn("reuse_not_numeric", {u.kind for u in math.out_of_scope})
            self.assertEqual(math.reuse_inherited, [])
            self.assertFalse(math.verified)

    def test_with_the_math_family_off_the_reuse_obligation_is_listed_in_the_dependency_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation(), _obligation("reuse_def", relation=DependencyRelation.MUST_REUSE)),
                math=False,
            )
            h.draft("src")
            h.draft("tgt")
            h.runtime.finalize()
            dependency = h.runtime.dependency_summary()
            self.assertEqual([u.kind for u in dependency.unresolved], ["shared_value_not_checked"])
            self.assertIn("math verifier", dependency.unresolved[0].detail)
            self.assertFalse(h.runtime.summary().enabled)

    def test_a_summary_that_misstates_its_source_is_not_claimed_as_checked(self) -> None:
        """The citation is real and allowed, the sentence around it is false.
        The dependency verifier PASSes the citation (that is all it checks)
        and its own summary says its scope -- nothing in it claims the
        cited content was verified."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", "The total is 35.")),
                    _response(_block("t1", "As \\Cref{sec:src} proves, the total is 99.")),
                ],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation()),
                math=False,
            )
            h.draft("src")
            h.draft("tgt")
            h.runtime.finalize()
            summary = h.runtime.dependency_summary()
            # the PASS is about the citation, and that is all the record says
            self.assertEqual(summary.reference_pass, 1)
            evidence = [e for e in h.runtime.store.live_evidence("tgt") if e.constraint_id == "cite_src::tgt"]
            self.assertIn("via a real reference command", evidence[0].detail)
            self.assertTrue(summary.scope.startswith("must_reference, must_precede, unmapped obligations"))

    def test_a_new_source_version_unlives_the_targets_reference_pass_and_it_is_rechecked(self) -> None:
        """값 변경 / version binding: the must_reference PASS is bound to the
        source version it was checked against. A source repair makes it not
        live; the closing sweep re-checks the target (deterministic, no model
        call) and an unrelated section is not re-checked at all."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(36)])),  # wrong: 35
                    _response(_block("t1", _CITED)),
                    _response(_block("o1", "Unrelated.")),
                    _claim_reply(_sum_claim(35)),
                ],
                {"src": ["s1"], "tgt": ["t1"], "other": ["o1"]},
                _report(_obligation()),
            )
            for section in ("src", "tgt", "other"):
                h.draft(section)
            # mirror src WITHOUT its local math repair, so tgt is checked
            # against src v1 and the source is repaired only afterwards
            h.runtime.sync_section("src", new_section_version=True)
            h.runtime.verify_and_repair_section("tgt")
            h.runtime.verify_and_repair_section("other")
            pass_v1 = [e for e in h.runtime.store.live_evidence("tgt") if e.constraint_id == "cite_src::tgt"]
            self.assertEqual([e.outcome for e in pass_v1], [CheckOutcome.PASS])
            other_calls = h.check_calls_on("other", "o1")
            h.runtime.verify_and_repair_section("src", _mirrored=True)  # math repair -> new src version
            self.assertEqual(
                [e for e in h.runtime.store.live_evidence("tgt") if e.constraint_id == "cite_src::tgt"], []
            )
            h.runtime.finalize()
            live = [e for e in h.runtime.store.live_evidence("tgt") if e.constraint_id == "cite_src::tgt"]
            self.assertEqual([e.outcome for e in live], [CheckOutcome.PASS])
            self.assertNotEqual(live[0].input_versions, pass_v1[0].input_versions)
            self.assertEqual(h.check_calls_on("other", "o1") - other_calls, 0)  # unrelated: never re-checked
            self.assertTrue(h.runtime.dependency_summary().verified)


# ---------------------------------------------------------------------------
# the two families together
# ---------------------------------------------------------------------------


class FamiliesTogetherTest(unittest.TestCase):
    def test_a_claim_level_math_repair_cannot_drop_the_citation(self) -> None:
        """Before 2026-11-26 a math repair regenerated the whole block and
        could drop a citation (then caught and restored by the dependency
        pass). A claim-level repair rewrites only the claim's numbers, so the
        citation is still there and no dependency repair is needed."""
        cited_sum = "By \\Cref{sec:src}: " + _SUM_TEXT
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SRC)),
                    _response(_block("t1", cited_sum, math_claims=[_sum_claim(36)])),  # wrong sum, cited
                    _claim_reply(_sum_claim(35)),
                ],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation()),
            )
            _draft(h, "src", "tgt")
            self.assertEqual(h.llm.calls, 3)
            self.assertIn("\\Cref{sec:src}", _blocks(tmp, "tgt")["t1"]["content"])
            math, dependency = h.runtime.summary(), h.runtime.dependency_summary()
            self.assertTrue(math.verified)
            self.assertTrue(dependency.verified)
            self.assertEqual((math.repairs_attempted, math.repairs_succeeded), (1, 1))
            self.assertEqual(dependency.repairs_attempted, 0)

    def test_a_citation_repair_that_breaks_a_calculation_is_caught_and_the_claim_repaired(self) -> None:
        """The other direction still exists: a citation repair regenerates a
        block, and the regenerated block may state a wrong calculation. The
        math pass that follows a dependency repair catches it and repairs it
        at claim level, keeping the new citation."""
        cited_sum = "By \\Cref{sec:src}: " + _SUM_TEXT
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SRC)),
                    _response(_block("t1", _SUM_TEXT, math_claims=[_sum_claim(35)])),  # right sum, uncited
                    _response(_block("t1", cited_sum, math_claims=[_sum_claim(36)])),  # cited, sum now wrong
                    _claim_reply(_sum_claim(35)),
                ],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation()),
            )
            _draft(h, "src", "tgt")
            self.assertEqual(h.llm.calls, 4)
            content = _blocks(tmp, "tgt")["t1"]["content"]
            self.assertIn("\\Cref{sec:src}", content)
            self.assertIn("add up to 35", content)
            math, dependency = h.runtime.summary(), h.runtime.dependency_summary()
            self.assertTrue(math.verified)
            self.assertTrue(dependency.verified)
            self.assertEqual((math.repairs_attempted, math.repairs_succeeded), (1, 1))
            self.assertEqual((dependency.repairs_attempted, dependency.repairs_succeeded), (1, 1))

    def test_with_the_dependency_family_off_nothing_is_checked_or_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _UNCITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation()),
                dependency=False,
            )
            _draft(h, "src", "tgt")
            h.runtime.finalize()
            self.assertEqual(h.llm.calls, 2)
            self.assertEqual(h.check_calls_on("tgt"), 0)
            self.assertFalse(h.runtime.dependency_summary().enabled)


# ---------------------------------------------------------------------------
# DocGenPipeline.run(): the real C1 mapping, the CLI flag, the run log
# ---------------------------------------------------------------------------


def _benchmark_item():
    from src.dataset.schemas import (
        BenchmarkItem,
        ComponentType,
        ConstraintType,
        CrossSectionDependency,
        Difficulty,
        DocumentType,
        Domain,
        EvaluationContract,
        HardConstraint,
        LayoutRequirements,
        RequiredComponent,
        RequiredSection,
        SourceProvenanceEntry,
        TargetLength,
    )

    components = [
        RequiredComponent(
            component_id="total_definition", type=ComponentType.DEFINITION, placement="derivation",
            description="Define the total.", reference_required=False,
        )
    ]
    sections = [
        RequiredSection(section_id=s, title=s, purpose="p", target_words=50)
        for s in ("derivation", "summary", "appendix")
    ]
    dependencies = [
        CrossSectionDependency(
            dependency_id="cite_derivation", source_section="derivation", target_sections=["summary"],
            relation="must_reference", description="the summary must cite the derivation of the total",
        ),
        CrossSectionDependency(
            dependency_id="derivation_first", source_section="derivation", target_sections=["summary"],
            relation="must_precede", description="the derivation comes before the summary",
        ),
        CrossSectionDependency(
            dependency_id="cite_from_appendix", source_section="derivation", target_sections=["appendix"],
            relation="must_reference", description="the appendix must cite the derivation",
        ),
    ]
    return BenchmarkItem(
        sample_id="c45_pipeline", domain=Domain.MATHEMATICS, subdomain="calculus",
        document_type=DocumentType.LECTURE_NOTE, difficulty=Difficulty.BASIC,
        title="C4/C5 pipeline fixture", overview="overview", audience="students", document_purpose="teach",
        target_length=TargetLength(target_pages=5, min_words=100, max_words=2000, min_sections=1, max_sections=10),
        required_sections=sections, required_components=components,
        hard_constraints=[HardConstraint(constraint_id="c1", type=ConstraintType.OTHER, description="d")],
        cross_section_dependencies=dependencies,
        layout_requirements=LayoutRequirements(preferred_layout_profile="default"),
        evaluation_contract=EvaluationContract(), natural_language_instruction="write it",
        source_provenance=[SourceProvenanceEntry(source_id="s1", usage="background")],
    )


class PipelineRunTest(unittest.TestCase):
    """The blueprint has no "appendix" section, so the real C1 mapping
    leaves that obligation unmapped -- it must show up, not vanish."""

    def _run(self, tmp: str, responses: List[str], *, dependency: bool):
        from test.test_math_pilot import _pipeline

        pipeline = _pipeline(tmp, responses, {"derivation": ["d1"], "summary": ["m1"]})
        pipeline.dependency_verification_enabled = dependency
        pipeline.run("write it", "run1", iterations=1, benchmark_item=_benchmark_item())
        result = json.loads((Path(tmp) / "run1" / "run_result.json").read_text(encoding="utf-8"))
        return pipeline, result["additional_verifier_metadata"]

    def test_the_cli_path_repairs_the_missing_citation_and_logs_the_dependency_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, metadata = self._run(
                tmp,
                [
                    _response(_block("d1", "The total is derived here.")),
                    _response(_block("m1", "In short, the total is fixed.")),
                    _response(_block("m1", "In short, the total derived in \\Cref{sec:derivation} is fixed.")),
                ],
                dependency=True,
            )
            self.assertEqual(pipeline.llm.calls, 3)
            self.assertTrue(metadata["dependency_verifier_enabled"])
            summary = metadata["dependency_verification_summary"]
            self.assertEqual((summary["reference_obligations"], summary["reference_pass"]), (1, 1))
            self.assertEqual((summary["order_obligations"], summary["order_pass"]), (1, 1))
            self.assertEqual(summary["unmapped_obligations"], 1)
            self.assertEqual([u["kind"] for u in summary["unresolved"]], ["dependency_unmapped"])
            self.assertFalse(summary["verified"])
            self.assertEqual(summary["repairs_succeeded"], 1)
            report = json.loads((Path(tmp) / "run1" / "math_verification.json").read_text(encoding="utf-8"))
            self.assertEqual(report["dependency_summary"], summary)
            self.assertIn("cite_derivation::summary", {e["constraint_id"] for e in report["evidence"]})

    def test_with_the_trigger_off_nothing_is_checked_and_nothing_is_reported_as_a_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, metadata = self._run(
                tmp,
                [
                    _response(_block("d1", "The total is derived here.")),
                    _response(_block("m1", "In short, the total is fixed.")),
                ],
                dependency=False,
            )
            self.assertEqual(pipeline.llm.calls, 2)
            self.assertFalse(metadata["dependency_verifier_enabled"])
            self.assertIsNone(metadata["dependency_verification_summary"])


# ---------------------------------------------------------------------------
# pieces
# ---------------------------------------------------------------------------


class PiecesTest(unittest.TestCase):
    def test_choose_citing_block_skips_tables_and_equations_and_says_which_rule_it_used(self) -> None:
        blocks = [
            ContentBlock(block_id="tbl", type=SemanticBlockType.TABLE, text=_TABLE),
            ContentBlock(block_id="eq", type=SemanticBlockType.EQUATION, text="x = 1"),
            ContentBlock(block_id="p1", type=SemanticBlockType.PARAGRAPH, text="Intro."),
            ContentBlock(block_id="p2", type=SemanticBlockType.PARAGRAPH, text="The derivation of the total."),
        ]
        chosen, rule = choose_citing_block(blocks, _obligation(description="cite the derivation"))
        self.assertEqual(chosen, "p2")
        self.assertIn("most words", rule)
        chosen, rule = choose_citing_block(blocks[:3], _obligation(description="zzz qqq"))
        self.assertEqual(chosen, "p1")
        self.assertIn("first prose block", rule)
        self.assertEqual(choose_citing_block(blocks[:2], _obligation())[0], None)

    def test_the_must_reference_prompt_line_names_the_label_to_cite(self) -> None:
        from test.test_math_mvp_scenarios import _graph

        graph = _graph({"src": ["s1"], "tgt": ["t1"]})
        graph.nodes["tgt"].spec["dependency_notes"] = [
            {"depends_on": "src", "relation": "must_reference", "description": "cite the derivation"}
        ]
        agent = TextAgent(llm_client=None)
        text = agent._build_dependency_context(graph.nodes["tgt"], graph)
        self.assertIn("\\Cref{sec:src}", text)
        self.assertIn("sec:src", graph.label_registry)
        self.assertIn("not a citation", text)


if __name__ == "__main__":
    unittest.main()
