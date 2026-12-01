"""G1/G2: rubric registry, gold label tasks, Excel round trip, verifier key."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import test.test_math_runtime as math_runtime_tests
from src.dataset.schemas import (
    BenchmarkItem,
    ComponentType,
    ConstraintType,
    CrossSectionDependency,
    DependencyRelation,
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
from src.evaluation.gold_labels import (
    HIDDEN_TASK_FIELDS,
    EvaluationType,
    GoldLabel,
    HumanVerdict,
    RaterRole,
    VerifierScope,
    agreement,
    build_document_quality_tasks,
    build_verifier_judgment_tasks,
    compare,
    coverage_summary,
    export_annotator_materials,
    export_repair_snapshots,
    read_label_workbook,
    read_task_key,
    select_second_rater_tasks,
    write_label_workbook,
    write_task_key,
)
from src.evaluation.gold_rubric import (
    CRITERIA,
    DEPENDENCY_CRITERION,
    DOCUMENT_CRITERIA,
    HARD_CONSTRAINT_CRITERION,
    RUBRIC_VERSION,
)

DOC = Path(__file__).resolve().parents[1] / "docs" / "av_stage5_g1_g2_rubric_and_labels.md"


def _item() -> BenchmarkItem:
    return BenchmarkItem(
        sample_id="sample_gold",
        domain=Domain.MATHEMATICS,
        subdomain="calculus",
        document_type=DocumentType.LECTURE_NOTE,
        difficulty=Difficulty.BASIC,
        title="Taylor Polynomials",
        overview="o",
        audience="a",
        document_purpose="p",
        target_length=TargetLength(target_pages=4, min_words=100, max_words=2000, min_sections=1, max_sections=10),
        required_sections=[
            RequiredSection(section_id="formal_definition", title="Formal Definition", purpose="define",
                            required_points=["Define T_n(x).", "Introduce f^{(n)}(a)."], target_words=100),
            RequiredSection(section_id="summary", title="Summary", purpose="sum up",
                            required_points=["Restate the definition."], target_words=100),
        ],
        required_components=[
            RequiredComponent(component_id="definition_core", type=ComponentType.DEFINITION,
                              placement="formal_definition", description="Define it.", reference_required=True),
            RequiredComponent(component_id="worked_example_1", type=ComponentType.WORKED_EXAMPLE,
                              placement="summary", description="Example.", depends_on=["definition_core"]),
        ],
        hard_constraints=[
            HardConstraint(constraint_id="terms", type=ConstraintType.TERMINOLOGY_CONSISTENCY, description="fixed terms"),
            HardConstraint(constraint_id="notation", type=ConstraintType.NOTATION_CONSISTENCY, description="fixed symbols"),
        ],
        cross_section_dependencies=[
            CrossSectionDependency(dependency_id="reuse_core", source_section="formal_definition",
                                   target_sections=["summary"], relation=DependencyRelation.MUST_REUSE, description="reuse"),
            # the benchmark really lists a target twice sometimes
            CrossSectionDependency(dependency_id="cite_def", source_section="formal_definition",
                                   target_sections=["summary", "summary"], relation=DependencyRelation.MUST_REFERENCE,
                                   description="cite it"),
            CrossSectionDependency(dependency_id="consistent", source_section="formal_definition",
                                   target_sections=["summary"], relation=DependencyRelation.MUST_BE_CONSISTENT_WITH,
                                   description="same values"),
        ],
        layout_requirements=LayoutRequirements(preferred_layout_profile="default"),
        forbidden_content=["invented citations", "agent commentary"],
        evaluation_contract=EvaluationContract(),
        natural_language_instruction="write it",
        source_provenance=[SourceProvenanceEntry(source_id="s1", usage="background")],
    )


def _fake_run(tmp: str) -> Path:
    run = Path(tmp) / "run"
    (run / "sections").mkdir(parents=True)
    (run / "math_verification.json").write_text(json.dumps({
        "evidence": [
            {"constraint_id": "cite_def::summary", "outcome": "fail", "detail": "SECRET-FAIL-DETAIL",
             "checked_artifact": {"artifact_id": "sec_summary", "version": 1, "kind": "section"}, "findings": []},
            {"constraint_id": "cite_def::summary", "outcome": "pass", "detail": "SECRET-PASS-DETAIL",
             "checked_artifact": {"artifact_id": "sec_summary", "version": 2, "kind": "section"}, "findings": []},
        ],
        "dependency_mapping": {"section_mappings": [
            {"section_id": "formal_definition", "status": "matched", "matched_section_id": "sec_formal_definition"},
            {"section_id": "summary", "status": "matched", "matched_section_id": "sec_summary"},
        ]},
    }), encoding="utf-8")
    return run


class RubricRegistryTest(unittest.TestCase):
    def test_every_mapping_points_to_a_known_criterion_and_must_reuse_is_not_judged(self) -> None:
        for criterion_id in [*HARD_CONSTRAINT_CRITERION.values(), *DOCUMENT_CRITERIA]:
            self.assertIn(criterion_id, CRITERIA)
        self.assertEqual(set(HARD_CONSTRAINT_CRITERION), set(ConstraintType))
        self.assertEqual(set(DEPENDENCY_CRITERION), set(DependencyRelation))
        self.assertIsNone(DEPENDENCY_CRITERION[DependencyRelation.MUST_REUSE])
        for criterion_id in DEPENDENCY_CRITERION.values():
            self.assertTrue(criterion_id is None or criterion_id in CRITERIA)

    def test_v1_is_final_and_run_records_default_to_it(self) -> None:
        from src.evaluation.gold_rubric import RUBRIC_FINALIZED
        from src.evaluation.schemas import AdditionalVerifierRunMetadata

        self.assertEqual(RUBRIC_VERSION, "av_rubric_v1")
        self.assertTrue(RUBRIC_FINALIZED)
        metadata = AdditionalVerifierRunMetadata()
        self.assertEqual((metadata.rubric_version, metadata.rubric_finalized), (RUBRIC_VERSION, RUBRIC_FINALIZED))
        # Q1: component dependencies are judged on citation only
        self.assertIn("인용하지 않으면 fail", CRITERIA["CMP-DEP"].question)
        self.assertNotIn("사용하는가", CRITERIA["CMP-DEP"].question)

    def test_the_rubric_document_lists_exactly_the_coded_criteria(self) -> None:
        text = DOC.read_text(encoding="utf-8")
        documented = set(re.findall(r"^\| `([A-Z]+(?:-[A-Z]+)*)` \|", text, flags=re.MULTILINE))
        self.assertEqual(documented, set(CRITERIA))
        self.assertIn(RUBRIC_VERSION, text)


class DocumentQualityTasksTest(unittest.TestCase):
    def test_one_task_per_requirement_target_and_no_task_for_must_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks, keys = build_document_quality_tasks(
                _item(), _fake_run(tmp), run_id="runA", document_code="D001", condition_code="C2")
        by_criterion = {}
        for task in tasks:
            by_criterion.setdefault(task.criterion_id, []).append(task)
        self.assertEqual(len(by_criterion["SEC-PRESENT"]), 2)
        self.assertEqual(len(by_criterion["SEC-POINT"]), 3)
        self.assertEqual(len(by_criterion["CMP-PRESENT"]), 2)
        self.assertEqual(len(by_criterion["CMP-REF"]), 1)  # only reference_required
        self.assertEqual([t.target_id for t in by_criterion["CMP-DEP"]], ["worked_example_1->definition_core"])
        self.assertEqual(len(by_criterion["DEP-REF"]), 1)  # duplicated target -> one task
        self.assertEqual(len(by_criterion["DEP-CONS"]), 1)
        self.assertNotIn("reuse_core::summary", {t.target_id for t in tasks})
        self.assertEqual(len(by_criterion["FORBID"]), 2)
        for criterion_id in DOCUMENT_CRITERIA:
            self.assertEqual(len(by_criterion[criterion_id]), 1)
        self.assertEqual(len({t.task_id for t in tasks}), len(tasks))
        self.assertEqual(by_criterion["SEC-POINT"][0].generated_section_hint, "sec_formal_definition")

        key = {k.task_id: k for k in keys}
        ref_key = key[by_criterion["DEP-REF"][0].task_id]
        self.assertEqual(ref_key.verifier_scope, VerifierScope.IN_SCOPE)
        self.assertTrue(ref_key.verifier_executed)
        self.assertEqual(ref_key.verifier_outcome, "pass")  # the final version's verdict
        self.assertEqual(key[by_criterion["CMP-REF"][0].task_id].verifier_scope, VerifierScope.NO_VERIFIER)
        self.assertEqual(key[by_criterion["DEP-CONS"][0].task_id].verifier_scope, VerifierScope.NO_VERIFIER)
        self.assertEqual(key[by_criterion["FMT-MD-EMPH"][0].task_id].verifier_scope, VerifierScope.OUT_OF_SCOPE)

    def test_task_ids_are_stable_across_builds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = _fake_run(tmp)
            first, _ = build_document_quality_tasks(_item(), run, run_id="runA", document_code="D1", condition_code="C")
            second, _ = build_document_quality_tasks(_item(), run, run_id="runA", document_code="D9", condition_code="X")
        self.assertEqual([t.task_id for t in first], [t.task_id for t in second])


class VerifierJudgmentTasksTest(unittest.TestCase):
    """Through a real DocGenPipeline.run: a wrong sum (36) is repaired to 35.
    The report must carry both judged versions' content, so each verdict
    becomes a task about the text it was actually about."""

    def _run(self, tmp: str) -> Path:
        llm = math_runtime_tests.RecordingLLM([
            math_runtime_tests._response(math_runtime_tests._block(
                "b1", math_runtime_tests._SUM_CONTENT, math_claims=[math_runtime_tests._sum_claim(36)])),
            math_runtime_tests._claim_fix(35),
        ])
        pipeline, _ = math_runtime_tests.PipelineRunTest()._pipeline(tmp, llm)
        pipeline.run("write it", "run1", iterations=1)
        return Path(tmp) / "run1"

    def test_report_saves_the_judged_versions_and_each_verdict_is_a_task_on_its_own_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run(tmp)
            report = json.loads((run / "math_verification.json").read_text(encoding="utf-8"))
            self.assertIn("b1@v1", report["checked_artifact_versions"])
            self.assertIn("b1@v2", report["checked_artifact_versions"])
            self.assertIn("dependency_mapping", report)
            tasks, keys, skipped = build_verifier_judgment_tasks(
                run, run_id="run1", sample_id="s", document_code="D001", condition_code="C1")
        self.assertEqual(skipped, [])
        self.assertEqual([t.criterion_id for t in tasks], ["CALC-NUM", "CALC-NUM"])
        self.assertEqual([t.artifact_version for t in tasks], [1, 2])
        self.assertEqual([k.verifier_outcome for k in keys], ["fail", "pass"])
        self.assertEqual([k.first_verdict_for_constraint for k in keys], [True, False])
        for task, expected in zip(tasks, ("36", "35")):
            self.assertIsNotNone(task.anchor_line)
            line = task.content_shown.split("\n")[task.anchor_line - 1]
            self.assertIn(expected, line)  # the anchor points at the judged number in the judged text
            self.assertNotIn("fail", task.question + task.target_description)

    def test_a_report_written_before_the_change_is_skipped_not_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = _fake_run(tmp)
            tasks, keys, skipped = build_verifier_judgment_tasks(
                run, run_id="r", sample_id="s", document_code="D", condition_code="C")
        self.assertEqual((tasks, keys), ([], []))
        self.assertIn("checked_artifact_versions", skipped[0])


class WorkbookRoundTripTest(unittest.TestCase):
    def _tasks(self, tmp: str):
        return build_document_quality_tasks(_item(), _fake_run(tmp), run_id="runA-SECRET", document_code="D001",
                                            condition_code="COND-SECRET")

    def test_the_workbook_hides_run_condition_and_verifier_side(self) -> None:
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory() as tmp:
            tasks, _ = self._tasks(tmp)
            path = write_label_workbook(tasks, Path(tmp) / "labels.xlsx")
            cells = " ".join(
                str(value) for sheet in load_workbook(path).worksheets
                for row in sheet.iter_rows(values_only=True) for value in row if value is not None
            )
        for secret in ("runA-SECRET", "COND-SECRET", "sample_gold", "SECRET-PASS-DETAIL", "SECRET-FAIL-DETAIL"):
            self.assertNotIn(secret, cells)
        for field in HIDDEN_TASK_FIELDS:
            self.assertNotIn(field, cells)

    def test_labels_are_read_back_and_bad_rows_are_reported_not_counted(self) -> None:
        from openpyxl import load_workbook

        with tempfile.TemporaryDirectory() as tmp:
            tasks, _ = self._tasks(tmp)
            path = write_label_workbook(tasks, Path(tmp) / "labels.xlsx")
            workbook = load_workbook(path)
            workbook["안내"]["B3"] = "user1"
            sheet = workbook["라벨"]
            header = [c.value for c in sheet[1]]
            verdict, rationale, location = (header.index(h) + 1 for h in ("판정", "사유", "근거 위치"))
            fills = {
                2: ("pass", None, None),
                3: ("fail", "missing T_n", "sections/sec_formal_definition.tex:12"),
                4: ("unknown", "cannot tell", None),
                5: ("fail", "no location", None),       # R0: fail needs a location
                6: ("ok", None, None),                  # not a verdict
                7: ("unknown", None, None),             # R0: unknown needs a rationale
                8: ("N/A", None, None),                 # case-insensitive
            }
            for row, (v, r, l) in fills.items():
                sheet.cell(row=row, column=verdict, value=v)
                sheet.cell(row=row, column=rationale, value=r)
                sheet.cell(row=row, column=location, value=l)
            workbook.save(path)
            result = read_label_workbook(path, tasks)
        self.assertEqual([l.human_verdict for l in result.labels],
                         [HumanVerdict.PASS, HumanVerdict.FAIL, HumanVerdict.UNKNOWN, HumanVerdict.NOT_APPLICABLE])
        self.assertTrue(all(l.annotator_id == "user1" and l.rater_role == RaterRole.PRIMARY for l in result.labels))
        self.assertEqual(len(result.errors), 3)
        self.assertEqual(len(result.unlabeled_task_ids), len(tasks) - 4 - 3)

    def test_missing_annotator_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks, _ = self._tasks(tmp)
            path = write_label_workbook(tasks, Path(tmp) / "labels.xlsx")
            result = read_label_workbook(path, tasks)
        self.assertTrue(any("annotator_id" in e for e in result.errors))

    def test_key_file_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks, keys = self._tasks(tmp)
            path = write_task_key(tasks, keys, Path(tmp) / "key.json")
            tasks2, keys2 = read_task_key(path)
        self.assertEqual(tasks2, tasks)
        self.assertEqual(keys2, keys)


class ComparisonAndAgreementTest(unittest.TestCase):
    def test_unlabeled_and_unexecuted_are_counted_never_as_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks, keys = build_document_quality_tasks(_item(), _fake_run(tmp), run_id="r", document_code="D",
                                                       condition_code="C")
        dep_ref = next(t for t in tasks if t.criterion_id == "DEP-REF")
        labels = [GoldLabel(task_id=dep_ref.task_id, rubric_version=RUBRIC_VERSION, annotator_id="u",
                            rater_role=RaterRole.PRIMARY, human_verdict=HumanVerdict.FAIL, rationale="x",
                            evidence_location="y")]
        records = compare(tasks, labels, keys)
        summary = coverage_summary(records)
        self.assertEqual(summary["DEP-REF"]["human_fail"], 1)
        self.assertEqual(summary["DEP-REF"]["verifier_decided"], 1)
        self.assertEqual(summary["SEC-POINT"]["unlabeled"], 3)
        self.assertNotIn("human_pass", summary["SEC-POINT"])
        self.assertEqual(summary["CMP-REF"]["verifier_no_verifier"], 1)

    def test_second_rater_subset_is_stratified_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks, _ = build_document_quality_tasks(_item(), _fake_run(tmp), run_id="r", document_code="D",
                                                    condition_code="C")
        a = select_second_rater_tasks(tasks, fraction=0.2, min_per_criterion=1, seed=3)
        b = select_second_rater_tasks(tasks, fraction=0.2, min_per_criterion=1, seed=3)
        self.assertEqual([t.task_id for t in a], [t.task_id for t in b])
        self.assertEqual({t.criterion_id for t in a}, {t.criterion_id for t in tasks})
        self.assertEqual(len(select_second_rater_tasks(tasks, min_per_criterion=100)), len(tasks))

    def test_agreement_rate_and_kappa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks, _ = build_document_quality_tasks(_item(), _fake_run(tmp), run_id="r", document_code="D",
                                                    condition_code="C")
        points = [t for t in tasks if t.criterion_id == "SEC-POINT"]

        def label(task, verdict, role):
            return GoldLabel(task_id=task.task_id, rubric_version=RUBRIC_VERSION, annotator_id=role.value,
                             rater_role=role, human_verdict=verdict, rationale="r", evidence_location="l")

        primary = [label(points[0], HumanVerdict.PASS, RaterRole.PRIMARY), label(points[1], HumanVerdict.FAIL, RaterRole.PRIMARY),
                   label(points[2], HumanVerdict.PASS, RaterRole.PRIMARY)]
        second = [label(points[0], HumanVerdict.PASS, RaterRole.SECOND), label(points[1], HumanVerdict.PASS, RaterRole.SECOND),
                  label(points[2], HumanVerdict.PASS, RaterRole.SECOND)]
        (row,) = agreement(tasks, primary, second)
        self.assertEqual((row.both_labeled, row.agreed), (3, 2))
        self.assertAlmostEqual(row.agreement_rate, 2 / 3)
        # p_o = 2/3, p_e = (2/3)(1) + (1/3)(0) = 2/3 -> kappa 0
        self.assertAlmostEqual(row.cohen_kappa, 0.0)
        self.assertEqual(row.disagreements, [points[1].task_id])


class MaterialsExportTest(unittest.TestCase):
    def test_only_pdf_and_rendered_tex_are_copied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = _fake_run(tmp)
            for name in ("main.pdf", "main.tex", "run_result.json"):
                (run / name).write_text("x")
            for name in ("sec_a.tex", "sec_a.draft.tex", "sec_a.pre_repair_1.draft.tex", "sec_a.blocks.json"):
                (run / "sections" / name).write_text("x")
            dest = export_annotator_materials(run, Path(tmp) / "D001")
            copied = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
        self.assertEqual(copied, ["main.pdf", "main.tex", "sections/sec_a.tex"])

    def test_repair_snapshots_copy_only_draft_tex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = _fake_run(tmp)
            for name in ("sec_a.tex", "sec_a.draft.tex", "sec_a.pre_repair_1.draft.tex",
                         "sec_a.pre_repair_1.blocks.json", "sec_a.blocks.json"):
                (run / "sections" / name).write_text("x")
            names = export_repair_snapshots(run, Path(tmp) / "snap" / "D001")
            copied = sorted(p.name for p in (Path(tmp) / "snap" / "D001").iterdir())
            empty = export_repair_snapshots(Path(tmp) / "nothing", Path(tmp) / "snap" / "D002")
            self.assertFalse((Path(tmp) / "snap" / "D002").exists())
        self.assertEqual(names, ["sec_a.draft.tex", "sec_a.pre_repair_1.draft.tex"])
        self.assertEqual(copied, names)
        self.assertEqual(empty, [])


if __name__ == "__main__":
    unittest.main()
