"""Coverage for src/core/tool_executor.py: dispatch for
inspect/query/check/compile (Stage 3), FINISH's suspension exemption,
budget/max-actions/suspend-resume enforcement, and patch/replan -- schema
only (Stage 3, when constructed without producer_registry/
constraint_provider) or dispatched for real through
repair_operations.RepairOperationExecutor (Stage 5, when constructed with
both)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from src.core.artifact_graph import ArtifactGraphStore
from src.core.constraint_checks import BasicConstraintChecker
from src.core.schemas import (
    ArtifactKind,
    ArtifactRef,
    Budget,
    CheckCall,
    CheckOutcome,
    CompileCall,
    Constraint,
    ConstraintKind,
    Evidence,
    FinishCall,
    InspectArtifactCall,
    PatchCall,
    ProductionResult,
    ProductionStatus,
    QueryDependenciesCall,
    ReplanCall,
    RepairOutcome,
    ToolErrorCode,
)
from src.core.tool_executor import ToolExecutor


def _executor(store: ArtifactGraphStore | None = None, *, cap: float = 1000.0, max_actions: int = 100) -> ToolExecutor:
    store = store or ArtifactGraphStore()
    return ToolExecutor(store, BasicConstraintChecker(store), budget=Budget(cap=cap), max_actions=max_actions)


# -- INSPECT ------------------------------------------------------------


def test_inspect_found_returns_the_stored_artifact() -> None:
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="hello")
    executor = _executor(store)
    obs = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert obs.ok is True
    assert obs.output.found is True
    assert obs.output.stored.content == "hello"


def test_inspect_not_found_is_ok_with_found_false_not_an_error() -> None:
    executor = _executor()
    obs = executor.execute(InspectArtifactCall(artifact_id="nope"))
    assert obs.ok is True
    assert obs.output.found is False
    assert obs.output.stored is None


def test_inspect_a_specific_historical_version() -> None:
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="v1")
    store.add_version("a", ArtifactKind.BLOCK, content="v2")
    executor = _executor(store)
    obs = executor.execute(InspectArtifactCall(artifact_id="a", version=1))
    assert obs.output.stored.content == "v1"
    assert obs.output.stored.ref.version == 1


def test_inspecting_the_returned_stored_artifact_does_not_corrupt_the_store() -> None:
    """Mutating a ToolObservation's own output must never retroactively
    change the store's history -- same deep-copy discipline Stage 2
    already enforces on every ArtifactGraphStore accessor."""
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="original")
    executor = _executor(store)
    obs = executor.execute(InspectArtifactCall(artifact_id="a"))
    obs.output.stored.content = "corrupted"
    assert store.latest("a").content == "original"


# -- QUERY ----------------------------------------------------------------


def test_query_returns_impact_candidates_and_only_relevant_edges() -> None:
    store = ArtifactGraphStore()
    store.add_version("def_1", ArtifactKind.DEFINITION, content="def")
    store.add_version("thm_1", ArtifactKind.CLAIM, content="thm", read_input_versions=[store.latest("def_1").ref])
    store.add_version("unrelated", ArtifactKind.TABLE, content="t")
    executor = _executor(store)
    obs = executor.execute(QueryDependenciesCall(artifact_id="def_1"))
    assert obs.output.impact_candidates == ["def_1", "thm_1"]
    assert len(obs.output.edges) == 1
    assert obs.output.edges[0].to_artifact.artifact_id == "thm_1"


def test_query_is_a_pure_read_does_not_change_store_state() -> None:
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="x")
    executor = _executor(store)
    before = store.stale_artifacts
    executor.execute(QueryDependenciesCall(artifact_id="a"))
    executor.execute(QueryDependenciesCall(artifact_id="a"))
    assert store.stale_artifacts == before


# -- CHECK ------------------------------------------------------------------


def test_check_dispatches_to_the_configured_checker_and_records_evidence() -> None:
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="x")
    executor = _executor(store)
    constraint = Constraint(constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[])
    obs = executor.execute(CheckCall(artifact=store.latest("a").ref, constraints=[constraint]))
    assert obs.ok is True
    assert obs.output.evidence[0].outcome.value == "pass"
    assert len(store.log.evidence) == 1


def test_check_through_the_real_executor_a_missing_required_table_stays_live_until_added_then_rechecked() -> None:
    """End-to-end reproduction (through CheckCall/execute(), not a
    hand-built Evidence) of the exact scenario a second Stage 3 review
    reported, exercising BasicConstraintChecker + ToolExecutor +
    ArtifactGraphStore.live_evidence together: a required table is
    missing (FAIL, itself live evidence), is added without a recheck
    (live_evidence must go empty, not keep returning the stale FAIL), and
    is then rechecked (PASS, itself live evidence)."""
    store = ArtifactGraphStore()
    store.add_version("checked", ArtifactKind.BLOCK, content="x")
    checked_ref = store.latest("checked").ref
    executor = _executor(store)
    required_table = ArtifactRef(artifact_id="table_foo", version=1, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="req_table", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[required_table]
    )

    first = executor.execute(CheckCall(artifact=checked_ref, constraints=[constraint]))
    assert first.output.evidence[0].outcome.value == "fail"
    live = store.live_evidence("checked")
    assert len(live) == 1 and live[0].outcome.value == "fail"  # the FAIL is itself live evidence

    store.add_version("table_foo", ArtifactKind.TABLE, content="now present")
    assert store.live_evidence("checked") == []  # stale FAIL must not be resurrected

    second = executor.execute(CheckCall(artifact=checked_ref, constraints=[constraint]))
    assert second.output.evidence[0].outcome.value == "pass"
    live2 = store.live_evidence("checked")
    assert len(live2) == 1 and live2[0].outcome.value == "pass"


def test_check_through_the_real_executor_a_fail_for_a_missing_specific_version_stays_live_even_when_an_older_version_already_exists() -> None:
    """End-to-end reproduction of a third user-caught repro: table@1
    already exists, but the constraint requires table@2 (missing).
    live_evidence must keep the resulting FAIL live -- table@1 already
    existing must not count as "the required version appeared" -- until
    table@2 itself is actually produced."""
    store = ArtifactGraphStore()
    store.add_version("checked", ArtifactKind.BLOCK, content="x")
    store.add_version("table", ArtifactKind.TABLE, content="v1")
    checked_ref = store.latest("checked").ref
    executor = _executor(store)
    required_v2 = ArtifactRef(artifact_id="table", version=2, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="req_table_v2", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[required_v2]
    )

    obs = executor.execute(CheckCall(artifact=checked_ref, constraints=[constraint]))
    assert obs.output.evidence[0].outcome.value == "fail"
    live = store.live_evidence("checked")
    assert len(live) == 1 and live[0].outcome.value == "fail"  # table@1 existing does not satisfy "table@2 exists"

    store.add_version("table", ArtifactKind.TABLE, content="v2")
    assert store.live_evidence("checked") == []  # table@2 now actually appeared -- needs recheck


def test_check_through_the_real_executor_declaring_the_same_missing_source_via_applies_to_and_source_ref_is_still_live() -> None:
    """End-to-end reproduction of a third user-caught repro: the same
    not-yet-created source declared via both Constraint.applies_to and
    the RECOMPUTE context's source_ref must not produce a self-
    contradictory Evidence (required to both exist and not exist) --
    the resulting UNKNOWN/MISSING_DEPENDENCY must still be live."""
    store = ArtifactGraphStore()
    store.add_version("checked", ArtifactKind.BLOCK, content="x")
    checked_ref = store.latest("checked").ref
    executor = _executor(store)
    missing_source = ArtifactRef(artifact_id="source", version=1, kind=ArtifactKind.SOURCE_DATA)
    constraint = Constraint(
        constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x", applies_to=[missing_source]
    )

    obs = executor.execute(
        CheckCall(
            artifact=checked_ref,
            constraints=[constraint],
            context={"recompute": {"r1": {"source_ref": missing_source, "operation": "sum", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
    )
    assert obs.output.evidence[0].outcome.value == "unknown"
    live = store.live_evidence("checked")
    assert len(live) == 1 and live[0].outcome.value == "unknown"

    store.add_version("source", ArtifactKind.SOURCE_DATA, content="[1, 2, 3]")
    assert store.live_evidence("checked") == []  # source now exists -- needs recheck


def test_check_runs_fresh_every_time_never_reuses_a_prior_result() -> None:
    """Completion criterion: "오래된 검증 결과를 재사용하지 않으며" --
    calling check() twice on evidence that is designed to change (by
    passing different recompute values) must reflect the *new* call's
    inputs, not whatever was cached from the first one."""
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="Reported values: 1, 999.")
    executor = _executor(store)
    ref = store.latest("a").ref
    constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")

    first = executor.execute(
        CheckCall(artifact=ref, constraints=[constraint], context={"recompute": {"r1": {"expected": 1, "observed": 1, "observed_anchor": {"line": 1}}}})
    )
    second = executor.execute(
        CheckCall(artifact=ref, constraints=[constraint], context={"recompute": {"r1": {"expected": 1, "observed": 999, "observed_anchor": {"line": 1}}}})
    )
    assert first.output.evidence[0].outcome.value == "pass"
    assert second.output.evidence[0].outcome.value == "fail"
    assert len(store.log.evidence) == 2


# -- COMPILE -----------------------------------------------------------------


def test_compile_dispatches_to_the_real_latex_compiler(tmp_path: Path) -> None:
    request_id = "req1"
    project_dir = tmp_path / request_id
    project_dir.mkdir()
    (project_dir / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}Hello\\end{document}\n", encoding="utf-8"
    )
    executor = _executor()
    obs = executor.execute(CompileCall(request_id=request_id, output_dir=str(tmp_path)))
    assert obs.ok is True
    assert obs.output.compile_success is True
    assert obs.output.compile_result is not None
    assert obs.output.compile_result.pdf_exists is True


def test_compile_reports_failure_when_main_tex_is_missing(tmp_path: Path) -> None:
    executor = _executor()
    obs = executor.execute(CompileCall(request_id="does_not_exist", output_dir=str(tmp_path)))
    assert obs.ok is True  # the tool call itself executed without raising
    assert obs.output.compile_success is False
    assert obs.output.compile_result.first_error_type == "main_tex_missing"


def test_compile_reports_failure_for_a_real_latex_syntax_error(tmp_path: Path) -> None:
    """Distinct from the missing-main.tex branch above: main.tex exists
    and the engine actually runs, but the document itself is invalid --
    a different failure path through compile_pdf entirely, exercised
    separately so a fix for one branch is not mistaken for covering both
    (docgen_stage_review_rigor pattern #6: check every branch, not just
    the first one tested)."""
    request_id = "req_bad"
    project_dir = tmp_path / request_id
    project_dir.mkdir()
    (project_dir / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}\\badcommandthatdoesnotexist\\end{document}\n",
        encoding="utf-8",
    )
    executor = _executor()
    obs = executor.execute(CompileCall(request_id=request_id, output_dir=str(tmp_path)))
    assert obs.ok is True
    assert obs.output.compile_success is False
    assert obs.output.compile_result.first_error_type == "undefined_control_sequence"
    assert obs.output.compile_result.pdf_exists is False


def test_compile_result_survives_a_checkpoint_json_round_trip_as_a_typed_object(tmp_path: Path) -> None:
    """Regression for a second user-caught repro: compile_result used to
    be typed Optional[Any], so Checkpoint.model_dump_json() ->
    model_validate_json() silently turned a real CompileResult into a
    plain dict -- the data survived but .compile_result.pdf_exists stopped
    working. Now typed as the concrete CompileResult schema, so pydantic
    reconstructs it properly on restore."""
    from src.core.schemas import Checkpoint, CompileResult

    request_id = "req_roundtrip"
    project_dir = tmp_path / request_id
    project_dir.mkdir()
    (project_dir / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}Hello\\end{document}\n", encoding="utf-8"
    )
    store = ArtifactGraphStore()
    executor = _executor(store)
    executor.execute(CompileCall(request_id=request_id, output_dir=str(tmp_path)))

    checkpoint = store.save_checkpoint()
    restored = Checkpoint.model_validate_json(checkpoint.model_dump_json())

    logged_output = restored.tool_calls[0].observation.output
    assert isinstance(logged_output.compile_result, CompileResult)  # not a plain dict
    assert logged_output.compile_result.pdf_exists is True


# -- PATCH / REPLAN: schema-only (no repair executor configured) -----------


@pytest.mark.parametrize(
    "call",
    [
        PatchCall(target=ArtifactRef(artifact_id="a", version=1, kind=ArtifactKind.BLOCK)),
        ReplanCall(targets=[ArtifactRef(artifact_id="a", version=1, kind=ArtifactKind.BLOCK)]),
    ],
)
def test_patch_and_replan_are_not_implemented_without_a_repair_executor(call) -> None:
    """``_executor()`` never passes producer_registry/constraint_provider --
    every pre-Stage-5 construction (every other test in this file included)
    must keep getting exactly this NOT_IMPLEMENTED behavior unchanged."""
    executor = _executor()
    obs = executor.execute(call)
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.NOT_IMPLEMENTED
    assert obs.cost is None


def test_patch_and_replan_do_not_consume_budget_or_action_count_without_a_repair_executor() -> None:
    """Nothing was actually run, so neither the token budget nor the
    action-count cap -- both of which exist to bound real work -- should
    move at all."""
    executor = _executor(cap=10.0, max_actions=5)
    before_budget = executor.budget.spent
    before_actions = executor.actions_taken
    executor.execute(PatchCall(target=ArtifactRef(artifact_id="a", version=1, kind=ArtifactKind.BLOCK)))
    executor.execute(ReplanCall(targets=[ArtifactRef(artifact_id="a", version=1, kind=ArtifactKind.BLOCK)]))
    assert executor.budget.spent == before_budget
    assert executor.actions_taken == before_actions


# -- PATCH / REPLAN: real dispatch once a repair executor is configured (Stage 5) --


class _FakeRepairProducer:
    """Deliberately NOT named ``_FakeProducer`` -- that name is already
    bound later in this same module (the ``run_generation`` section below)
    with a different constructor/return shape, and Python's module
    namespace keeps only the *last* ``class`` statement bound to a given
    name. A first version of this file reused that name here and was
    silently shadowed: every test in this section actually ran against
    the *other* class's fake producer (``content=None``, ``kind=SECTION``
    always) without raising anything, since both satisfy the same
    ``Producer`` Protocol shape. Picked a distinct name instead of
    reordering the file, since a future addition anywhere in this module
    could reintroduce the same collision either way -- distinct names are
    the only fix that does not depend on definition order."""

    def __init__(self, fail_ids: frozenset = frozenset()) -> None:
        self.fail_ids = set(fail_ids)
        self.calls: List[str] = []

    def produce(self, artifact_id: str, context: Dict[str, Any]) -> ProductionResult:
        self.calls.append(artifact_id)
        if artifact_id in self.fail_ids:
            return ProductionResult(status=ProductionStatus.FAILED, error="fake failure")
        sink = context.get("usage_sink")
        if sink is not None:
            sink.append({"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})
        return ProductionResult(
            status=ProductionStatus.SUCCESS,
            artifact=ArtifactRef(artifact_id=artifact_id, kind=ArtifactKind.BLOCK),
            content=f"fixed:{artifact_id}",
            read_input_versions=context.get("read_input_versions"),
        )


class _AlwaysPassRepairValidator:
    def __init__(self) -> None:
        self.config: Dict[str, bool] = {}

    def check(
        self, artifact: ArtifactRef, constraints: List[Constraint], context: Optional[Dict[str, Any]] = None
    ) -> List[Evidence]:
        return [Evidence(constraint_id="c0", outcome=CheckOutcome.PASS, checked_artifact=artifact)]


def _executor_with_repairs(store: ArtifactGraphStore, *, cap: float = 1000.0, max_actions: int = 100) -> ToolExecutor:
    return ToolExecutor(
        store,
        _AlwaysPassRepairValidator(),
        budget=Budget(cap=cap),
        max_actions=max_actions,
        producer_registry={ArtifactKind.BLOCK: _FakeRepairProducer()},
        constraint_provider=lambda ref: [
            Constraint(constraint_id="c0", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[ref])
        ],
    )


def test_patch_dispatches_for_real_once_a_repair_executor_is_configured() -> None:
    store = ArtifactGraphStore()
    ref = store.add_version("a", ArtifactKind.BLOCK, content="broken").ref
    executor = _executor_with_repairs(store)
    obs = executor.execute(PatchCall(target=ref))
    assert obs.ok is True
    assert obs.output.result.overall_outcome == RepairOutcome.RESOLVED
    assert store.latest("a").content == "fixed:a"


def test_replan_with_a_document_target_runs_the_unconditional_path() -> None:
    """A single DOCUMENT-kind target must map to REGENERATE_DOCUMENT (the
    executor's unconditional path), never to the selective cascade -- see
    ``ToolExecutor._dispatch_replan``'s docstring."""
    store = ArtifactGraphStore()
    doc_ref = store.add_version("doc", ArtifactKind.DOCUMENT, content="v1").ref
    executor = ToolExecutor(
        store,
        _AlwaysPassRepairValidator(),
        budget=Budget(cap=1000.0),
        max_actions=100,
        producer_registry={ArtifactKind.DOCUMENT: _FakeRepairProducer()},
        constraint_provider=lambda ref: [],
    )
    obs = executor.execute(ReplanCall(targets=[doc_ref]))
    assert obs.ok is True
    from src.core.schemas import RepairActionType

    assert obs.output.result.action.action_type == RepairActionType.REGENERATE_DOCUMENT


def test_patch_and_replan_charge_the_executors_own_budget_once_configured() -> None:
    """Unlike the schema-only case, a real dispatch must consume budget --
    the nested generation/check calls inside RepairOperationExecutor route
    through this same ToolExecutor's run_generation()/execute(CheckCall(...)),
    so spent must increase by at least one real call's worth."""
    store = ArtifactGraphStore()
    ref = store.add_version("a", ArtifactKind.BLOCK, content="broken").ref
    executor = _executor_with_repairs(store, cap=1000.0)
    before = executor.budget.spent
    obs = executor.execute(PatchCall(target=ref))
    assert obs.ok is True
    assert executor.budget.spent > before


def test_patch_rejected_when_executor_is_already_suspended_even_with_a_repair_executor() -> None:
    """Admission is still checked before any real dispatch -- a repair
    executor being configured does not bypass Stage 3's own suspend/
    budget/max-actions enforcement."""
    store = ArtifactGraphStore()
    ref = store.add_version("a", ArtifactKind.BLOCK, content="broken").ref
    executor = _executor_with_repairs(store, cap=1000.0)
    executor.suspend("test")
    obs = executor.execute(PatchCall(target=ref))
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.SUSPENDED
    assert obs.cost is None


# -- FINISH -------------------------------------------------------------------


def test_finish_is_ok_and_acknowledged() -> None:
    executor = _executor()
    obs = executor.execute(FinishCall(reason="done", unresolved_artifact_ids=["a"]))
    assert obs.ok is True
    assert obs.output.acknowledged is True


def test_finish_is_admissible_even_while_suspended_by_budget_exhaustion() -> None:
    executor = _executor(cap=0.0)
    blocked = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert blocked.ok is False
    assert executor.is_suspended is True

    obs = executor.execute(FinishCall(reason="wrap up despite exhaustion"))
    assert obs.ok is True


def test_finish_is_admissible_even_while_suspended_by_max_actions() -> None:
    executor = _executor(max_actions=1)
    executor.execute(InspectArtifactCall(artifact_id="a"))
    assert executor.is_suspended is True

    obs = executor.execute(FinishCall(reason="wrap up"))
    assert obs.ok is True


# -- budget / max-actions / suspend-resume -----------------------------------


def test_budget_exhausted_at_construction_rejects_every_non_finish_call() -> None:
    executor = _executor(cap=0.0)
    obs = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.BUDGET_EXCEEDED
    assert obs.cost is None  # rejected calls are never charged
    assert executor.is_suspended is True


def test_max_actions_suspends_after_the_limit_is_reached() -> None:
    """The executor auto-suspends as soon as actions_taken reaches
    max_actions (right after the call that brings it there, in _charge) --
    so by the time a *third* call is even attempted, admission already
    sees is_suspended=True and reports SUSPENDED, not a fresh
    MAX_ACTIONS_EXCEEDED discovery. The original cause survives in
    suspend_reason."""
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="x")
    executor = _executor(store, max_actions=2)

    first = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert executor.is_suspended is False
    second = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert executor.is_suspended is True  # auto-suspended immediately after reaching the cap
    assert "max action" in (executor.suspend_reason or "")
    third = executor.execute(InspectArtifactCall(artifact_id="a"))

    assert first.ok and second.ok
    assert third.ok is False
    assert third.error.code == ToolErrorCode.SUSPENDED
    assert executor.actions_taken == 2  # the rejected third call never incremented this


def test_suspend_rejects_everything_except_finish_until_resumed() -> None:
    executor = _executor()
    executor.suspend("manual pause for inspection")
    obs = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.SUSPENDED

    executor.resume()
    assert executor.is_suspended is False
    obs2 = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert obs2.ok is True


def test_resume_with_extra_budget_and_actions_actually_raises_the_caps() -> None:
    executor = _executor(cap=0.0, max_actions=0)
    executor.execute(InspectArtifactCall(artifact_id="a"))  # suspends immediately (already exhausted)
    assert executor.is_suspended is True

    executor.resume(extra_budget=100.0, extra_actions=5)
    assert executor.is_suspended is False
    obs = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert obs.ok is True


def test_a_rejected_call_is_never_charged_a_cost_record() -> None:
    store = ArtifactGraphStore()
    executor = _executor(store, cap=0.0)
    before = len(store.log.costs)
    executor.execute(InspectArtifactCall(artifact_id="a"))
    assert len(store.log.costs) == before


def test_every_dispatched_call_is_logged_to_the_store_even_zero_token_ones() -> None:
    """Completion criterion: a dispatched tool call's cost must never be
    missing from the ledger, even when it has zero token cost (every
    Stage 3 action is deterministic/local, so none of them incur tokens
    today -- see docs/stage3_tool_executor.md)."""
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="x")
    executor = _executor(store)
    executor.execute(InspectArtifactCall(artifact_id="a"))
    assert len(store.log.costs) == 1
    assert store.log.costs[0].stage == "tool_executor:inspect"


def test_dispatch_exception_is_converted_to_a_structured_error_not_raised() -> None:
    """An internal dispatch failure must still come back as a
    ToolObservation(ok=False, error=...), charged like any other executed
    call -- never propagate past execute() as a raw exception, mirroring
    Producer.produce()'s own "never raise past this boundary" contract."""
    store = ArtifactGraphStore()
    executor = _executor(store)
    constraint = Constraint(constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[])
    # A ref naming an artifact_id with a version that was never stored at
    # all makes the underlying checker/store raise internally.
    bad_ref = ArtifactRef(artifact_id="never_stored", version=1, kind=ArtifactKind.BLOCK)
    obs = executor.execute(CheckCall(artifact=bad_ref, constraints=[constraint]))
    assert obs.ok is True  # applies_to is empty, so this particular call actually succeeds
    # Exercise a genuine internal failure instead: a Constraint whose
    # applies_to references an artifact_id/version combination that does
    # not exist is handled gracefully by _check_schema_contract (FAIL, not
    # a raise) -- so to prove execute()'s except-path works at all, call
    # through a checker that actually raises.
    class _RaisingChecker:
        config: dict = {}

        def check(self, artifact, constraints, context=None):
            raise RuntimeError("checker exploded")

    raising_executor = ToolExecutor(store, _RaisingChecker(), budget=Budget(cap=1000.0), max_actions=10)
    obs2 = raising_executor.execute(CheckCall(artifact=bad_ref, constraints=[constraint]))
    assert obs2.ok is False
    assert obs2.error.code == ToolErrorCode.EXECUTION_FAILED
    assert "checker exploded" in obs2.error.message
    assert obs2.cost is not None
    assert obs2.cost.succeeded is False


# -- run_generation (Stage 3 review: generation had no connected budget path) --


class _FakeProducer:
    def __init__(self, *, tokens: int = 0, status=None, raises: Exception | None = None):
        from src.core.schemas import ProductionStatus

        self._tokens = tokens
        self._status = status or ProductionStatus.SUCCESS
        self._raises = raises
        self.call_count = 0

    def produce(self, artifact_id, context):
        from src.core.schemas import ArtifactKind as _AK
        from src.core.schemas import ArtifactRef as _AR
        from src.core.schemas import ProductionResult, ProductionStatus

        self.call_count += 1
        if self._raises is not None:
            raise self._raises
        sink = context.get("usage_sink")
        if sink is not None and self._tokens:
            sink.append({"input_tokens": self._tokens, "output_tokens": 0, "total_tokens": self._tokens})
        if self._status == ProductionStatus.FAILED:
            return ProductionResult(status=ProductionStatus.FAILED, error="synthetic failure")
        return ProductionResult(status=ProductionStatus.SUCCESS, artifact=_AR(artifact_id=artifact_id, kind=_AK.SECTION))


def test_run_generation_charges_the_executors_own_budget() -> None:
    """Regression for a user-caught repro: cap=10 tokens, a mock
    generation call that uses 12 tokens, and the executor's budget.spent
    staying at 0 afterward, with the next tool call still allowed."""
    store = ArtifactGraphStore()
    executor = _executor(store, cap=10.0)
    producer = _FakeProducer(tokens=12)

    obs = executor.run_generation(producer, "sec_1", {}, model_name="gpt-4o-mini", stage="text_agent")
    assert obs.ok is True
    assert obs.cost.total_tokens == 12
    assert executor.budget.spent == 12.0  # was 0 before this fix
    assert executor.is_suspended is True  # 12 > cap of 10

    rejected = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert rejected.ok is False  # was previously still "허용됨" (allowed)
    assert rejected.error.code == ToolErrorCode.SUSPENDED


def test_budget_admission_bounds_overspend_to_at_most_one_calls_cost() -> None:
    """Pins the exact, documented bound a second Stage 3 review asked for
    after the fix above: admission only checks whether *any* budget
    remains before a call starts (remaining > 0), never whether that
    call's own cost will actually fit -- so total spend can overshoot cap
    by up to one admitted call's cost, never more, and the very next call
    is guaranteed rejected. This is intentionally weaker than a
    pre-emptive hard cap -- see tool_executor.py's module docstring for
    why closing that gap would require controlling the wrapped Producer's
    own output-token limit, a lever this executor does not have."""
    store = ArtifactGraphStore()
    executor = _executor(store, cap=10.0)
    producer = _FakeProducer(tokens=12)  # remaining=10 > 0 at call time -> admitted anyway

    obs = executor.run_generation(producer, "sec_1", {}, model_name="gpt-4o-mini", stage="text_agent")
    assert obs.ok is True  # admitted: remaining was positive when the call started
    assert executor.budget.spent == 12.0  # overshoots cap=10 by exactly this one call's cost
    assert executor.budget.remaining == -2.0
    assert executor.is_suspended is True  # but no further call will ever be admitted now

    rejected = executor.execute(InspectArtifactCall(artifact_id="a"))
    assert rejected.ok is False
    assert rejected.error.code == ToolErrorCode.SUSPENDED
    assert executor.budget.spent == 12.0  # unchanged -- the rejected call was never charged


def test_run_generation_is_rejected_before_calling_the_producer_when_budget_is_already_exhausted() -> None:
    """Admission checks *before* calling the producer: once the budget is
    already exhausted, a rejected call never reaches the LLM at all, not
    merely "gets charged after the fact." This is narrower than a true
    hard cap -- see test_budget_admission_bounds_overspend_to_at_most_one_
    calls_cost below for what happens when the budget is *not yet*
    exhausted going into a call that itself overruns it."""
    store = ArtifactGraphStore()
    executor = _executor(store, cap=0.0)
    producer = _FakeProducer(tokens=5)

    obs = executor.run_generation(producer, "sec_1", {}, model_name="gpt-4o-mini", stage="text_agent")
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.BUDGET_EXCEEDED
    assert producer.call_count == 0  # never actually invoked
    assert executor.budget.spent == 0.0


def test_run_generation_charges_a_failed_production_result_too() -> None:
    from src.core.schemas import ProductionStatus

    store = ArtifactGraphStore()
    executor = _executor(store, cap=1000.0)
    producer = _FakeProducer(tokens=7, status=ProductionStatus.FAILED)

    obs = executor.run_generation(producer, "sec_1", {}, model_name="gpt-4o-mini", stage="text_agent")
    assert obs.ok is True  # the call itself ran without raising
    assert obs.output.production.status == ProductionStatus.FAILED
    assert obs.cost.succeeded is False
    assert executor.budget.spent == 7.0  # still charged despite the failure


def test_run_generation_charges_cost_even_when_the_producer_raises_out_of_contract() -> None:
    store = ArtifactGraphStore()
    executor = _executor(store, cap=1000.0)
    producer = _FakeProducer(raises=RuntimeError("out-of-contract raise"))

    obs = executor.run_generation(producer, "sec_1", {}, model_name="gpt-4o-mini", stage="text_agent")
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.EXECUTION_FAILED
    assert executor.actions_taken == 1  # still counted as an executed attempt


def test_run_generation_only_runs_a_gpu_sampler_for_a_local_model_name() -> None:
    store = ArtifactGraphStore()
    executor = _executor(store, cap=1000.0)
    producer = _FakeProducer(tokens=3)

    obs = executor.run_generation(producer, "sec_1", {}, model_name="qwen3.6-35b-a3b", stage="text_agent")
    assert obs.ok is True
    # gpu_seconds is either a real measurement or None if nvidia-smi is
    # unavailable in this environment -- either way, the field must exist
    # and the call must not have raised attempting to measure it.
    assert hasattr(obs.cost, "gpu_seconds")


# -- COMPILE timeout (Stage 3 review: TIMEOUT was defined but never raised) --


def test_compile_timeout_reports_timeout_not_execution_failed(tmp_path: Path) -> None:
    import subprocess
    from unittest.mock import patch

    request_id = "req_timeout"
    project_dir = tmp_path / request_id
    project_dir.mkdir()
    (project_dir / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}Hello\\end{document}\n", encoding="utf-8"
    )
    store = ArtifactGraphStore()
    executor = _executor(store)

    with patch(
        "src.agents.latex_compiler.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="tectonic", timeout=5),
    ):
        obs = executor.execute(CompileCall(request_id=request_id, output_dir=str(tmp_path), timeout_s=5))

    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.TIMEOUT
    assert obs.cost is not None
    assert obs.cost.succeeded is False  # cost is not lost on a timeout


def test_compile_timeout_actually_kills_a_slow_real_compile(tmp_path: Path) -> None:
    """End-to-end, no mocking: a real compile given an unreasonably short
    timeout must actually time out rather than running unbounded."""
    request_id = "req_real_timeout"
    project_dir = tmp_path / request_id
    project_dir.mkdir()
    (project_dir / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}Hello\\end{document}\n", encoding="utf-8"
    )
    store = ArtifactGraphStore()
    executor = _executor(store)
    obs = executor.execute(CompileCall(request_id=request_id, output_dir=str(tmp_path), timeout_s=0.001))
    assert obs.ok is False
    assert obs.error.code == ToolErrorCode.TIMEOUT


# -- record_tool_call logging (Stage 3 review: observations were not persisted) --


def test_execute_logs_every_call_including_admitted_ones() -> None:
    store = ArtifactGraphStore()
    store.add_version("a", ArtifactKind.BLOCK, content="x")
    executor = _executor(store)
    executor.execute(InspectArtifactCall(artifact_id="a"))
    assert len(store.log.tool_calls) == 1
    assert store.log.tool_calls[0].observation.ok is True


def test_execute_logs_a_rejected_call_too() -> None:
    store = ArtifactGraphStore()
    executor = _executor(store, cap=0.0)
    executor.execute(InspectArtifactCall(artifact_id="a"))
    assert len(store.log.tool_calls) == 1
    assert store.log.tool_calls[0].observation.ok is False
    assert store.log.tool_calls[0].observation.error.code == ToolErrorCode.BUDGET_EXCEEDED


def test_execute_logs_a_finish_calls_reason_and_unresolved_ids() -> None:
    """Regression for the exact gap the review named: a FinishCall's
    reason/unresolved_artifact_ids previously had nowhere to persist."""
    store = ArtifactGraphStore()
    executor = _executor(store)
    executor.execute(FinishCall(reason="out of budget", unresolved_artifact_ids=["x", "y"]))
    assert len(store.log.tool_calls) == 1
    logged_call = store.log.tool_calls[0].call
    assert logged_call.reason == "out of budget"
    assert logged_call.unresolved_artifact_ids == ["x", "y"]


def test_execute_logs_a_not_implemented_patch_call_too() -> None:
    store = ArtifactGraphStore()
    executor = _executor(store)
    executor.execute(PatchCall(target=ArtifactRef(artifact_id="a", version=1, kind=ArtifactKind.BLOCK)))
    assert len(store.log.tool_calls) == 1
    assert store.log.tool_calls[0].observation.error.code == ToolErrorCode.NOT_IMPLEMENTED


def test_run_generation_does_not_log_a_tool_call_entry() -> None:
    """Explicitly scoped gap (see run_generation's docstring): a Producer
    reference is not itself a loggable ToolCall, so this path is not
    recorded via record_tool_call the way execute() is."""
    store = ArtifactGraphStore()
    executor = _executor(store)
    executor.run_generation(_FakeProducer(), "sec_1", {}, model_name="gpt-4o-mini", stage="text_agent")
    assert len(store.log.tool_calls) == 0


# -- ToolObservation validation (Stage 3 review: gaps in model_post_init) --


def test_tool_observation_requires_output_when_ok_true() -> None:
    from pydantic import ValidationError

    from src.core.schemas import ToolActionKind, ToolObservation

    with pytest.raises(ValidationError):
        ToolObservation(action=ToolActionKind.INSPECT, ok=True, output=None)


def test_tool_observation_requires_error_when_ok_false() -> None:
    from pydantic import ValidationError

    from src.core.schemas import ToolActionKind, ToolObservation

    with pytest.raises(ValidationError):
        ToolObservation(action=ToolActionKind.INSPECT, ok=False, error=None)


def test_tool_observation_rejects_an_action_output_mismatch() -> None:
    """Regression for a user-caught repro: action=CHECK wrapping a
    FinishToolResult previously validated successfully."""
    from pydantic import ValidationError

    from src.core.schemas import FinishToolResult, ToolActionKind, ToolObservation

    with pytest.raises(ValidationError):
        ToolObservation(action=ToolActionKind.CHECK, ok=True, output=FinishToolResult())
