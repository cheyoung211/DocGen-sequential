"""Coverage for src/core/constraint_checks.py (Stage 3 of the "Revision
2026.10.15" plan): BasicConstraintChecker over SCHEMA_CONTRACT/RECOMPUTE,
with CSP_SMT/SYMBOLIC left explicitly unimplemented."""

from __future__ import annotations

import pytest

from src.core.artifact_graph import ArtifactGraphStore
from src.core.constraint_checks import BasicConstraintChecker
from src.core.interfaces import Validator
from src.core.schemas import (
    ArtifactKind,
    ArtifactRef,
    CheckOutcome,
    Constraint,
    ConstraintKind,
    UnknownReason,
)

#: A checked document that actually STATES every observed value the recompute
#: tests below claim, on line 1. A recompute verdict is only about the document
#: if ``observed`` is anchored in it (``observed_anchor``), so these fixtures can
#: no longer use a placeholder document like ``"x"``.
_DOC_STATING_OBSERVED = "Reported values: 0.0, 0.5, 1, 1.0, 2.01, 3.0, 4.0, 6.0, 9.0, 10.0, 10.04, 25.0, 35.5, 999.0, 1009.0, 1020.0."


def _store_with_one_artifact(artifact_id: str = "a") -> tuple[ArtifactGraphStore, ArtifactRef]:
    store = ArtifactGraphStore()
    store.add_version(artifact_id, ArtifactKind.BLOCK, content=_DOC_STATING_OBSERVED)
    return store, store.latest(artifact_id).ref


def test_checker_satisfies_the_validator_protocol() -> None:
    store, _ = _store_with_one_artifact()
    assert isinstance(BasicConstraintChecker(store), Validator)


def test_schema_contract_passes_when_every_applies_to_ref_exists() -> None:
    store = ArtifactGraphStore()
    store.add_version("def_1", ArtifactKind.DEFINITION, content="def")
    store.add_version("thm_1", ArtifactKind.CLAIM, content="thm")
    checker = BasicConstraintChecker(store)
    constraint = Constraint(
        constraint_id="c1",
        kind=ConstraintKind.SCHEMA_CONTRACT,
        description="thm must cite def_1",
        applies_to=[store.latest("def_1").ref],
    )
    evidence = checker.check(store.latest("thm_1").ref, [constraint])
    assert len(evidence) == 1
    assert evidence[0].outcome == CheckOutcome.PASS
    assert evidence[0].constraint_id == "c1"


def test_schema_contract_fails_and_names_every_missing_ref() -> None:
    store, checked = _store_with_one_artifact("thm_1")
    checker = BasicConstraintChecker(store)
    missing_1 = ArtifactRef(artifact_id="ghost_1", version=1, kind=ArtifactKind.DEFINITION)
    missing_2 = ArtifactRef(artifact_id="ghost_2", version=1, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[missing_1, missing_2]
    )
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert "ghost_1" in evidence[0].detail and "ghost_2" in evidence[0].detail


def test_schema_contract_rejects_a_stale_version_number_not_just_missing_id() -> None:
    """A required artifact that exists at v1 but is being asked about at a
    version number that was never actually stored (e.g. a stale pointer to
    a since-superseded ref) must still be reported as missing -- existence
    of the artifact_id alone is not existence of the exact version named."""
    store = ArtifactGraphStore()
    store.add_version("def_1", ArtifactKind.DEFINITION, content="v1")
    store.add_version("thm_1", ArtifactKind.CLAIM, content="thm")
    never_stored_version = ArtifactRef(artifact_id="def_1", version=99, kind=ArtifactKind.DEFINITION)
    checker = BasicConstraintChecker(store)
    constraint = Constraint(
        constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[never_stored_version]
    )
    evidence = checker.check(store.latest("thm_1").ref, [constraint])
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert "def_1@v99" in evidence[0].detail


def test_schema_contract_with_empty_applies_to_is_vacuously_pass() -> None:
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    constraint = Constraint(constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[])
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.PASS


def test_recompute_without_context_is_unknown_not_checked() -> None:
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="sum")
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.UNKNOWN
    assert evidence[0].unknown_reason == UnknownReason.NOT_CHECKED


def test_recompute_matches_within_tolerance() -> None:
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="sum")
    evidence = checker.check(
        checked, [constraint], context={"recompute": {"r1": {"expected": 10.0, "observed": 10.04, "observed_anchor": {"line": 1}, "tolerance": 0.05}}}
    )
    assert evidence[0].outcome == CheckOutcome.PASS


def test_recompute_fails_outside_tolerance() -> None:
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="sum")
    evidence = checker.check(
        checked, [constraint], context={"recompute": {"r1": {"expected": 10.0, "observed": 9.0, "observed_anchor": {"line": 1}}}}
    )
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert "9.0" in evidence[0].detail and "10.0" in evidence[0].detail


@pytest.mark.parametrize("kind", [ConstraintKind.CSP_SMT, ConstraintKind.SYMBOLIC])
def test_csp_smt_and_symbolic_are_unknown_not_representable(kind: ConstraintKind) -> None:
    """No narrow constraint instance needing Z3/SymPy exists yet, and
    neither is a dependency of this project -- see this module's own
    docstring and docs/stage3_tool_executor.md. These two kinds must never
    silently resolve to PASS."""
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    constraint = Constraint(constraint_id="s1", kind=kind, description="x")
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.UNKNOWN
    assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE


def test_set_enabled_rejects_an_unimplemented_kind() -> None:
    """CSP_SMT/SYMBOLIC have no trigger to toggle at all -- they are not
    "disabled", they are "not implemented". Trying to enable one must fail
    loudly, not silently create a trigger that then does nothing."""
    store, _ = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    with pytest.raises(ValueError):
        checker.set_enabled(ConstraintKind.CSP_SMT, True)


def test_config_is_a_read_only_snapshot_not_the_live_trigger_state() -> None:
    """Mirrors adapters.TextAgentValidatorAdapter.config's exact contract:
    mutating the returned dict must not affect what check() actually runs
    next -- only set_enabled() does."""
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    snapshot = checker.config
    snapshot[ConstraintKind.SCHEMA_CONTRACT.value] = False

    constraint = Constraint(constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[])
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.PASS  # still enabled; snapshot mutation had no effect


def test_set_enabled_false_then_check_reports_not_checked() -> None:
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    checker.set_enabled(ConstraintKind.SCHEMA_CONTRACT, False)
    constraint = Constraint(constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[])
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.UNKNOWN
    assert evidence[0].unknown_reason == UnknownReason.NOT_CHECKED


def test_schema_contract_fails_on_kind_mismatch_even_when_id_and_version_resolve() -> None:
    """Regression for a user-caught bug: a constraint requiring kind=TABLE
    at (artifact_id, version) that actually resolves to a stored
    DEFINITION must FAIL, not silently PASS just because something real
    exists at that exact (id, version)."""
    store = ArtifactGraphStore()
    store.add_version("def_1", ArtifactKind.DEFINITION, content="def")
    store.add_version("thm_1", ArtifactKind.CLAIM, content="thm")
    checker = BasicConstraintChecker(store)
    wrong_kind_ref = ArtifactRef(artifact_id="def_1", version=1, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[wrong_kind_ref]
    )
    evidence = checker.check(store.latest("thm_1").ref, [constraint])
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert "table" in evidence[0].detail and "definition" in evidence[0].detail


def test_schema_contract_evidence_carries_applies_to_as_input_versions() -> None:
    """So ArtifactGraphStore.live_evidence can invalidate this verdict if
    one of the referenced artifacts later changes version -- even on a
    PASS, since a PASS depends on those refs staying resolved too."""
    store, checked = _store_with_one_artifact("thm_1")
    store.add_version("def_1", ArtifactKind.DEFINITION, content="def")
    checker = BasicConstraintChecker(store)
    ref = store.latest("def_1").ref
    constraint = Constraint(constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[ref])
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.PASS
    assert evidence[0].input_versions == [ref]
    assert evidence[0].missing_inputs == []


def test_schema_contract_fail_records_missing_refs_as_full_artifactrefs_not_as_a_fabricated_existing_version() -> None:
    """Regression for a second user-caught repro: a not-found ref must go
    on missing_inputs as the full ArtifactRef, never on input_versions as
    if that version genuinely existed -- otherwise ArtifactGraphStore.
    live_evidence treats a "this is missing" FAIL as already invalid
    (nothing named in input_versions actually exists yet to be live), and
    resurrects it the moment the artifact is finally produced -- backwards
    either way."""
    store, checked = _store_with_one_artifact("thm_1")
    checker = BasicConstraintChecker(store)
    missing_1 = ArtifactRef(artifact_id="ghost_1", version=1, kind=ArtifactKind.DEFINITION)
    missing_2 = ArtifactRef(artifact_id="ghost_2", version=1, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[missing_1, missing_2]
    )
    evidence = checker.check(checked, [constraint])
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert evidence[0].missing_inputs == [missing_1, missing_2]
    assert evidence[0].input_versions == []


def test_schema_contract_missing_ref_tracks_the_exact_version_not_just_the_artifact_id() -> None:
    """Regression for a third user-caught repro: the artifact_id already
    exists (at v1), but the constraint requires v2, which does not exist
    yet. missing_inputs must name table@2 specifically -- not just
    "table" -- so ArtifactGraphStore._still_missing checks for table@2's
    own appearance, not merely any version of "table" (which already
    existed before this check even ran)."""
    store = ArtifactGraphStore()
    store.add_version("thm_1", ArtifactKind.CLAIM, content="thm")
    store.add_version("table", ArtifactKind.TABLE, content="v1")  # table@1 already exists
    checker = BasicConstraintChecker(store)
    required_v2 = ArtifactRef(artifact_id="table", version=2, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[required_v2]
    )
    evidence = checker.check(store.latest("thm_1").ref, [constraint])
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert evidence[0].missing_inputs == [required_v2]  # table@2, not just "table"
    assert evidence[0].input_versions == []


def test_schema_contract_wrong_kind_ref_is_tracked_as_input_versions_not_missing() -> None:
    """A ref that resolved to the wrong kind still exists -- it belongs on
    input_versions (so a later version change on it invalidates this
    verdict), not on missing_inputs (which means "does not exist at
    all")."""
    store = ArtifactGraphStore()
    store.add_version("def_1", ArtifactKind.DEFINITION, content="def")
    store.add_version("thm_1", ArtifactKind.CLAIM, content="thm")
    checker = BasicConstraintChecker(store)
    wrong_kind_ref = ArtifactRef(artifact_id="def_1", version=1, kind=ArtifactKind.TABLE)
    constraint = Constraint(
        constraint_id="c1", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[wrong_kind_ref]
    )
    evidence = checker.check(store.latest("thm_1").ref, [constraint])
    assert evidence[0].outcome == CheckOutcome.FAIL
    assert evidence[0].input_versions == [wrong_kind_ref]
    assert evidence[0].missing_inputs == []


def test_direct_comparison_mode_tracks_applies_to_even_without_source_refs_in_context() -> None:
    """Regression for a second user-caught repro: declaring the source
    solely via Constraint.applies_to (the same mechanism SCHEMA_CONTRACT
    uses), with no "source_refs" key in context["recompute"][...] at all,
    previously left input_versions empty -- so a PASS kept reading as live
    evidence forever even after that source changed version."""
    store, checked = _store_with_one_artifact("checked")
    store.add_version("src", ArtifactKind.SOURCE_DATA, content="[1, 2]")
    src_ref = store.latest("src").ref
    checker = BasicConstraintChecker(store)
    constraint = Constraint(
        constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x", applies_to=[src_ref]
    )
    evidence = checker.check(checked, [constraint], context={"recompute": {"r1": {"expected": 3.0, "observed": 3.0, "observed_anchor": {"line": 1}}}})
    assert evidence[0].outcome == CheckOutcome.PASS
    assert evidence[0].input_versions == [src_ref]


def test_direct_comparison_mode_declaring_the_same_missing_source_via_applies_to_and_source_refs_does_not_self_contradict() -> None:
    """Regression for a third user-caught repro: declaring the same
    not-yet-created source via both Constraint.applies_to and
    context["recompute"][...]["source_refs"] previously produced an
    Evidence with that ref on BOTH input_versions (must exist to stay
    live) and missing_inputs (must NOT exist to stay live) -- a
    self-contradiction that could never be live regardless of outcome."""
    store, checked = _store_with_one_artifact("checked")
    missing_source = ArtifactRef(artifact_id="src", version=1, kind=ArtifactKind.SOURCE_DATA)
    checker = BasicConstraintChecker(store)
    constraint = Constraint(
        constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x", applies_to=[missing_source]
    )
    evidence = checker.check(
        checked,
        [constraint],
        context={"recompute": {"r1": {"expected": 3.0, "observed": 3.0, "observed_anchor": {"line": 1}, "source_refs": [missing_source]}}},
    )
    assert evidence[0].outcome == CheckOutcome.PASS  # the comparison itself still runs
    assert evidence[0].input_versions == []  # not on both lists
    assert evidence[0].missing_inputs == [missing_source]


def test_direct_comparison_mode_merges_applies_to_and_source_refs_without_duplicating() -> None:
    store, checked = _store_with_one_artifact("checked")
    store.add_version("src_a", ArtifactKind.SOURCE_DATA, content="[1]")
    store.add_version("src_b", ArtifactKind.SOURCE_DATA, content="[2]")
    ref_a = store.latest("src_a").ref
    ref_b = store.latest("src_b").ref
    checker = BasicConstraintChecker(store)
    constraint = Constraint(
        constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x", applies_to=[ref_a]
    )
    evidence = checker.check(
        checked,
        [constraint],
        context={"recompute": {"r1": {"expected": 3.0, "observed": 3.0, "observed_anchor": {"line": 1}, "source_refs": [ref_a, ref_b]}}},
    )
    assert evidence[0].outcome == CheckOutcome.PASS
    assert evidence[0].input_versions == [ref_a, ref_b]  # ref_a from applies_to, not duplicated


class TestRecomputeFromSource:
    """The second RECOMPUTE mode: actually recomputing `expected` from a
    stored, structured source artifact -- distinct from the pre-existing
    direct-comparison mode, which only compares two caller-supplied
    numbers and was previously (inaccurately) the only thing "RECOMPUTE"
    meant."""

    def _store_with_source(self, content: str = "[10, 20, 5.5]"):
        store = ArtifactGraphStore()
        store.add_version("checked", ArtifactKind.BLOCK, content=_DOC_STATING_OBSERVED)
        store.add_version("data_1", ArtifactKind.SOURCE_DATA, content=content)
        return store, store.latest("checked").ref, store.latest("data_1").ref

    def test_sum_matches_within_tolerance(self) -> None:
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 35.5, "observed_anchor": {"line": 1}, "tolerance": 0.01}}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS
        assert evidence[0].input_versions == [source_ref]
        assert "recomputed via 'sum'" in evidence[0].detail

    def test_sum_mismatch_fails(self) -> None:
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 999.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.FAIL

    def test_unsupported_operation_is_unknown_not_representable(self) -> None:
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "average", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_missing_source_artifact_is_unknown_missing_dependency(self) -> None:
        store, checked, _ = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        ghost_ref = ArtifactRef(artifact_id="ghost", version=1, kind=ArtifactKind.SOURCE_DATA)
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": ghost_ref, "operation": "sum", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.MISSING_DEPENDENCY
        # Regression for a second user-caught repro: a wholly-absent source
        # must go on missing_inputs as the full ref, never on
        # input_versions as a fabricated "existing" version -- see
        # test_constraint_checks.py's top-level test of the same fix for
        # SCHEMA_CONTRACT.
        assert evidence[0].missing_inputs == [ghost_ref]
        assert evidence[0].input_versions == []

    def test_declaring_the_same_missing_source_via_applies_to_and_source_ref_does_not_self_contradict(self) -> None:
        """Regression for a third user-caught repro: declaring the same
        not-yet-created source via BOTH Constraint.applies_to and
        context["recompute"][...]["source_ref"] previously produced an
        Evidence with that ref required to simultaneously exist
        (input_versions, from the unconditional applies_to merge) and not
        exist (missing_inputs, from source_ref's own not-found branch) --
        self-contradictory, so it could never be live no matter what."""
        store, checked, _ = self._store_with_source()
        checker = BasicConstraintChecker(store)
        missing_source = ArtifactRef(artifact_id="ghost", version=1, kind=ArtifactKind.SOURCE_DATA)
        constraint = Constraint(
            constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x", applies_to=[missing_source]
        )
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": missing_source, "operation": "sum", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.MISSING_DEPENDENCY
        assert evidence[0].input_versions == []  # not on both lists
        assert evidence[0].missing_inputs == [missing_source]

    def test_recompute_from_source_also_tracks_constraints_applies_to_refs(self) -> None:
        """The same applies_to-merge fix as the direct-comparison mode:
        a constraint can additionally declare dependencies via applies_to
        (e.g. an unrelated required artifact), and those must still be
        tracked on input_versions alongside source_ref itself."""
        store, checked, source_ref = self._store_with_source()
        store.add_version("extra", ArtifactKind.DEFINITION, content="also depended on")
        extra_ref = store.latest("extra").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x", applies_to=[extra_ref]
        )
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 35.5, "observed_anchor": {"line": 1}, "tolerance": 0.01}}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS
        assert evidence[0].input_versions == [extra_ref, source_ref]

    def test_non_numeric_json_content_is_unknown_not_representable(self) -> None:
        store, checked, source_ref = self._store_with_source(content='{"not": "a list of numbers"}')
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_direct_comparison_mode_still_works_and_carries_declared_source_refs(self) -> None:
        """The original mode (caller supplies `expected` directly) is kept
        for callers who already computed it elsewhere -- now correctly
        understood as comparison, not recomputation, and still able to
        declare provenance via `source_refs` for live-evidence invalidation."""
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked,
            [constraint],
            context={"recompute": {"r1": {"expected": 10.0, "observed": 10.0, "observed_anchor": {"line": 1}, "source_refs": [source_ref]}}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS
        assert evidence[0].input_versions == [source_ref]


class TestRecomputeInputRobustness:
    """Regression: parse failures and non-finite values must resolve to
    UNKNOWN Evidence, never an uncaught exception or a wrongly-classified
    FAIL (comparing NaN/Infinity with <= never raises, it just silently
    picks the wrong branch)."""

    def _store_with_source(self, content: str = "[1, 2, 3]"):
        store = ArtifactGraphStore()
        store.add_version("checked", ArtifactKind.BLOCK, content=_DOC_STATING_OBSERVED)
        store.add_version("data_1", ArtifactKind.SOURCE_DATA, content=content)
        return store, store.latest("checked").ref, store.latest("data_1").ref

    def test_non_numeric_observed_is_unknown_not_a_crash(self) -> None:
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": "not-a-number", "observed_anchor": {"line": 1},
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_non_numeric_tolerance_is_unknown_not_a_crash(self) -> None:
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 6.0, "observed_anchor": {"line": 1}, "tolerance": "oops",
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_non_numeric_expected_in_direct_comparison_mode_is_unknown_not_a_crash(self) -> None:
        store, checked, _ = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"expected": "oops", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_nan_observed_is_unknown_not_misclassified_as_fail(self) -> None:
        store, checked, source_ref = self._store_with_source("[1, 2, 3]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": float("nan"), "observed_anchor": {"line": 1},
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_infinite_expected_in_direct_mode_is_unknown_not_misclassified_as_fail(self) -> None:
        store, checked, _ = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"expected": float("inf"), "observed": float("inf"), "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_nan_in_source_array_is_rejected_at_parse_time(self) -> None:
        store, checked, source_ref = self._store_with_source("[1, NaN, 3]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 4.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_invalid_round_to_is_unknown_not_a_crash(self) -> None:
        store, checked, source_ref = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 6.0, "observed_anchor": {"line": 1}, "round_to": "two",
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_zero_denominator_fraction_observed_is_unknown_not_a_crash(self) -> None:
        # Regression: "1/0" matches the fraction-string pattern, so
        # _coerce_recompute_number reached Fraction("1/0"), which raises
        # ZeroDivisionError -- a type the (ValueError, TypeError) except
        # clauses around every call site did not catch, crashing instead
        # of returning UNKNOWN.
        store, checked, _ = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"observed": "1/0", "observed_anchor": {"line": 1}, "expected": 1.0}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_zero_denominator_fraction_expected_is_unknown_not_a_crash(self) -> None:
        store, checked, _ = self._store_with_source()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"observed": 1.0, "observed_anchor": {"line": 1}, "expected": "1/0"}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE


class TestObservedAnchor:
    """Stage 3 scope fixing (2026-11-09): a recompute PASS/FAIL is a claim
    about the DOCUMENT, so ``observed`` must be tied to a place in the
    checked artifact's content -- ``expected`` being recomputed from the
    source is not enough if ``observed`` is just caller metadata."""

    def _check(self, document, values, source="[10, 20, 5.5]", mode="source"):
        store = ArtifactGraphStore()
        store.add_version("checked", ArtifactKind.BLOCK, content=document)
        store.add_version("data_1", ArtifactKind.SOURCE_DATA, content=source)
        checked, source_ref = store.latest("checked").ref, store.latest("data_1").ref
        base = {"source_ref": source_ref, "operation": "sum"} if mode == "source" else {"expected": 35.5}
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        return BasicConstraintChecker(store).check(
            checked, [constraint], context={"recompute": {"r1": {**base, **values}}}
        )[0]

    def test_metadata_matching_the_source_does_not_pass_a_document_that_says_something_else(self) -> None:
        # The motivating case: source sums to 35.5, metadata claims 35.5,
        # but the DOCUMENT says 99. Verifying metadata against source
        # would PASS; the document is wrong.
        evidence = self._check("The total is 99.", {"observed": 35.5, "observed_anchor": {"line": 1}})
        assert evidence.outcome == CheckOutcome.UNKNOWN
        assert evidence.unknown_reason == UnknownReason.NOT_CHECKED
        assert "withheld" in evidence.detail

    def test_anchored_observed_passes(self) -> None:
        evidence = self._check("The total is 35.5.", {"observed": 35.5, "observed_anchor": {"line": 1}})
        assert evidence.outcome == CheckOutcome.PASS
        assert "anchored at line 1" in evidence.detail

    def test_anchored_wrong_figure_fails(self) -> None:
        evidence = self._check("The total is 99.", {"observed": 99.0, "observed_anchor": {"line": 1}})
        assert evidence.outcome == CheckOutcome.FAIL

    def test_missing_anchor_withholds_even_a_numerically_matching_verdict(self) -> None:
        evidence = self._check("The total is 35.5.", {"observed": 35.5})
        assert evidence.outcome == CheckOutcome.UNKNOWN
        assert evidence.unknown_reason == UnknownReason.NOT_CHECKED

    def test_unanchored_mismatch_is_not_a_fail_either(self) -> None:
        # No claim about the document can be made, in either direction.
        evidence = self._check("The total is 35.5.", {"observed": 99.0})
        assert evidence.outcome == CheckOutcome.UNKNOWN

    def test_wrong_line_is_not_anchored(self) -> None:
        evidence = self._check("intro\nThe total is 35.5.", {"observed": 35.5, "observed_anchor": {"line": 1}})
        assert evidence.outcome == CheckOutcome.UNKNOWN

    def test_correct_second_line_is_anchored(self) -> None:
        evidence = self._check("intro\nThe total is 35.5.", {"observed": 35.5, "observed_anchor": {"line": 2}})
        assert evidence.outcome == CheckOutcome.PASS

    def test_offset_must_match_when_given(self) -> None:
        doc = "The total is 35.5."
        offset = doc.index("35.5")
        ok = self._check(doc, {"observed": 35.5, "observed_anchor": {"line": 1, "offset": offset}})
        bad = self._check(doc, {"observed": 35.5, "observed_anchor": {"line": 1, "offset": offset + 1}})
        assert ok.outcome == CheckOutcome.PASS
        assert bad.outcome == CheckOutcome.UNKNOWN

    @pytest.mark.parametrize("document", ["The total is 135.5.", "The total is 35.5x.", "The total is 1,35.5.", "The total is 35.50.1"])
    def test_a_number_that_is_only_part_of_a_larger_token_is_not_an_anchor(self, document) -> None:
        evidence = self._check(document, {"observed": 35.5, "observed_anchor": {"line": 1}})
        assert evidence.outcome == CheckOutcome.UNKNOWN

    @pytest.mark.parametrize("anchor", [{"line": 0}, {"line": True}, {"line": "1"}, {"offset": 3}, "line 1", {"line": 1, "offset": -1}])
    def test_a_malformed_anchor_is_unknown_not_representable(self, anchor) -> None:
        evidence = self._check("The total is 35.5.", {"observed": 35.5, "observed_anchor": anchor})
        assert evidence.outcome == CheckOutcome.UNKNOWN
        assert evidence.unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_direct_comparison_mode_needs_the_anchor_too(self) -> None:
        anchored = self._check("The total is 35.5.", {"observed": 35.5, "observed_anchor": {"line": 1}}, mode="direct")
        unanchored = self._check("The total is 35.5.", {"observed": 35.5}, mode="direct")
        assert anchored.outcome == CheckOutcome.PASS
        assert unanchored.outcome == CheckOutcome.UNKNOWN

    def test_a_checked_artifact_without_content_cannot_anchor(self) -> None:
        store = ArtifactGraphStore()
        store.add_version("checked", ArtifactKind.BLOCK, content=None)
        store.add_version("data_1", ArtifactKind.SOURCE_DATA, content="[35.5]")
        checked, source_ref = store.latest("checked").ref, store.latest("data_1").ref
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = BasicConstraintChecker(store).check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 35.5, "observed_anchor": {"line": 1}}}},
        )[0]
        assert evidence.outcome == CheckOutcome.UNKNOWN
        assert evidence.unknown_reason == UnknownReason.MISSING_DEPENDENCY

    def test_withheld_verdict_keeps_the_source_dependency_for_later_invalidation(self) -> None:
        evidence = self._check("The total is 99.", {"observed": 35.5, "observed_anchor": {"line": 1}})
        assert [r.artifact_id for r in evidence.input_versions] == ["data_1"]


class TestRecomputeOperationsB2:
    """Fix B checklist item B2: extending the single "sum" recompute
    operation to the plan's own 사칙연산/비율·백분율 table row, plus
    rounding, fraction-string parsing, and absolute/relative tolerance."""

    def _store_with_source(self, content: str):
        store = ArtifactGraphStore()
        store.add_version("checked", ArtifactKind.BLOCK, content=_DOC_STATING_OBSERVED)
        store.add_version("data_1", ArtifactKind.SOURCE_DATA, content=content)
        return store, store.latest("checked").ref, store.latest("data_1").ref

    def test_power_operation_catches_gold_labeling_sample_001(self) -> None:
        # 0.998^999 miscalculated -- exactly the motivating repro.
        correct_observed = 0.998 ** 999
        store, checked, source_ref = self._store_with_source("[0.998, 999]")
        # the document states both the wrong and the correct figure (on line
        # 1), so each claim below is genuinely anchored in it
        store.add_version("checked", ArtifactKind.BLOCK, content=f"Reported values: 0.5, {correct_observed!r}.")
        checked = store.latest("checked").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        wrong_observed = 0.5  # a wrong claimed result
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "power", "observed": wrong_observed, "observed_anchor": {"line": 1}, "tolerance": 0.001,
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.FAIL
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "power", "observed": correct_observed, "observed_anchor": {"line": 1}, "tolerance": 1e-6,
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS

    def test_percentage_change_operation(self) -> None:
        store, checked, source_ref = self._store_with_source("[80, 100]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "percentage_change", "observed": 25.0, "observed_anchor": {"line": 1}, "tolerance": 0.01,
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS

    def test_ratio_operation_requires_exactly_two_values(self) -> None:
        store, checked, source_ref = self._store_with_source("[1, 2, 3]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "ratio", "observed": 0.5, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_ratio_division_by_zero_is_unknown_not_a_crash(self) -> None:
        store, checked, source_ref = self._store_with_source("[5, 0]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "ratio", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_fraction_strings_are_parsed(self) -> None:
        store, checked, source_ref = self._store_with_source('["3/4", "1/4"]')
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 1.0, "observed_anchor": {"line": 1}, "tolerance": 1e-9,
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS

    def test_boolean_json_values_are_rejected_not_silently_coerced(self) -> None:
        store, checked, source_ref = self._store_with_source("[1, true, 2]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 3.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_oversized_source_is_unknown_solver_timeout(self) -> None:
        store, checked, source_ref = self._store_with_source(str(list(range(10_001))))
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 1.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.SOLVER_TIMEOUT

    def test_round_to_applies_before_tolerance_comparison(self) -> None:
        store, checked, source_ref = self._store_with_source("[1.004, 1.004]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        # sum = 2.008; observed claims the rounded-to-2dp value 2.01 --
        # a tight absolute tolerance alone would FAIL without rounding.
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 2.01, "observed_anchor": {"line": 1},
                "tolerance": 0.0, "round_to": 2,
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS

    def test_relative_tolerance_scales_with_expected_value(self) -> None:
        store, checked, source_ref = self._store_with_source("[1000]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        # 1% relative tolerance on expected=1000 -> allows up to 10 off.
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 1009.0, "observed_anchor": {"line": 1},
                "tolerance": 0.01, "tolerance_mode": "relative",
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 1020.0, "observed_anchor": {"line": 1},
                "tolerance": 0.01, "tolerance_mode": "relative",
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.FAIL

    def test_unsupported_tolerance_mode_is_unknown_not_silently_absolute(self) -> None:
        store, checked, source_ref = self._store_with_source("[10]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source_ref, "operation": "sum", "observed": 10.0, "observed_anchor": {"line": 1}, "tolerance_mode": "percent",
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_empty_source_array_is_unknown_not_representable(self) -> None:
        store, checked, source_ref = self._store_with_source("[]")
        checker = BasicConstraintChecker(store)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="x")
        evidence = checker.check(
            checked, [constraint],
            context={"recompute": {"r1": {"source_ref": source_ref, "operation": "sum", "observed": 0.0, "observed_anchor": {"line": 1}}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE


class TestDependencyConstraint:
    """Coverage for ConstraintKind.DEPENDENCY (Fix C, checklist item C4) --
    _check_dependency adapts dependency_verifier's own must_reference/
    must_precede decision logic into this module's Evidence vocabulary."""

    def _store_with_source_and_target(self) -> "tuple[ArtifactGraphStore, ArtifactRef, ArtifactRef]":
        store = ArtifactGraphStore()
        store.add_version("intro", ArtifactKind.SECTION, content="intro content")
        store.add_version("summary", ArtifactKind.SECTION, content="\\Cref{sec:intro} ties back.")
        return store, store.latest("intro").ref, store.latest("summary").ref

    def test_must_reference_passes_on_a_real_citation(self) -> None:
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_reference", "allowed_labels": ["sec:intro"]}}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS
        assert evidence[0].input_versions == [source_ref]

    def test_must_reference_fails_without_a_real_citation(self) -> None:
        store = ArtifactGraphStore()
        store.add_version("intro", ArtifactKind.SECTION, content="intro content")
        store.add_version("summary", ArtifactKind.SECTION, content="the analysis section covers this")
        source_ref = store.latest("intro").ref
        target_ref = store.latest("summary").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_reference", "allowed_labels": ["sec:intro"]}}},
        )
        assert evidence[0].outcome == CheckOutcome.FAIL

    def test_must_precede_passes_on_an_increasing_order_hint(self) -> None:
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_precede", "order_hint": [0, 3]}}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS

    def test_must_precede_fails_on_a_non_increasing_order_hint(self) -> None:
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_precede", "order_hint": [3, 0]}}},
        )
        assert evidence[0].outcome == CheckOutcome.FAIL

    def test_must_reuse_is_unknown_not_representable_not_passed(self) -> None:
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint], context={"dependency": {"d1": {"relation": "must_reuse"}}}
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_must_be_consistent_with_passes_when_relevant_symbols_supplied_and_restatement_matches(self) -> None:
        # Fix C checklist item C3's second bullet, now that Fix B's B3
        # registry exists.
        store = ArtifactGraphStore()
        store.add_version("definition", ArtifactKind.SECTION, content="We fix $n = 10$ here.")
        store.add_version("worked_examples", ArtifactKind.SECTION, content="Using $n = 10$, we proceed.")
        source_ref = store.latest("definition").ref
        target_ref = store.latest("worked_examples").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {
                "relation": "must_be_consistent_with", "relevant_symbols": ["n"],
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.PASS

    def test_must_reuse_fails_on_a_mismatched_restated_value(self) -> None:
        store = ArtifactGraphStore()
        store.add_version("definition", ArtifactKind.SECTION, content="The coefficient is $k = 25$.")
        store.add_version("worked_examples", ArtifactKind.SECTION, content="Using $k = 10$, we compute.")
        source_ref = store.latest("definition").ref
        target_ref = store.latest("worked_examples").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_reuse", "relevant_symbols": ["k"]}}},
        )
        assert evidence[0].outcome == CheckOutcome.FAIL

    def test_must_reuse_does_not_pass_from_a_matching_restated_value_alone(self) -> None:
        store = ArtifactGraphStore()
        store.add_version("definition", ArtifactKind.SECTION, content="The coefficient is $k = 25$.")
        store.add_version("worked_examples", ArtifactKind.SECTION, content="Using $k = 25$, we compute.")
        source_ref = store.latest("definition").ref
        target_ref = store.latest("worked_examples").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_reuse", "relevant_symbols": ["k"]}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN

    def test_partial_symbol_resolution_does_not_let_the_dependency_pass(self) -> None:
        store = ArtifactGraphStore()
        store.add_version("definition", ArtifactKind.SECTION, content="$n = 10$")
        store.add_version("worked_examples", ArtifactKind.SECTION, content="Using $n = 10$, nothing about k.")
        source_ref = store.latest("definition").ref
        target_ref = store.latest("worked_examples").ref
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {
                "relation": "must_be_consistent_with", "relevant_symbols": ["n", "k"],
            }}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN

    def test_must_be_consistent_with_is_unknown_without_relevant_symbols_even_when_values_present(self) -> None:
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_be_consistent_with"}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_REPRESENTABLE

    def test_missing_source_is_unknown_missing_dependency(self) -> None:
        store = ArtifactGraphStore()
        store.add_version("summary", ArtifactKind.SECTION, content="\\Cref{sec:intro}")
        target_ref = store.latest("summary").ref
        ghost_ref = ArtifactRef(artifact_id="intro", version=1, kind=ArtifactKind.SECTION)
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[ghost_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_reference", "allowed_labels": ["sec:intro"]}}},
        )
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.MISSING_DEPENDENCY
        assert evidence[0].missing_inputs == [ghost_ref]

    def test_no_context_values_is_unknown_not_checked(self) -> None:
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(target_ref, [constraint], context={})
        assert evidence[0].outcome == CheckOutcome.UNKNOWN
        assert evidence[0].unknown_reason == UnknownReason.NOT_CHECKED

    def test_a_regenerated_source_invalidates_the_prior_evidence(self) -> None:
        # The whole point of putting the source in applies_to: once it
        # moves to a new version, live_evidence() must stop reading the
        # old verdict as current -- no dependency-specific invalidation
        # code needed, this is the store's existing generic mechanism.
        store, source_ref, target_ref = self._store_with_source_and_target()
        checker = BasicConstraintChecker(store)
        constraint = Constraint(
            constraint_id="d1", kind=ConstraintKind.DEPENDENCY, description="x", applies_to=[source_ref]
        )
        evidence = checker.check(
            target_ref, [constraint],
            context={"dependency": {"d1": {"relation": "must_reference", "allowed_labels": ["sec:intro"]}}},
        )[0]
        store.record_evidence(evidence)
        assert len(store.live_evidence("summary")) == 1

        store.add_version("intro", ArtifactKind.SECTION, content="revised intro content")
        assert store.live_evidence("summary") == []


def test_check_answers_every_requested_constraint_not_a_subset() -> None:
    """Validator.check()'s contract (interfaces.py): never silently drop a
    requested constraint. A mixed batch -- one of each kind -- must come
    back with exactly as many Evidence entries, in order."""
    store, checked = _store_with_one_artifact()
    checker = BasicConstraintChecker(store)
    constraints = [
        Constraint(constraint_id="schema", kind=ConstraintKind.SCHEMA_CONTRACT, description="x", applies_to=[]),
        Constraint(constraint_id="recompute", kind=ConstraintKind.RECOMPUTE, description="x"),
        Constraint(constraint_id="csp", kind=ConstraintKind.CSP_SMT, description="x"),
        Constraint(constraint_id="symbolic", kind=ConstraintKind.SYMBOLIC, description="x"),
    ]
    evidence = checker.check(checked, constraints, context={"recompute": {"recompute": {"expected": 1, "observed": 1, "observed_anchor": {"line": 1}}}})
    assert [e.constraint_id for e in evidence] == ["schema", "recompute", "csp", "symbolic"]
