"""B5 pilot: run the REAL pipeline with the math verifier on a small set of
development samples and report what actually happened.

Notion "Revision (Additional verifiers)" B5 ends with "source 변경 후 과거 PASS
무효화와 무관한 artifact 보존을 실제 pilot에서 확인한다", and I2 adds "Fake
기반 테스트만으로 실제 적용 완료를 표시하지 않는다". Everything under ``test/``
drives a scripted LLM; this script is the part that does not. It needs a
reachable model (``--text-model``/``--planner-model``, local Qwen via vLLM or an
API model) and a LaTeX engine; nothing here fakes either.

What one invocation does, per sample and per ARM:

- arm ``verifier``   -- math verification on (the trigger), declarations rendered.
- arm ``no_trigger`` -- ``--disable-math-verifier``: SAME prompt and SAME render,
  no checks. The Stage 0 P4 trigger-only control. (A comparison against a run
  with the pre-B4 prompt needs the pre-B4 commit; this script cannot make it.)

The dependency verifier (Fix C, C4/C5: must_reference/must_precede checks and
citation repair) is set by ``--dependency-verifier`` and applied the SAME way
in both arms (default on), so the arms still differ in the math trigger only;
its summary is recorded per run and per arm (I2 asks the pilot to cover every
error family).

and for each ``verifier`` run, optionally the SOURCE-CHANGE experiment
(``--source-change``) on a COPY of the finished run's sections (the run's own
outputs are never modified): re-verify the final artifacts from scratch, change
a source, and record what became non-live, what stayed live, and what was
re-checked.

Outputs under ``--out-dir``: ``<arm>/<sample_id>/...`` (the normal pipeline
outputs), ``pilot_report.json`` (every number below) and ``pilot_report.md``
(the same, readable, plus a spot-check sheet).

Honest limits, repeated in the report: ``numbers.coverage`` is how many
standalone numeric literals were tied to a declared calculation -- it says
nothing about the arithmetic of the rest. The spot-check sheet exists so a
person can estimate that; the pilot itself does not."""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))
sys.path.append(str(REPO_ROOT / "scripts"))

from src.common.schemas import TextAgentOutput  # noqa: E402
from src.common.state import NodeStatus, NodeType  # noqa: E402
from src.core.dependency_constraint_provider import DependencyConstraintProvider  # noqa: E402
from src.core.dependency_mapping import (  # noqa: E402
    CrossSectionObligation,
    DependencyMappingReport,
    MappingStatus,
)
from src.core.math_declarations import format_rendered_number  # noqa: E402
from src.core.shared_value_registry import find_bare_number_tokens  # noqa: E402
from src.dataset.schemas import DependencyRelation  # noqa: E402

ARMS = ("verifier", "no_trigger")

#: Default development samples: calculation-heavy, with dependency edges (so
#: the source-change experiment has something to act on). Not held-out data.
DEFAULT_SAMPLE_IDS = (
    "fin_econ_corporate_financial_analysis_0001",
    "stats_ml_bias_variance_tradeoff_0024",
)

_DECLARATION_ERROR_CLASSES = (
    # extract mode (accept_indexed_calculations)
    ("extraction_unknown_ref", re.compile(r"unknown number ref|must be a list of number refs|must be one number ref|must be a JSON object")),
    ("extraction_result_is_operand", re.compile(r"cannot also be one of its operands")),
    ("extraction_operand_form", re.compile(r"which the checker cannot anchor")),
    ("unsupported_operation", re.compile(r"unsupported operation")),
    ("operand_never_placed", re.compile(r"operand \d+ is never placed")),
    ("result_never_placed", re.compile(r"result is never placed")),
    ("result_not_standalone", re.compile(r"standalone numeric literal")),
    ("undeclared_placeholder", re.compile(r"was not declared in math_claims")),
    ("operand_index_out_of_range", re.compile(r"names operand \d+, but the claim")),
    ("leftover_marker", re.compile(r"marker remains")),
    ("duplicate_claim_id", re.compile(r"duplicate claim_id")),
    ("arity_or_operand_count", re.compile(r"operand|arity|at least one")),
)


def classify_declaration_error(message: str) -> str:
    for name, pattern in _DECLARATION_ERROR_CLASSES:
        if pattern.search(message):
            return name
    return "other"


# ---------------------------------------------------------------------------
# reading a finished run
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _final_blocks_files(sections_dir: Path) -> List[Path]:
    """``<section>.blocks.json`` only. TextAgent also keeps
    ``<section>.pre_repair_<N>.blocks.json`` (the content a repair replaced);
    counting those would count every repaired claim again."""
    if not sections_dir.is_dir():
        return []
    return [p for p in sorted(sections_dir.glob("*.blocks.json")) if ".pre_repair_" not in p.name]


def _claim_anchor_offsets(block) -> set:
    offsets = set()
    for claim in block.math_claims:
        offsets.update(anchor.offset for anchor in claim.result_anchors)
        for anchors in claim.operand_anchors:
            offsets.update(anchor.offset for anchor in anchors)
    return offsets


def uncovered_literal_lines(block) -> List[str]:
    """The text line of every standalone number in ``block`` that no declared
    calculation accounts for (what a person would spot-check)."""
    covered = _claim_anchor_offsets(block)
    lines = block.content.split("\n")
    out: List[str] = []
    for token in find_bare_number_tokens(block.content):
        if token.start in covered:
            continue
        line = lines[token.line - 1].strip() if 0 < token.line <= len(lines) else ""
        out.append(line[:240])
    return out


#: a raw Markdown emphasis marker, counted in the final .tex independently of
#: the Fix A detector (whose own residual check runs on the same rules)
_RAW_EMPHASIS_MARKER = re.compile(r"\*\*|__")


def analyze_markdown(sections_dir: Path) -> Dict[str, Any]:
    """Fix A (Markdown emphasis) in one run -- I2: the pilot records all
    three error families. From the run's own provenance: every check/convert
    pass TextAgent made while generating (``phase="generation"``), the
    composer's pre-assembly residual check (``assembler_*`` phases), and the
    attempts rejected for an ambiguous span (code ``markdown_emphasis`` in a
    ``failed_attempt`` record). Then, independently of the detector, every
    raw ``**``/``__`` left in the final section ``.tex`` files, with a few
    lines of context for a person to classify -- some are legitimate math
    (``x^{**}``), so this is an upper bound on leaks, not a count of them."""
    out: Dict[str, Any] = {
        "generation_passes": 0, "generation_blocks_with_matches": 0, "generation_safe_matches": 0,
        "generation_ambiguous_matches": 0, "generation_blocks_converted": 0, "generation_rejections": 0,
        "assembler_passes": 0, "assembler_residual_matches": 0,
        "final_tex_files": 0, "final_tex_raw_markers": 0, "final_tex_marker_lines": [],
        "transform_latency_s": 0.0,
    }
    if not sections_dir.is_dir():
        return out
    for path in sorted(sections_dir.glob("*.markdown_emphasis_conversion_*.json")):
        record = _read_json(path)
        if record is None:
            continue
        found = int(record.get("safe_match_count") or 0) + int(record.get("ambiguous_match_count") or 0)
        out["transform_latency_s"] += float(record.get("transform_latency_s") or 0.0)
        if record.get("phase") == "generation":
            out["generation_passes"] += 1
            out["generation_blocks_with_matches"] += 1 if found else 0
            out["generation_safe_matches"] += int(record.get("safe_match_count") or 0)
            out["generation_ambiguous_matches"] += int(record.get("ambiguous_match_count") or 0)
            out["generation_blocks_converted"] += 1 if record.get("converted_content") is not None else 0
        elif str(record.get("phase", "")).startswith("assembler_"):
            out["assembler_passes"] += 1
            out["assembler_residual_matches"] += found
    for path in sorted(sections_dir.glob("*.failed_attempt_*.json")):
        record = _read_json(path) or {}
        out["generation_rejections"] += len(re.findall(r":markdown_emphasis\]", str(record.get("error_message", ""))))
    for path in sorted(sections_dir.glob("*.tex")):
        if path.name.endswith(".draft.tex") or ".pre_repair_" in path.name:
            continue
        out["final_tex_files"] += 1
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            markers = len(_RAW_EMPHASIS_MARKER.findall(line))
            if markers:
                out["final_tex_raw_markers"] += markers
                if len(out["final_tex_marker_lines"]) < 5:
                    out["final_tex_marker_lines"].append(f"{path.name}:{number}: {line.strip()[:160]}")
    return out


def analyze_run(project_dir: Path) -> Dict[str, Any]:
    """Everything measurable from one finished run's directory, without
    re-running anything."""
    project_dir = Path(project_dir)
    run_result = _read_json(project_dir / "run_result.json") or {}
    sections_dir = project_dir / "sections"

    declaration: Dict[str, Any] = {
        "sections": 0, "unreadable_sections": 0, "blocks": 0, "blocks_with_claims": 0, "claims": 0,
        "claims_by_operation": {}, "shared_value_declarations": {"define": 0, "use": 0},
        "render_passes": 0, "render_accepted": 0, "render_rejected": 0, "render_rejection_reasons": {},
        "render_transform_latency_s": 0.0,
        # generation fallback (2026-11-26): blocks whose declarations were dropped
        "blocks_with_dropped_claims": 0, "claims_dropped": 0,
        # claim-level repairs (2026-11-26): proposals accepted / refused by patch_claim
        "claim_repair_accepted": 0, "claim_repair_refused": 0,
        # extract mode (2026-11-27): one record per block per extraction attempt
        "extraction_passes": 0, "extraction_passes_clean": 0, "extraction_rejected_claims": 0,
        "extraction_rejection_reasons": {}, "blocks_extraction_failed": 0, "blocks_extracted": 0,
        # extract-mode math repair (2026-11-27, decision (a)): re-declaration only -- older runs
        "claim_redeclare_accepted": 0, "claim_redeclare_refused": 0, "claim_redeclare_text_error_confirmed": 0,
        # extract-mode math repair (2026-12-02): independent recheck, outcome -> count
        # (misread, text_error_fixed, not_a_calculation, sign_in_words, disagreement, refused)
        "claim_recheck_outcomes": {},
        # a math repair that changed the text. Since 2026-12-02 only a recheck
        # whose two readings agree (text_error_fixed) may do it; every other
        # change is the pilot-f problem and must stay 0.
        "math_repairs_changing_text": 0,
        "math_repairs_changing_text_unconfirmed": 0,
    }
    operations: Counter = Counter()
    reasons: Counter = Counter()
    extraction_reasons: Counter = Counter()
    literals_total = literals_covered = 0

    digit_runs = anchored_numbers = 0
    for path in _final_blocks_files(sections_dir):
        try:
            output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 -- an unreadable file is counted, not fatal
            declaration["unreadable_sections"] += 1
            continue
        declaration["sections"] += 1
        for block in output.blocks:
            declaration["blocks"] += 1
            if block.math_claims:
                declaration["blocks_with_claims"] += 1
            extraction = (block.metadata or {}).get("math_extraction")
            if isinstance(extraction, dict):
                declaration["blocks_extracted"] += 1
                if extraction.get("status") == "failed":
                    declaration["blocks_extraction_failed"] += 1
            dropped = (block.metadata or {}).get("math_claims_dropped")
            if dropped:
                declaration["blocks_with_dropped_claims"] += 1
                declaration["claims_dropped"] += len(dropped.get("claims") or [])
            for claim in block.math_claims:
                declaration["claims"] += 1
                operations[claim.operation] += 1
            for value in block.shared_values:
                declaration["shared_value_declarations"][value.role] += 1
            tokens = find_bare_number_tokens(block.content)
            covered = _claim_anchor_offsets(block)
            literals_total += len(tokens)
            literals_covered += sum(1 for t in tokens if t.start in covered)
            digit_runs += len(re.findall(r"\d+(?:\.\d+)?", block.content))
            anchored_numbers += len(covered)
    declaration["claims_by_operation"] = dict(operations)

    for path in sorted(sections_dir.glob("*.math_declaration_pass_*.json")) if sections_dir.is_dir() else []:
        record = _read_json(path)
        if record is None:
            continue
        phase = record.get("phase")
        if phase == "generation_claims_dropped":
            continue  # counted from the final blocks above; not a render attempt
        if phase == "claim_repair":
            declaration["claim_repair_accepted" if record.get("rendered") else "claim_repair_refused"] += 1
            if record.get("rendered") and record.get("rendered_content") != record.get("original_content"):
                declaration["math_repairs_changing_text"] += 1
            continue
        if phase == "claim_recheck":
            message = str(((record.get("errors") or [{}])[0]).get("message", ""))
            outcome = message[1:message.index("]")] if message.startswith("[") and "]" in message else "unknown"
            declaration["claim_recheck_outcomes"][outcome] = declaration["claim_recheck_outcomes"].get(outcome, 0) + 1
            if record.get("rendered_content") not in (None, record.get("original_content")):
                declaration["math_repairs_changing_text"] += 1
                if outcome != "text_error_fixed":
                    declaration["math_repairs_changing_text_unconfirmed"] += 1
            continue
        if phase == "claim_redeclare":
            if record.get("rendered"):
                declaration["claim_redeclare_accepted"] += 1
                if record.get("rendered_content") != record.get("original_content"):
                    declaration["math_repairs_changing_text"] += 1
            elif any(str(e.get("message", "")).startswith("[text_error_confirmed]") for e in record.get("errors", [])):
                declaration["claim_redeclare_text_error_confirmed"] += 1
            else:
                declaration["claim_redeclare_refused"] += 1
            continue
        if phase == "extraction":
            declaration["extraction_passes"] += 1
            if record.get("rendered"):
                declaration["extraction_passes_clean"] += 1
            for error in record.get("errors", []):
                if error.get("claim_id"):
                    declaration["extraction_rejected_claims"] += 1
                extraction_reasons[classify_declaration_error(str(error.get("message", "")))] += 1
            continue
        declaration["render_passes"] += 1
        declaration["render_transform_latency_s"] += float(record.get("transform_latency_s") or 0.0)
        if record.get("rendered"):
            declaration["render_accepted"] += 1
        else:
            declaration["render_rejected"] += 1
            for error in record.get("errors", []):
                reasons[classify_declaration_error(str(error.get("message", "")))] += 1
    declaration["render_rejection_reasons"] = dict(reasons)
    declaration["extraction_rejection_reasons"] = dict(extraction_reasons)

    metadata = run_result.get("additional_verifier_metadata") or {}
    verification = metadata.get("math_verification_summary")
    dependency = metadata.get("dependency_verification_summary")
    token_usage = run_result.get("token_usage") or {}
    return {
        "project_dir": str(project_dir),
        "status": run_result.get("status"),
        "compile_success": run_result.get("compile_success"),
        "error_message": run_result.get("error_message"),
        "elapsed_s": run_result.get("elapsed_time"),
        "generation_attempts": run_result.get("total_generation_attempts"),
        "llm_calls": token_usage.get("call_count"),
        "total_tokens": token_usage.get("total_tokens"),
        "declaration": declaration,
        "markdown": analyze_markdown(sections_dir),
        "numbers": {
            # numbers the verifier can tie to a role (both ends confirmed); a number
            # followed by an operator ("12 + 15") is deliberately not one of them
            "standalone_literals": literals_total,
            "covered_by_a_declared_calculation": literals_covered,
            "coverage": (literals_covered / literals_total) if literals_total else None,
            # the crude outer bound: every digit run in the final text (years, section
            # numbers, operands in expressions ...), vs. the numbers placed by declarations
            "digit_runs": digit_runs,
            "declared_numbers_placed": anchored_numbers,
            "declared_share_of_digit_runs": (anchored_numbers / digit_runs) if digit_runs else None,
        },
        "verification": verification,
        "unresolved_kinds": dict(Counter(u["kind"] for u in (verification or {}).get("unresolved", []))),
        "math_verifier_enabled": metadata.get("math_verifier_enabled"),
        # Fix C / C4-C5 (I2: the pilot records every family it ran)
        "dependency_verification": dependency,
        "dependency_unresolved_kinds": dict(Counter(u["kind"] for u in (dependency or {}).get("unresolved", []))),
        "dependency_verifier_enabled": metadata.get("dependency_verifier_enabled"),
        "text_agent_prompt_hash": metadata.get("text_agent_prompt_hash"),
        "code_commit": metadata.get("code_commit"),
        # I1: which mode decided checking/repair, and the controller's episodes
        "execution_mode": metadata.get("execution_mode"),
        "controller_policy": metadata.get("controller_policy"),
        "controller": _controller_totals(metadata.get("controller_episodes") or []),
    }


def _controller_totals(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    actions: Counter = Counter()
    llm: Counter = Counter()
    for episode in episodes:
        actions.update(episode.get("actions") or {})
        llm.update(episode.get("llm_decision_counts") or {})
    return {
        "episodes": len(episodes),
        "steps": sum(int(e.get("steps") or 0) for e in episodes),
        "actions": dict(actions),
        "finish_reasons": [e.get("finish_reason") for e in episodes],
        "stop_reasons": [e.get("stop_reason") for e in episodes],
        "registered_checks": sum(int(e.get("registered_checks") or 0) for e in episodes[-1:]),
        "checks_with_live_verdict": sum(int(e.get("checks_with_live_verdict") or 0) for e in episodes[-1:]),
        "llm_decisions": dict(llm),
    }


def spot_check_sheet(project_dir: Path, *, k: int = 12, seed: int = 0) -> Dict[str, Any]:
    """For a person: every declared claim with its verdict, and a seeded
    sample of lines that carry numbers nobody declared. The sample is how the
    miss rate (wrong arithmetic the verifier never saw) gets estimated."""
    project_dir = Path(project_dir)
    sections_dir = project_dir / "sections"
    verdicts: Dict[str, str] = {}
    report = _read_json(project_dir / "math_verification.json") or {}
    for item in report.get("evidence", []):
        verdicts[item.get("constraint_id", "")] = item.get("outcome", "?")

    claims: List[Dict[str, Any]] = []
    uncovered: List[Dict[str, str]] = []
    for path in _final_blocks_files(sections_dir):
        try:
            output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        section = path.name[: -len(".blocks.json")]
        for block in output.blocks:
            for claim in block.math_claims:
                cid = f"math::{block.block_id}::{block.block_id}::{claim.claim_id}"
                claims.append({
                    "section": section, "block": block.block_id, "claim": claim.claim_id,
                    "operation": claim.operation, "operands": claim.operands, "result": claim.result,
                    "verdict": verdicts.get(cid, "not recorded"),
                })
            for line in uncovered_literal_lines(block):
                uncovered.append({"section": section, "block": str(block.block_id), "line": line})
    random.Random(seed).shuffle(uncovered)
    return {"claims": claims, "uncovered_total": len(uncovered), "uncovered_sample": uncovered[:k]}


# ---------------------------------------------------------------------------
# the source-change experiment (on a copy of a finished run)
# ---------------------------------------------------------------------------


def _drafted_sections(graph) -> List[str]:
    return [
        node.id for node in graph.nodes.values()
        if node.type in (NodeType.SECTION, NodeType.SUBSECTION) and node.status == NodeStatus.DRAFTED
    ]


def _sync_in_dependency_order(runtime, graph) -> List[str]:
    """Mirror every drafted section, sources before the sections that
    recorded having read them (a read edge is only drawn to a source that is
    already in the store)."""
    pending = _drafted_sections(graph)
    done: List[str] = []
    while pending:
        progressed = False
        for node_id in list(pending):
            recorded = [
                str(entry.get("depends_on"))
                for entry in (graph.nodes[node_id].spec.get("dependency_versions_used") or [])
            ]
            if all(source not in pending or source == node_id for source in recorded):
                runtime.sync_section(node_id, new_section_version=True)
                pending.remove(node_id)
                done.append(node_id)
                progressed = True
        if not progressed:  # a cycle cannot happen after the pipeline's own check; do not loop forever
            for node_id in pending:
                runtime.sync_section(node_id, new_section_version=True)
                done.append(node_id)
            break
    return done


def _readers_of(graph, source_id: str) -> List[str]:
    return [
        node.id for node in graph.nodes.values()
        if any(str(entry.get("depends_on")) == source_id for entry in (node.spec.get("dependency_versions_used") or []))
    ]


def _state(runtime, artifact_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for artifact_id in artifact_ids:
        stored = runtime.store.latest(artifact_id)
        out[artifact_id] = {
            "version": stored.ref.version if stored else None,
            "live": sorted(
                (e.constraint_id, e.outcome.value, e.checked_artifact.version)
                for e in runtime.store.live_evidence(artifact_id)
            ),
        }
    return out


def _check_calls(runtime, artifact_ids: Iterable[str]) -> int:
    wanted = set(artifact_ids)
    return sum(
        1 for entry in runtime.store.log.tool_calls
        if getattr(entry.call, "artifact", None) is not None and entry.call.artifact.artifact_id in wanted
    )


def _all_artifact_ids(runtime, graph) -> List[str]:
    return sorted(set(_drafted_sections(graph)) | set(runtime._block_section))  # noqa: SLF001 -- same repo, read-only


def _write_output(path: Path, output: TextAgentOutput) -> None:
    path.write_text(output.model_dump_json(indent=2), encoding="utf-8")


def _natural_pair(runtime, graph, sections_dir: Path) -> Tuple[Optional[Tuple[CrossSectionObligation, str]], List[Dict[str, Any]]]:
    """A (obligation, symbol) the model's own ``shared_values`` declarations
    produced that the experiment can actually use: the target holds a live
    PASS (the experiment measures whether an old PASS is invalidated -- an
    UNKNOWN has nothing to invalidate) and the source states the symbol as
    an editable ``symbol = number``. The second value lists the declared
    pairs that were skipped and why, so a fallback to injection is visible.

    The first real pilot (2026-11-26) picked a pair whose verdict was
    UNKNOWN and whose source value could not be edited, and the whole
    experiment ended "not exercised" instead of falling back to injection."""
    declared, _ = runtime._declared_shared_value_obligations()  # noqa: SLF001
    skipped: List[Dict[str, Any]] = []
    for obligation in declared:
        target = obligation.matched_target_section_id or ""
        cid = f"{obligation.dependency_id}::{obligation.target_section_id}"
        live = [e for e in runtime.store.live_evidence(target) if e.constraint_id == cid]
        symbols = runtime.resolver(obligation).get("relevant_symbols") or []
        if not any(e.outcome.value == "pass" for e in live):
            skipped.append({"obligation": cid, "reason": "no live PASS on the target",
                            "live": sorted(e.outcome.value for e in live)})
            continue
        for symbol in symbols:
            if _bump_declared_value(runtime, graph, sections_dir, obligation, symbol, dry_run=True) is not None:
                return (obligation, symbol), skipped
        skipped.append({"obligation": cid, "reason": "no editable 'symbol = number' in the source",
                        "symbols": list(symbols)})
    return None, skipped


def _bump_declared_value(
    runtime, graph, sections_dir: Path, obligation, symbol: str, *, dry_run: bool = False
) -> Optional[Dict[str, Any]]:
    """Change the number a source block states for ``symbol`` (value + 1),
    in the copied blocks.json. Returns what was changed, or ``None`` if no
    editable restatement exists. ``dry_run`` only reports what would change."""
    source_id = obligation.matched_source_section_id
    path = sections_dir / f"{source_id}.blocks.json"
    output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
    pattern = re.compile(rf"({re.escape(symbol)}\s*=\s*)(-?\d+(?:\.\d+)?)")
    for block in output.blocks:
        if not any(v.symbol == symbol and v.role == "define" for v in block.shared_values):
            continue
        anchors = _claim_anchor_offsets(block)
        for match in pattern.finditer(block.content):
            if any(match.start(2) <= offset < match.end(2) for offset in anchors):
                continue  # a rendered, anchored number: do not hand-edit it
            old = float(match.group(2))
            new = format_rendered_number(old + 1.0)
            if dry_run:
                return {"block": block.block_id, "symbol": symbol, "old": old, "new": float(new)}
            block.content = block.content[: match.start(2)] + new + block.content[match.end(2):]
            _write_output(path, output)
            return {"block": block.block_id, "symbol": symbol, "old": old, "new": float(new)}
    return None


def _inject_pair(runtime, graph, sections_dir: Path, symbol: str = "Kpilot") -> Optional[Tuple[CrossSectionObligation, str]]:
    """No pair came out of the model's own declarations: add one PAIR OF
    SENTENCES to the copy so the invalidation machinery has a real verdict to
    invalidate, on the real section structure. Marked ``injected`` in the
    report -- it is not a natural failure, and it says nothing about the
    model."""
    from src.common.schemas import DeclaredSharedValue  # local: only the injected path needs it

    drafted = _drafted_sections(graph)

    def _has_paragraph(section_id: str) -> bool:
        path = sections_dir / f"{section_id}.blocks.json"
        output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        return any(block.type.value == "paragraph" for block in output.blocks)

    # Every (source, target) read edge, then any ordered pair as a fallback;
    # take the first whose BOTH ends have a paragraph to carry the sentence.
    # The first real pilot (2026-11-26) only tried the first edge, whose
    # target had no paragraph, so the experiment did not run at all.
    candidates: List[Tuple[str, str]] = []
    for target in drafted:
        for entry in graph.nodes[target].spec.get("dependency_versions_used") or []:
            source = str(entry.get("depends_on"))
            if source in drafted and source != target and (source, target) not in candidates:
                candidates.append((source, target))
    candidates += [(a, b) for i, a in enumerate(drafted) for b in drafted[i + 1:] if (a, b) not in candidates]
    edge = next((pair for pair in candidates if _has_paragraph(pair[0]) and _has_paragraph(pair[1])), None)
    if edge is None:
        return None
    source_id, target_id = edge

    def _append(section_id: str, role: str, sentence: str) -> None:
        path = sections_dir / f"{section_id}.blocks.json"
        output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        block = next(b for b in reversed(output.blocks) if b.type.value == "paragraph")
        block.content = block.content + "\n\n" + sentence
        block.shared_values = list(block.shared_values) + [DeclaredSharedValue(symbol=symbol, role=role)]
        _write_output(path, output)

    # both ends were checked above, so neither write can leave the other half-done
    _append(source_id, "define", f"For this check let ${symbol} = 10$ hold.")
    _append(target_id, "use", f"Here ${symbol} = 10$ is used again.")
    obligation = CrossSectionObligation(
        dependency_id="pilot_injected", relation=DependencyRelation.MUST_BE_CONSISTENT_WITH,
        description="injected by run_math_pilot.py", source_section_id=source_id, target_section_id=target_id,
        status=MappingStatus.MATCHED, matched_source_section_id=source_id, matched_target_section_id=target_id,
    )
    report = runtime.dependency_report
    if report is None:
        report = DependencyMappingReport(
            section_mappings=[], component_mappings=[], cross_section_obligations=[], component_dependency_obligations=[],
        )
        runtime.dependency_report = report
        runtime.dependency_provider = DependencyConstraintProvider(
            report, runtime.store, extra_context_resolver=runtime.resolver
        )
    report.cross_section_obligations.append(obligation)
    runtime.sync_section(source_id, new_section_version=True)
    runtime.sync_section(target_id, new_section_version=True)
    return obligation, symbol


def run_source_change_experiment(pipeline, *, repair: bool = False, inject: str = "auto") -> Dict[str, Any]:
    """See the module docstring. ``inject``: ``"auto"`` (only if the model
    declared no usable shared value), ``"always"``, ``"never"``."""
    last = getattr(pipeline, "last_run", None)
    if not last or last.get("math_runtime") is None:
        return {"exercised": False, "reason": "no math runtime from the last run (verifier disabled or setup failed)"}

    from run_full_pipeline import EventLogger  # noqa: WPS433 -- heavy module, imported lazily

    request_id = last["request_id"]
    project_dir = Path(last["project_dir"])
    exp_root = project_dir / "source_change_experiment"
    shutil.rmtree(exp_root, ignore_errors=True)
    sections_dir = exp_root / request_id / "sections"
    shutil.copytree(project_dir / "sections", sections_dir)

    graph = copy.deepcopy(last["graph"])
    usage: List[dict] = []
    runtime = pipeline._build_math_runtime(  # noqa: SLF001
        request_id, graph, last["benchmark_item"],
        event_logger=EventLogger(run_id=f"{request_id}/source_change"), token_usage_records=usage,
        output_dir=str(exp_root),
    )
    if runtime is None:
        return {"exercised": False, "reason": "could not rebuild a math runtime over the copied sections"}

    _sync_in_dependency_order(runtime, graph)
    baseline = runtime.finalize(repair=False)
    original = last["math_runtime"].summary()
    reproduced = {
        key: getattr(baseline, key) == getattr(original, key)
        for key in ("claims_declared", "claims_pass", "claims_fail", "claims_unknown",
                    "shared_value_pass", "shared_value_fail", "shared_value_unknown")
    }

    pair, natural_skipped = (None, []) if inject == "always" else _natural_pair(runtime, graph, sections_dir)
    injected = False
    if pair is None and inject != "never":
        pair = _inject_pair(runtime, graph, sections_dir)
        injected = pair is not None
        if pair is not None:
            runtime.finalize(repair=False)
    if pair is None:
        return {
            "exercised": False, "reason": "no shared-value pair to act on (none declared by the model, injection off or impossible)",
            "baseline_reproduces_the_run": reproduced, "natural_pairs_skipped": natural_skipped,
        }
    obligation, symbol = pair
    source_id = obligation.matched_source_section_id
    target_id = obligation.matched_target_section_id or obligation.target_section_id
    key = f"{obligation.dependency_id}::{obligation.target_section_id}"

    artifacts = _all_artifact_ids(runtime, graph)
    readers = set(_readers_of(graph, source_id)) | {target_id}
    unrelated_sections = [s for s in _drafted_sections(graph) if s != source_id and s not in readers]
    unrelated_ids = [a for a in artifacts if a in unrelated_sections or runtime._block_section.get(a) in unrelated_sections]  # noqa: SLF001

    before = _state(runtime, artifacts)
    calls_before_unrelated = _check_calls(runtime, unrelated_ids)
    calls_before_total = len(runtime.store.log.tool_calls)
    target_before = [v for v in before[target_id]["live"] if v[0] == key]

    change = _bump_declared_value(runtime, graph, sections_dir, obligation, symbol)
    if change is None:
        return {"exercised": False, "reason": f"no editable restatement of {symbol!r} in the source", "injected": injected,
                "natural_pairs_skipped": natural_skipped}
    runtime.sync_section(source_id, new_section_version=True)

    after_change = _state(runtime, artifacts)
    target_after_change = [v for v in after_change[target_id]["live"] if v[0] == key]
    llm_before = len(usage)
    evidence_before = len(runtime.store.evidence_history(target_id))
    final = runtime.finalize(repair=repair)
    after_final = _state(runtime, artifacts)
    # The summary cannot say what the re-check found: with repair=False a
    # stale-then-rechecked target is reported as latest_version_unverified
    # and the FAIL lives only in the evidence log (B5 doc section 3). Read it
    # from there, or the experiment's main claim -- the changed value was
    # detected -- is not measured at all.
    rechecks = [
        e for e in runtime.store.evidence_history(target_id)[evidence_before:]
        if e.constraint_id == key
    ]

    return {
        "exercised": True,
        "injected": injected,
        "source": source_id, "target": target_id, "obligation": key, "symbol": symbol, "change": change,
        "baseline_reproduces_the_run": reproduced,
        "natural_pairs_skipped": natural_skipped,
        "invalidation": {
            "target_live_verdicts_before": len(target_before),
            "target_live_verdicts_after_the_source_changed": len(target_after_change),
            "old_pass_invalidated": bool(target_before) and not target_after_change,
            "vacuous": not target_before,
        },
        "unrelated": {
            "sections": unrelated_sections,
            "artifacts": len(unrelated_ids),
            "versions_preserved": all(before[a]["version"] == after_final[a]["version"] for a in unrelated_ids),
            "live_verdicts_preserved_through_the_change": all(before[a]["live"] == after_change[a]["live"] for a in unrelated_ids),
            "live_verdicts_preserved_through_reverification": all(before[a]["live"] == after_final[a]["live"] for a in unrelated_ids),
            "check_calls_added": _check_calls(runtime, unrelated_ids) - calls_before_unrelated,
            "vacuous": not unrelated_ids,
        },
        "reverification": {
            "repair": repair,
            "check_calls_added_total": len(runtime.store.log.tool_calls) - calls_before_total,
            "llm_calls": len(usage) - llm_before,
            "verified_after": final.verified,
            "obligation_rechecks": [
                {"outcome": e.outcome.value, "checked_version": e.checked_artifact.version, "detail": (e.detail or "")[:300]}
                for e in rechecks
            ],
            "mismatch_detected": any(e.outcome.value == "fail" for e in rechecks),
            "shared_value": {"pass": final.shared_value_pass, "fail": final.shared_value_fail, "unknown": final.shared_value_unknown},
            "unresolved_kinds": dict(Counter(u.kind for u in final.unresolved)),
            "out_of_scope_kinds": dict(Counter(u.kind for u in final.out_of_scope)),
            "status": final.status,
        },
    }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def load_items(dataset: Path, ids: Sequence[str]) -> List[Dict[str, Any]]:
    wanted = list(ids)
    with open(dataset, "r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    by_id = {row.get("sample_id"): row for row in rows}
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise SystemExit(f"sample id(s) not in {dataset}: {missing}")
    return [by_id[i] for i in wanted]


def run_one(pipeline, item: Dict[str, Any], *, arm: str, iterations: int) -> Dict[str, Any]:
    """Run one sample in one arm; never raises (a crash is a result)."""
    from run_full_pipeline import build_user_query
    from src.dataset.schemas import BenchmarkItem

    sample_id = item.get("sample_id", "sample")
    request_id = f"{sample_id}/{arm}"
    try:
        benchmark_item = BenchmarkItem.model_validate(item)
    except Exception:  # noqa: BLE001
        benchmark_item = None
    started = time.perf_counter()
    crashed: Optional[str] = None
    try:
        pipeline.run(
            user_query=build_user_query(item), request_id=request_id, iterations=iterations,
            benchmark_item=benchmark_item,
        )
    except Exception as exc:  # noqa: BLE001
        crashed = f"{type(exc).__name__}: {exc}"
    record = analyze_run(pipeline.output_base / request_id)
    record.update({"sample_id": sample_id, "arm": arm, "request_id": request_id,
                   "wall_clock_s": time.perf_counter() - started, "crashed": crashed})
    return record


def summarize_arms(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for arm in sorted({r["arm"] for r in records}):
        runs = [r for r in records if r["arm"] == arm]
        decl = [r["declaration"] for r in runs]
        verification = [r["verification"] for r in runs if r.get("verification")]

        def total(key: str) -> int:
            return sum(d.get(key, 0) for d in decl)

        def vtotal(key: str) -> int:
            return sum(v.get(key, 0) for v in verification)

        literals = sum(r["numbers"]["standalone_literals"] for r in runs)
        covered = sum(r["numbers"]["covered_by_a_declared_calculation"] for r in runs)
        reasons: Counter = Counter()
        extraction_reasons: Counter = Counter()
        for d in decl:
            reasons.update(d["render_rejection_reasons"])
            extraction_reasons.update(d.get("extraction_rejection_reasons", {}))
        passes = total("render_passes")
        summary[arm] = {
            "runs": len(runs),
            "completed": sum(1 for r in runs if r.get("crashed") is None and r.get("status") == "success"),
            "crashed": [r["request_id"] for r in runs if r.get("crashed")],
            "compile_success": sum(1 for r in runs if r.get("compile_success")),
            "blocks": total("blocks"), "blocks_with_claims": total("blocks_with_claims"), "claims": total("claims"),
            "declaration_rate": (total("blocks_with_claims") / total("blocks")) if total("blocks") else None,
            "render_passes": passes, "render_rejected": total("render_rejected"),
            "render_rejection_rate": (total("render_rejected") / passes) if passes else None,
            "render_rejection_reasons": dict(reasons),
            "blocks_with_dropped_claims": total("blocks_with_dropped_claims"),
            "claims_dropped": total("claims_dropped"),
            "claim_repair_accepted": total("claim_repair_accepted"),
            "claim_repair_refused": total("claim_repair_refused"),
            "claim_redeclare_accepted": total("claim_redeclare_accepted"),
            "claim_redeclare_refused": total("claim_redeclare_refused"),
            "claim_redeclare_text_error_confirmed": total("claim_redeclare_text_error_confirmed"),
            "math_repairs_changing_text": total("math_repairs_changing_text"),
            "math_repairs_changing_text_unconfirmed": total("math_repairs_changing_text_unconfirmed"),
            "claim_recheck_outcomes": dict(sum(
                (Counter(r.get("declaration", {}).get("claim_recheck_outcomes", {})) for r in runs), Counter()
            )),
            "extraction_passes": total("extraction_passes"),
            "extraction_passes_clean": total("extraction_passes_clean"),
            "extraction_rejected_claims": total("extraction_rejected_claims"),
            "extraction_rejection_reasons": dict(extraction_reasons),
            "blocks_extracted": total("blocks_extracted"),
            "blocks_extraction_failed": total("blocks_extraction_failed"),
            "standalone_literals": literals, "covered_literals": covered,
            "coverage": (covered / literals) if literals else None,
            "digit_runs": sum(r["numbers"]["digit_runs"] for r in runs),
            "declared_numbers_placed": sum(r["numbers"]["declared_numbers_placed"] for r in runs),
            "llm_calls": sum(r.get("llm_calls") or 0 for r in runs),
            "total_tokens": sum(r.get("total_tokens") or 0 for r in runs),
            "generation_attempts": sum(r.get("generation_attempts") or 0 for r in runs),
            "elapsed_s": sum(r.get("elapsed_s") or 0.0 for r in runs),
            "verification": {
                key: vtotal(key) for key in (
                    "claims_declared", "claims_pass", "claims_fail", "claims_unknown",
                    "shared_value_obligations_checked", "shared_value_obligations_without_declarations",
                    "shared_value_pass", "shared_value_fail", "shared_value_unknown",
                    "repairs_attempted", "repairs_succeeded", "repairs_applied", "repairs_routed_upstream",
                    "checks_executed", "blocks_with_dropped_claims", "claims_dropped", "blocks_extraction_failed",
                )
            } if verification else None,
            "verified_runs": sum(1 for v in verification if v.get("verified")),
            # Fix A (I2): same in both arms -- it is part of generation, not a trigger
            "markdown": {
                key: sum((r.get("markdown") or {}).get(key, 0) for r in runs) for key in (
                    "generation_passes", "generation_blocks_with_matches", "generation_safe_matches",
                    "generation_ambiguous_matches", "generation_blocks_converted", "generation_rejections",
                    "assembler_passes", "assembler_residual_matches", "final_tex_files", "final_tex_raw_markers",
                )
            },
            "controller": {
                "runs_in_controller_mode": sum(1 for r in runs if r.get("execution_mode") == "controller"),
                "episodes": sum((r.get("controller") or {}).get("episodes", 0) for r in runs),
                "steps": sum((r.get("controller") or {}).get("steps", 0) for r in runs),
                "actions": dict(sum((Counter((r.get("controller") or {}).get("actions") or {}) for r in runs), Counter())),
                "finish_reasons": dict(Counter(
                    reason for r in runs for reason in (r.get("controller") or {}).get("finish_reasons", [])
                )),
                "llm_decisions": dict(sum(
                    (Counter((r.get("controller") or {}).get("llm_decisions") or {}) for r in runs), Counter()
                )),
                "registered_checks": sum((r.get("controller") or {}).get("registered_checks", 0) for r in runs),
                "checks_with_live_verdict": sum(
                    (r.get("controller") or {}).get("checks_with_live_verdict", 0) for r in runs
                ),
            },
            "markdown_final_tex_marker_lines": [
                f"{r['request_id']}: {line}" for r in runs for line in (r.get("markdown") or {}).get("final_tex_marker_lines", [])
            ][:10],
            "dependency": {
                key: sum((r.get("dependency_verification") or {}).get(key, 0) for r in runs) for key in (
                    "obligations_total", "unmapped_obligations", "reference_obligations", "reference_pass",
                    "reference_fail", "reference_unknown", "order_obligations", "order_pass", "order_fail",
                    "order_unknown", "repairs_attempted", "repairs_succeeded", "repairs_applied", "checks_executed",
                )
            } if any(r.get("dependency_verification") for r in runs) else None,
        }
    if {"verifier", "no_trigger"} <= set(summary):
        a, b = summary["verifier"], summary["no_trigger"]
        summary["verifier_minus_no_trigger"] = {
            "llm_calls": a["llm_calls"] - b["llm_calls"],
            "total_tokens": a["total_tokens"] - b["total_tokens"],
            "generation_attempts": a["generation_attempts"] - b["generation_attempts"],
            "elapsed_s": a["elapsed_s"] - b["elapsed_s"],
            "note": (
                "same prompt and render in both arms, and the same dependency-verifier setting; only the math "
                "trigger differs; sampling noise is NOT controlled (one run per cell)."
            ),
        }
    return summary


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# B5 pilot report", "",
        f"- models: planner `{report['config']['planner_model']}`, text `{report['config']['text_model']}`",
        f"- samples: {', '.join(report['config']['sample_ids'])}",
        f"- text-agent prompt hash: `{report['config'].get('text_agent_prompt_hash')}`; code commit: `{report['config'].get('code_commit')}`",
        "- one run per (sample, arm): differences between arms include sampling noise.", "",
        "## Arms", "", "```json", json.dumps(report["arms"], indent=2, ensure_ascii=False), "```", "",
    ]
    if report.get("source_change"):
        lines += ["## Source-change experiment", "", "```json",
                  json.dumps(report["source_change"], indent=2, ensure_ascii=False), "```", ""]
    lines += ["## Spot-check sheet (for a person)", "",
              "`coverage` only says how many numbers were tied to a declared calculation; the arithmetic of the",
              "rest was NOT checked. Read the sampled lines below and count the wrong ones.", ""]
    for sheet in report.get("spot_check", []):
        lines.append(f"### {sheet['request_id']}")
        lines.append("")
        lines.append(f"declared claims ({len(sheet['claims'])}):")
        for claim in sheet["claims"]:
            lines.append(f"- `{claim['section']}/{claim['block']}` {claim['operation']}({claim['operands']}) = {claim['result']} -> **{claim['verdict']}**")
        lines.append("")
        lines.append(f"undeclared-number lines: {sheet['uncovered_total']} total, sample:")
        for row in sheet["uncovered_sample"]:
            lines.append(f"- `{row['section']}/{row['block']}`: {row['line']}")
        lines.append("")
    return "\n".join(lines)


def run_pilot(
    *, make_pipeline: Callable[[str], Any], items: Sequence[Dict[str, Any]], out_dir: Path, arms: Sequence[str],
    iterations: int, source_change: bool, repair_in_experiment: bool, inject: str, config: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    experiments: List[Dict[str, Any]] = []
    sheets: List[Dict[str, Any]] = []
    for item in items:
        for arm in arms:
            pipeline = make_pipeline(arm)
            record = run_one(pipeline, item, arm=arm, iterations=iterations)
            records.append(record)
            config.setdefault("text_agent_prompt_hash", record.get("text_agent_prompt_hash"))
            config.setdefault("code_commit", record.get("code_commit"))
            if arm == "verifier":
                sheet = spot_check_sheet(Path(record["project_dir"]))
                sheet["request_id"] = record["request_id"]
                sheets.append(sheet)
                if source_change and record.get("crashed") is None:
                    try:
                        experiment = run_source_change_experiment(pipeline, repair=repair_in_experiment, inject=inject)
                    except Exception as exc:  # noqa: BLE001
                        experiment = {"exercised": False, "reason": f"experiment crashed: {type(exc).__name__}: {exc}"}
                    experiment["request_id"] = record["request_id"]
                    experiments.append(experiment)
    report = {
        "config": config, "runs": records, "arms": summarize_arms(records),
        "source_change": experiments, "spot_check": sheets,
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "pilot_report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    from run_full_pipeline import DocGenPipeline  # heavy module (model clients, image generators): import lazily
    from llm_client import DEFAULT_MODEL

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default=str(REPO_ROOT / "data/benchmark/dev_debug.jsonl"))
    parser.add_argument("--ids", nargs="+", default=list(DEFAULT_SAMPLE_IDS))
    parser.add_argument("--planner-model", default=DEFAULT_MODEL)
    parser.add_argument("--text-model", default=DEFAULT_MODEL)
    parser.add_argument("--integrator-model", default=DEFAULT_MODEL)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / f"math_pilot_{time.strftime('%m%d%H%M')}"))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-math-repair-rounds", type=int, default=2)
    parser.add_argument("--math-time-budget-s", type=float, default=None)
    parser.add_argument("--source-change", action="store_true", help="run the source-change experiment on each verifier run")
    parser.add_argument("--experiment-repair", action="store_true",
                        help="let the experiment's re-verification REPAIR (extra model calls); default is report-only")
    parser.add_argument("--inject", choices=("auto", "always", "never"), default="auto")
    parser.add_argument(
        "--dependency-verifier", choices=("on", "off"), default="on",
        help="Fix C must_reference/must_precede checks + citation repair, applied identically in BOTH arms "
             "(the arms still differ only in the math trigger). 'off' reproduces the B5-only setting.",
    )
    parser.add_argument(
        "--calc-declaration-mode", choices=("extract", "inline"), default="extract",
        help="extract (default): the writer writes plain text, a separate call declares the calculations; "
             "inline: the writer declares them with placeholders (the B5/2026-11-26 pilots).",
    )
    parser.add_argument(
        "--execution-mode", choices=("legacy", "controller"), default="controller",
        help="controller (default): a LangGraph controller episode decides checking/repair (I1); legacy: the "
             "runtime's fixed loops decide. Same in both arms.",
    )
    parser.add_argument(
        "--controller-policy", choices=("rule", "llm"), default="rule",
        help="controller mode: 'rule' takes the first candidate action; 'llm' lets the text model pick one "
             "of the same candidates.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)

    def make_pipeline(arm: str):
        return DocGenPipeline(
            planner_model=args.planner_model, text_model=args.text_model, image_model="none",
            integrator_model=args.integrator_model, output_dir=str(out_dir / arm), seed=args.seed,
            math_verification_enabled=(arm == "verifier"),
            max_math_repair_rounds=args.max_math_repair_rounds, math_time_budget_s=args.math_time_budget_s,
            dependency_verification_enabled=(args.dependency_verifier == "on"),
            calc_declaration_mode=args.calc_declaration_mode,
            execution_mode=args.execution_mode,
            controller_policy=args.controller_policy,
        )

    config = {
        "planner_model": args.planner_model, "text_model": args.text_model, "sample_ids": list(args.ids),
        "arms": list(args.arms), "iterations": args.iterations, "seed": args.seed,
        "max_math_repair_rounds": args.max_math_repair_rounds, "math_time_budget_s": args.math_time_budget_s,
        "dependency_verifier": args.dependency_verifier,
        "calc_declaration_mode": args.calc_declaration_mode,
        "execution_mode": args.execution_mode,
        "controller_policy": args.controller_policy,
    }
    items = load_items(Path(args.dataset), args.ids)
    report = run_pilot(
        make_pipeline=make_pipeline, items=items, out_dir=out_dir, arms=args.arms, iterations=args.iterations,
        source_change=args.source_change, repair_in_experiment=args.experiment_repair, inject=args.inject, config=config,
    )
    print(f"\nPilot report: {out_dir / 'pilot_report.md'}")
    print(json.dumps(report["arms"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
