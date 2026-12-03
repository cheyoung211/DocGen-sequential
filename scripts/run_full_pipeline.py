import argparse
import hashlib
import json
import re
import subprocess
import time
import sys
import traceback
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional
from datetime import datetime

from tqdm import tqdm

# Ensure pathing for local modules
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

from src.common.state import DocumentGraph, NodeStatus, NodeType, DocumentNode
from src.common.schemas import PlannerInput, TemplateSpec
from src.common.word_budget import count_prose_words
from src.agents.planner import (
    DEFAULT_ENABLED_PLANNER_VALIDATORS,
    PLANNER_LEGACY_OUTPUT_FORMAT_PROMPT,
    PLANNER_NO_IMAGES_PROMPT,
    PLANNER_REQUIRED_SECTIONS_PROMPT,
    PLANNER_STRATEGY_PROMPT,
    PLANNER_WORD_BUDGET_PROMPT,
    PlannerAgent,
)
from src.agents.text_agent import DEFAULT_ENABLED_VALIDATORS, SYSTEM_PROMPT, TextAgent
from src.agents.image_agent import ImageAgent
from src.agents.latex_assembler import DEFAULT_ENABLED_ASSEMBLER_VALIDATORS, LatexAssembler, find_literal_markdown_structure
from src.agents.latex_compiler import LatexCompiler
from src.core.controller_mode import ControllerModeRunner
from src.core.dependency_mapping import build_dependency_mapping_report
from src.core.math_runtime import DependencyVerificationSummary, MathVerificationRuntime, MathVerificationSummary
from src.dataset.schemas import BenchmarkItem
from src.evaluation.compile_log_parser import classify_recovery_action, extract_error_locations
from src.evaluation.event_logger import AttemptTracker, EventLogger
from src.evaluation.metrics.contract_satisfaction import evaluate_contract
from src.evaluation.schemas import (
    AdditionalVerifierRunMetadata,
    RecoveryAction,
    RunResult,
    Stage,
    TokenUsage,
)
from llm_client import DEFAULT_MODEL, LLMClient
from src.helpers.image_generator_sdxl import SDXLGenerator
from src.helpers.image_generator_flux import FluxGenerator

def get_client(clients, model_name, seed=None):
    if model_name not in clients:
        clients[model_name] = LLMClient(model_name=model_name, seed=seed)
    return clients[model_name]

def build_user_query(item: Dict[str, Any]) -> str:
    # New-schema benchmark items (data/benchmark/benchmark_v1.jsonl) already carry
    # a single self-contained instruction; use it directly instead of the
    # legacy WikiHow-schema title/overview/instruction assembly below.
    natural_language_instruction = item.get("natural_language_instruction")
    if natural_language_instruction:
        return natural_language_instruction

    input_data = item.get("input", {})
    title = input_data.get("title", "")
    overview = input_data.get("overview", "")
    instruction = item.get("instruction", "")
    return "\n\n".join([
        f"Title: {title}",
        f"Overview: {overview}",
        f"Instruction: {instruction}",
    ])

@lru_cache(maxsize=1)
def _current_code_commit() -> Optional[str]:
    """Best-effort git HEAD SHA for ``AdditionalVerifierRunMetadata.code_commit``.

    Cached per-process -- a batch run over many benchmark items shouldn't
    shell out to git once per sample for a value that cannot change
    mid-run. Never raises: returns None if git or the repo itself is
    unavailable, since a pipeline run must not fail over a provenance
    field.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


@lru_cache(maxsize=1)
def _git_is_dirty() -> Optional[bool]:
    """Whether the working tree has uncommitted changes, for
    ``AdditionalVerifierRunMetadata.git_dirty`` -- ``code_commit`` alone
    is misleading when this is true, since it only names what was
    committed, not what is actually on disk (e.g. mid-iteration on a
    prompt edit that was never committed). Cached per-process for the
    same reason as ``_current_code_commit``; ``None`` (not ``False``)
    when git itself is unavailable, so "known clean" and "unknown" stay
    distinguishable.
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return bool(result.stdout.strip())
    except Exception:
        return None


@lru_cache(maxsize=1)
def _text_agent_prompt_hash(calc_declaration_mode: str = "inline") -> str:
    """Short content hash of the live ``TextAgent.SYSTEM_PROMPT`` string,
    for ``AdditionalVerifierRunMetadata.text_agent_prompt_hash``.
    Independent of git state entirely -- identifies the prompt actually
    in effect for this run even when ``_git_is_dirty()`` is True (or
    unknown), which ``code_commit`` alone cannot.
    """
    if calc_declaration_mode == "extract":
        # the writer prompt of this mode, plus the extractor's own prompt
        # template (its per-call text depends on the blocks, like the writer's)
        # and the claim recheck's prompts (2026-12-03: added with the G4
        # refreeze -- the recheck, dddabc6, is an LLM call of this mode too)
        from src.agents import text_agent

        template = text_agent.TextAgent._calc_extraction_prompt([], {})
        material = "\n\x00".join([
            text_agent.EXTRACT_MODE_SYSTEM_PROMPT,
            text_agent.CALC_EXTRACTION_SYSTEM_PROMPT,
            template,
            text_agent.CALC_RECHECK_SYSTEM_PROMPT,
            text_agent.CALC_RECHECK_GUIDE,
        ])
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def _planner_prompt_hash() -> str:
    """Short content hash of PlannerAgent's own prompt templates, for
    ``AdditionalVerifierRunMetadata.planner_prompt_hash``. Unlike
    TextAgent, the planner has no single ``SYSTEM_PROMPT`` constant --
    ``generate_plan`` concatenates ``PLANNER_STRATEGY_PROMPT`` with up to
    three conditional pieces (``PLANNER_NO_IMAGES_PROMPT``/
    ``PLANNER_REQUIRED_SECTIONS_PROMPT``/``PLANNER_LEGACY_OUTPUT_FORMAT_
    PROMPT``) depending on per-call flags (``allow_figures``,
    ``required_sections``). This hashes the fixed source templates
    themselves (identifies the planner's prompt *code* version), not one
    specific call's instantiation -- the same scope TextAgent's own hash
    has, since ``_build_prompt_from_node``'s per-call user prompt isn't
    hashed either.
    """
    combined = (
        PLANNER_STRATEGY_PROMPT
        + PLANNER_NO_IMAGES_PROMPT
        + PLANNER_REQUIRED_SECTIONS_PROMPT
        + PLANNER_LEGACY_OUTPUT_FORMAT_PROMPT
        + PLANNER_WORD_BUDGET_PROMPT
    )
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


def _word_budget_report(project_dir: Path) -> Optional[Dict[str, Any]]:
    """Per-section length budget vs. what was actually drafted, for
    ``AdditionalVerifierRunMetadata.word_budget_report``.

    Read entirely from files the run has already written: ``plan.json``
    (the Planner's normalized ``target_words`` and its ``word_budget``
    record) and each drafted section's final ``<id>.blocks.json``. So it
    also works on a failed run, for the sections that got drafted. Words are
    counted with the same ``count_prose_words`` TextAgent uses for the
    remaining budget on a partial regeneration. Returns None when the plan
    has no budget (no target_length, or no plan.json yet). Never raises: a
    reporting field must not change a run's outcome.
    """
    try:
        plan_path = project_dir / "plan.json"
        if not plan_path.is_file():
            return None
        blueprint = json.loads(plan_path.read_text(encoding="utf-8")).get("blueprint") or {}
        record = blueprint.get("word_budget")
        if not record:
            return None
        sections = []
        for section in blueprint.get("sections") or []:
            section_id = section.get("section_id")
            blocks_path = project_dir / "sections" / f"{section_id}.blocks.json"
            actual = None
            if blocks_path.is_file():
                blocks = json.loads(blocks_path.read_text(encoding="utf-8")).get("blocks") or []
                actual = sum(count_prose_words(block.get("content") or "") for block in blocks)
            target = section.get("target_words")
            sections.append({
                "section_id": section_id,
                "target_words": target,
                "actual_words": actual,
                "ratio": round(actual / target, 3) if actual is not None and target else None,
            })
        drafted = [s for s in sections if s["actual_words"] is not None]
        actual_total = sum(s["actual_words"] for s in drafted)
        target_drafted = sum(s["target_words"] or 0 for s in drafted)
        return {
            **{key: record.get(key) for key in (
                "min_words", "max_words", "target_total", "planned_total", "final_total", "adjustments"
            )},
            "sections_drafted": len(drafted),
            "actual_total": actual_total,
            "actual_vs_target_of_drafted": round(actual_total / target_drafted, 3) if target_drafted else None,
            "sections": sections,
        }
    except Exception as exc:  # noqa: BLE001 -- reporting only
        print(f"[Pipeline] Warning: word budget report failed: {exc}")
        return None


def _markdown_structure_report(project_dir: Path) -> Optional[Dict[str, Any]]:
    """How the ``markdown_structure`` check went in this run, for
    ``AdditionalVerifierRunMetadata.markdown_structure_report``.

    Read from files the run already wrote: ``rejections`` counts the
    ``[block:markdown_structure]`` errors in every ``*.failed_attempt_*.json``
    (each one sent a block back); ``kept_blocks`` lists the final blocks that
    ran out of retries and were kept with Markdown
    (``metadata.markdown_structure_kept``); ``final_blocks_with_markdown``
    re-scans every final ``<id>.blocks.json`` with the same detector
    (``find_literal_markdown_structure``), so it
    also counts Markdown that got past a disabled check. Never raises.
    """
    try:
        sections_dir = project_dir / "sections"
        if not sections_dir.is_dir():
            return None
        rejections = 0
        for path in sections_dir.glob("*.failed_attempt_*.json"):
            message = json.loads(path.read_text(encoding="utf-8")).get("error_message") or ""
            rejections += len(re.findall(r"\[[^\[\]:]+:markdown_structure\]", message))
        kept: List[Dict[str, Any]] = []
        with_markdown = 0
        for path in sorted(sections_dir.glob("*.blocks.json")):
            if path.name.count(".") != 2:  # skip pre_repair_N snapshots
                continue
            for block in json.loads(path.read_text(encoding="utf-8")).get("blocks") or []:
                if find_literal_markdown_structure(block.get("content") or "", block.get("type") or ""):
                    with_markdown += 1
                record = (block.get("metadata") or {}).get("markdown_structure_kept")
                if record:
                    kept.append({
                        "section_id": path.name.split(".")[0],
                        "block_id": block.get("block_id"),
                        "rejections": record.get("rejections"),
                        "lines": len(record.get("findings") or []),
                    })
        return {
            "rejections": rejections,
            "kept_blocks": kept,
            "final_blocks_with_markdown": with_markdown,
        }
    except Exception as exc:  # noqa: BLE001 -- reporting only
        print(f"[Pipeline] Warning: markdown structure report failed: {exc}")
        return None


def _build_run_result(
    *,
    request_id: str,
    status: str,
    error: Optional[BaseException],
    event_logger: EventLogger,
    start_time: Optional[float],
    token_usage_records: Optional[List[dict]],
    benchmark_item: Optional[BenchmarkItem],
    producer_models: Optional[Dict[str, str]],
    project_dir: Path,
    seed: Optional[int] = None,
    text_agent_enabled_validators: Optional[Dict[str, bool]] = None,
    planner_enabled_validators: Optional[Dict[str, bool]] = None,
    assembler_enabled_validators: Optional[Dict[str, bool]] = None,
    math_verifier_enabled: bool = False,
    math_verification_summary: Optional[MathVerificationSummary] = None,
    dependency_verifier_enabled: bool = False,
    dependency_verification_summary: Optional[DependencyVerificationSummary] = None,
    calc_declaration_mode: str = "inline",
    execution_mode: str = "legacy",
    controller_policy: Optional[str] = None,
    controller_episodes: Optional[List[Dict[str, Any]]] = None,
) -> RunResult:
    """Assemble the full evaluation-layer RunResult for one request.

    contract_result is computed best-effort even on a failure path: a
    partially-drafted document (e.g. only 2 of 5 sections got that far
    before a later one hit content_generation_error) is still informative
    for Metric 7, and evaluate_contract() degrades to a null-filled result
    on its own if plan.json never got written at all.
    """
    compile_result = event_logger.compile_result
    contract_result = evaluate_contract(project_dir, benchmark_item) if benchmark_item else None

    token_usage = None
    if token_usage_records:
        token_usage = TokenUsage(
            total_input_tokens=sum(r.get("input_tokens", 0) for r in token_usage_records),
            total_output_tokens=sum(r.get("output_tokens", 0) for r in token_usage_records),
            total_tokens=sum(r.get("total_tokens", 0) for r in token_usage_records),
            call_count=len(token_usage_records),
        )

    return RunResult(
        run_id=request_id,
        benchmark_id=benchmark_item.sample_id if benchmark_item else None,
        producer_model=(producer_models or {}).get("text", "unknown"),
        producer_models=producer_models or {},
        seed=seed,
        additional_verifier_metadata=AdditionalVerifierRunMetadata(
            # Fix A (Revision (Additional verifiers) Stage 1) is real now --
            # unlike Fix B/C, it needed no new wiring at all: it runs via
            # TextAgent/LatexAssembler's own existing enabled_validators
            # mechanism, which this pipeline already calls unconditionally
            # for every run. Reading it back out of the same snapshot this
            # metadata already records (rather than a hardcoded constant)
            # keeps this flag honest if a future ablation run disables it.
            markdown_emphasis_enabled=bool(
                (text_agent_enabled_validators or {}).get("markdown_emphasis", True)
            ),
            # Fix B (Stage 4 / B4): the run-time trigger, passed in by the
            # pipeline that actually constructed (or did not construct) the
            # verifier -- never inferred from a default, so a run with the
            # verifier off reads False here.
            math_verifier_enabled=math_verifier_enabled,
            math_verification_summary=(
                math_verification_summary.model_dump() if math_verification_summary is not None else None
            ),
            # Fix C / C4-C5: same rule -- the trigger the pipeline actually
            # applied, and the summary only when the verifier ran.
            dependency_verifier_enabled=dependency_verifier_enabled,
            dependency_verification_summary=(
                dependency_verification_summary.model_dump() if dependency_verification_summary is not None else None
            ),
            code_commit=_current_code_commit(),
            git_dirty=_git_is_dirty(),
            text_agent_prompt_hash=_text_agent_prompt_hash(calc_declaration_mode),
            calc_declaration_mode=calc_declaration_mode,
            execution_mode=execution_mode,
            controller_policy=controller_policy,
            controller_episodes=controller_episodes,
            word_budget_report=_word_budget_report(project_dir),
            markdown_structure_report=_markdown_structure_report(project_dir),
            planner_prompt_hash=_planner_prompt_hash(),
            text_agent_enabled_validators_snapshot=dict(text_agent_enabled_validators or {}),
            planner_enabled_validators_snapshot=dict(planner_enabled_validators or {}),
            assembler_enabled_validators_snapshot=dict(assembler_enabled_validators or {}),
        ),
        completed=(status == "success"),
        status=status,
        error_type=type(error).__name__ if error is not None else None,
        error_message=str(error) if error is not None else None,
        compile_success=bool(compile_result and compile_result.compile_success),
        compile_result=compile_result,
        verification_events=event_logger.verification_events,
        recovery_events=event_logger.recovery_events,
        contract_result=contract_result,
        total_generation_attempts=event_logger.total_generation_attempts,
        total_recovery_attempts=event_logger.total_recovery_attempts,
        token_usage=token_usage,
        elapsed_time=(time.perf_counter() - start_time) if start_time is not None else None,
    )


def _write_run_log(
    project_dir: Path,
    request_id: str,
    status: str,
    error: Optional[BaseException] = None,
    compile_log_path: Optional[Path] = None,
    *,
    event_logger: Optional[EventLogger] = None,
    start_time: Optional[float] = None,
    token_usage_records: Optional[List[dict]] = None,
    benchmark_item: Optional[BenchmarkItem] = None,
    producer_models: Optional[Dict[str, str]] = None,
    seed: Optional[int] = None,
    text_agent_enabled_validators: Optional[Dict[str, bool]] = None,
    planner_enabled_validators: Optional[Dict[str, bool]] = None,
    assembler_enabled_validators: Optional[Dict[str, bool]] = None,
    math_verifier_enabled: bool = False,
    math_verification_summary: Optional[MathVerificationSummary] = None,
    dependency_verifier_enabled: bool = False,
    dependency_verification_summary: Optional[DependencyVerificationSummary] = None,
    calc_declaration_mode: str = "inline",
    execution_mode: str = "legacy",
    controller_policy: Optional[str] = None,
    controller_episodes: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Persist one request's outcome to ``<project_dir>/run_result.json``.

    Written for every request -- success, a content-generation failure
    (planning or drafting never reached DRAFTED for every node), an
    integration failure (blueprint assembly / pre-compile validation, which
    raises before pdflatex ever runs, so no compile.log exists yet), or a
    compile failure (pdflatex/tectonic ran and failed; compile.log exists
    and its content is embedded here rather than left as a separate file a
    batch summary would otherwise have to go find and open itself).

    When ``event_logger`` is supplied, the file's top-level shape becomes a
    full evaluation-layer ``RunResult`` instead (so ``src/evaluation/
    aggregate.py`` can parse it directly) -- assembly is wrapped in its own
    try/except so a bug in this new instrumentation can never prevent the
    base outcome record from being written, or break an otherwise-successful
    run. With no new keyword arguments passed (today's only call shape),
    this function's output is unchanged.
    """
    if event_logger is not None:
        try:
            run_result = _build_run_result(
                request_id=request_id, status=status, error=error, event_logger=event_logger,
                start_time=start_time, token_usage_records=token_usage_records,
                benchmark_item=benchmark_item, producer_models=producer_models,
                project_dir=project_dir, seed=seed,
                text_agent_enabled_validators=text_agent_enabled_validators,
                planner_enabled_validators=planner_enabled_validators,
                assembler_enabled_validators=assembler_enabled_validators,
                math_verifier_enabled=math_verifier_enabled,
                math_verification_summary=math_verification_summary,
                dependency_verifier_enabled=dependency_verifier_enabled,
                dependency_verification_summary=dependency_verification_summary,
                calc_declaration_mode=calc_declaration_mode,
                execution_mode=execution_mode,
                controller_policy=controller_policy,
                controller_episodes=controller_episodes,
            )
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / "run_result.json").write_text(
                run_result.model_dump_json(indent=2), encoding="utf-8"
            )
            return
        except Exception as exc:
            print(f"[Pipeline] Warning: evaluation-layer RunResult assembly failed, "
                  f"falling back to the legacy run_result.json shape: {exc}")

    record: Dict[str, Any] = {
        "request_id": request_id,
        "status": status,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if error is not None:
        record["error_type"] = type(error).__name__
        record["error_message"] = str(error)
    if compile_log_path is not None:
        record["compile_log"] = (
            compile_log_path.read_text(encoding="utf-8", errors="replace")
            if compile_log_path.exists()
            else None
        )
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "run_result.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _warn_verifier_pairing_mismatches(
    text_agent_validators: Dict[str, bool], integrator_validators: Dict[str, bool]
) -> None:
    """Flag a code that's on in one layer and off in the other.

    TextAgent's forbidden_environment/manual_label/table_columns checks and
    LatexAssembler's copies of the same three checks are independently
    toggleable (see DEFAULT_ENABLED_VALIDATORS / DEFAULT_ENABLED_ASSEMBLER_
    VALIDATORS) -- deliberately not mirrored, so a verifier ablation run can
    study either layer alone. This just warns when that's likely accidental:
    a check "disabled" for the run that's still enforced by the other layer.
    """
    shared_codes = set(text_agent_validators) & set(integrator_validators)
    for code in sorted(shared_codes):
        text_state = text_agent_validators[code]
        integrator_state = integrator_validators[code]
        if text_state != integrator_state:
            print(
                f"[Pipeline] WARNING: '{code}' verifier mismatch -- "
                f"TextAgent={'ON' if text_state else 'OFF'}, "
                f"LatexAssembler={'ON' if integrator_state else 'OFF'}."
            )


def _dependency_ordered(nodes: List[DocumentNode]) -> List[DocumentNode]:
    """Orders ``nodes`` (one outer iteration's pending batch) so a
    dependency (``DocumentNode.dependencies``, wired by
    ``PlannerAgent._wire_cross_section_dependencies`` for must_reuse/
    must_be_consistent_with only) that is ALSO in this same batch comes
    before its dependent -- so the common case (both draft successfully
    this same pass) needs no extra outer iteration for TextAgent's
    dependency context to actually find something drafted (Fix C,
    checklist item C2). A dependency naming a node id outside this batch
    (already drafted in an earlier iteration, not tracked at all, or not
    a real node) is not a blocker here and never affects ordering.

    Repeated sweeps (Kahn's algorithm, not a single topological-sort
    library call) rather than raising or hanging on a genuine cycle --
    whatever is left unordered after a sweep makes no progress is
    appended in its original relative order instead. A real cycle is a
    separate, already-diagnosed problem (``DocumentGraph.
    find_dependency_cycles``, checked once before this loop starts); this
    utility's own job is just to never stall on one, not to detect it
    again.

    This orders the BATCH; it does not by itself guarantee a dependency
    drafted successfully -- the caller still re-checks ``graph.
    compute_ready_sections`` per node, fresh, right before drafting it."""
    by_id = {n.id: n for n in nodes}
    in_batch_deps = {n.id: [d for d in n.dependencies if d in by_id and d != n.id] for n in nodes}

    ordered: List[DocumentNode] = []
    placed: set = set()
    remaining = list(nodes)
    while remaining:
        ready_this_sweep = [n for n in remaining if all(dep in placed for dep in in_batch_deps[n.id])]
        if not ready_this_sweep:
            ordered.extend(remaining)  # a cycle among what's left -- keep original order, never hang
            break
        for node in ready_this_sweep:
            ordered.append(node)
            placed.add(node.id)
        remaining = [n for n in remaining if n.id not in placed]
    return ordered


def _redraft_stale_dependents_until_settled(
    graph: DocumentGraph,
    redraft: Callable[[str], None],
    *,
    log: Callable[[str], None] = lambda _msg: None,
) -> bool:
    """Repeatedly finds (``DocumentGraph.find_stale_dependents``) and
    redrafts every already-drafted section whose must_reuse/must_be_
    consistent_with excerpt no longer matches its source's CURRENT
    content, until one sweep finds nothing stale -- a real fixed point,
    not a single computed-once list.

    A review found the one-shot version misses a chain: source -> A -> B
    (A must_reuse source, B must_reuse A). After source changes, the
    first sweep correctly finds A stale and redrafts it -- but redrafting
    A bumps ITS OWN attempt_count, which makes B stale too (B's snapshot
    of A is now outdated). A one-shot list computed before A was touched
    never includes B, so B would silently keep citing/reusing A's
    now-superseded content through the rest of this repair and into
    reassembly/recompile. Re-finding stale dependents fresh every sweep
    (mirroring ``RepairOperationExecutor._execute_selective``'s own
    re-sweep loop in ``repair_operations.py``, the analogous fixed-point
    for the *other* ("Graph artifacts") revision's artifact-graph repair
    path -- that module's own multi-step regeneration tests cover that
    path only, not this ``DocumentGraph``/``run_full_pipeline.py`` one)
    closes exactly that gap.

    Returns ``True`` once a sweep finds nothing left stale. Returns
    ``False`` the moment ``redraft`` raises, leaves a node not
    ``NodeStatus.DRAFTED``, or the fixed point isn't reached within
    ``len(graph.nodes) + 1`` sweeps -- the most a fixed point over an
    acyclic dependency graph (guaranteed by the caller's own upfront
    ``find_dependency_cycles()`` check; nothing here adds a new
    dependency edge) could ever need. Exhausting that bound without
    settling is reported as failure rather than silently letting the
    caller proceed to reassemble/recompile possibly-stale content."""
    for _ in range(len(graph.nodes) + 1):
        drafted_ids = {n.id for n in graph.nodes.values() if n.status == NodeStatus.DRAFTED}
        stale_dependents = graph.find_stale_dependents(drafted_ids)
        if not stale_dependents:
            return True
        log(f"Invalidated dependency content already drafted in: {sorted(stale_dependents)}; redrafting.")
        for dependent_id in sorted(stale_dependents):
            try:
                redraft(dependent_id)
            except Exception as exc:
                log(f"Redrafting stale dependent '{dependent_id}' failed: {exc}")
                return False
            if graph.nodes[dependent_id].status != NodeStatus.DRAFTED:
                return False
    return False


class DocGenPipeline:
    # Class-level defaults, the same as __init__'s, for callers (tests) that
    # build a pipeline without __init__. Controller mode is the default
    # (user decision 2026-11-27); "legacy" keeps the runtime's fixed loops.
    execution_mode: str = "controller"
    controller_policy: str = "rule"
    _controller_runner: Optional["ControllerModeRunner"] = None

    def __init__(self,
                 planner_model: str,
                 text_model: str,
                 image_model: str,
                 integrator_model: str,
                 output_dir: str = "outputs/generations",
                 text_agent_enabled_validators: Optional[Dict[str, bool]] = None,
                 planner_enabled_validators: Optional[Dict[str, bool]] = None,
                 assembler_enabled_validators: Optional[Dict[str, bool]] = None,
                 max_compile_repair_attempts: int = 2,
                 seed: Optional[int] = None,
                 math_verification_enabled: bool = True,
                 max_math_repair_rounds: int = 2,
                 math_time_budget_s: Optional[float] = None,
                 dependency_verification_enabled: bool = True,
                 calc_declaration_mode: str = "extract",
                 execution_mode: str = "controller",
                 controller_policy: str = "rule"):

        # 'none' disables image generation entirely for this run: no image
        # model is loaded, and the planner is instructed (and validated) to
        # never create a FIGURE node, so ImageAgent is never invoked.
        self.images_enabled = image_model != 'none'

        # Retained for RunResult.producer_models -- this pipeline allows 4
        # independently-chosen models per run, so a single flat model-name
        # string would lose real information for a mixed-model run.
        self.planner_model = planner_model
        self.text_model = text_model
        self.image_model = image_model
        self.integrator_model = integrator_model
        # Recorded into RunResult so a run_result.json can be traced back to
        # the seed that produced it -- see get_client()/LLMClient for what
        # this actually does per provider (Gemini: real seed; OpenAI: no
        # seed support, forced temperature=0 instead).
        self.seed = seed
        # I1: who decides checking/repair/re-verification after the first
        # draft -- "legacy" (the runtime's fixed loops) or "controller" (a
        # LangGraph controller episode over the same store, checker,
        # provider, routing and repair execution; src/core/controller_mode.py)
        if execution_mode not in ("legacy", "controller"):
            raise ValueError(f"execution_mode must be 'legacy' or 'controller', got {execution_mode!r}")
        self.execution_mode = execution_mode
        # who picks the controller's next action: "rule" (the first
        # candidate) or "llm" (the text model picks among the same
        # candidates); only read in controller mode
        if controller_policy not in ("rule", "llm"):
            raise ValueError(f"controller_policy must be 'rule' or 'llm', got {controller_policy!r}")
        self.controller_policy = controller_policy
        self._controller_runner: Optional[ControllerModeRunner] = None

        clients = {}
        agents = {
            'planner_agent': PlannerAgent(
                llm_client=get_client(clients, planner_model, seed=seed),
                enabled_validators=planner_enabled_validators,
            ),
            'text_agent': TextAgent(
                llm_client=get_client(clients, text_model, seed=seed),
                enabled_validators=text_agent_enabled_validators,
                calc_declaration_mode=calc_declaration_mode,
                # the extracted claims are only the math verifier's input
                extract_calculations=math_verification_enabled,
            ),
            'assembler': LatexAssembler(
                llm_client=get_client(clients, integrator_model, seed=seed),
                enabled_validators=assembler_enabled_validators,
            ),
            'compiler': LatexCompiler(
                llm_client=get_client(clients, integrator_model, seed=seed),
            ),
        }
        _warn_verifier_pairing_mismatches(
            agents['text_agent'].enabled_validators, agents['assembler'].enabled_validators
        )
        if self.images_enabled:
            if image_model == 'sdxl':
                image_generator = SDXLGenerator()
            elif image_model == 'flux':
                image_generator = FluxGenerator()
            agents['image_agent'] = ImageAgent(llm_client=get_client(clients, text_model, seed=seed), image_generator=image_generator)
        else:
            agents['image_agent'] = None

        self.planner = agents['planner_agent']
        self.text_agent = agents['text_agent']
        self.image_agent = agents['image_agent']
        self.assembler = agents['assembler']
        self.compiler = agents['compiler']

        self.output_base = Path(output_dir)
        # Bounds LatexCompiler-triggered regeneration rounds (see
        # _repair_and_recompile) -- distinct from `iterations` (Phase 2's
        # first-draft retry budget) since a compile-repair round is much
        # cheaper (usually one block, not a whole section) and this backstop
        # exists mainly to prevent looping forever against a section that
        # keeps re-failing in a new way each time.
        self.max_compile_repair_attempts = max_compile_repair_attempts
        # Fix B / B4: the math verifier's TRIGGER. Off = no recompute, no
        # shared-value check, no math repair -- the text agent still lets a
        # block declare calculations and still renders their numbers (that
        # is generation support, not a check), so toggling this varies one
        # axis. max_math_repair_rounds bounds repair attempts PER BLOCK;
        # math_time_budget_s is the cooperative per-CheckCall deadline
        # (math_verifier.MathVerifier), not a preemptive kill.
        self.math_verification_enabled = math_verification_enabled
        self.max_math_repair_rounds = max_math_repair_rounds
        self.math_time_budget_s = math_time_budget_s
        # Fix C / C4-C5: the dependency verifier's TRIGGER on this path
        # (must_reference/must_precede checks + citation repair, reported in
        # its own summary). Independent of the math trigger: the runtime is
        # built when either is on, and each family only checks/repairs when
        # its own flag is. The generation side of Fix C (C2: dependency
        # context in the prompt, readiness ordering) is not affected by it.
        # Repairs share max_math_repair_rounds as the per-block bound (one
        # budget per family, see MathVerificationRuntime).
        self.dependency_verification_enabled = dependency_verification_enabled
        # The live objects of the most recent run() (document graph, the math
        # runtime when enabled, the benchmark item). Nothing in the pipeline
        # reads this; scripts/run_math_pilot.py uses it to probe what the
        # finished run left behind (B5's source-change experiment).
        self.last_run: Optional[Dict[str, Any]] = None

    def run(
        self,
        user_query: str,
        request_id: str,
        iterations: int,
        template_name: str = "default",
        benchmark_item: Optional[BenchmarkItem] = None,
    ):
        project_dir = self.output_base / request_id
        project_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> Starting Pipeline for Request: {request_id}")

        start_time = time.perf_counter()
        event_logger = EventLogger(run_id=request_id)
        token_usage_records: List[dict] = []
        producer_models = {
            "planner": self.planner_model,
            "text": self.text_model,
            "image": self.image_model,
            "integrator": self.integrator_model,
        }

        # Fix B / B4: the math verifier's runtime and its latest closing
        # summary, shared with _write_log below (which is defined before the
        # graph exists). The summary is read at WRITE time, best-effort, so
        # a failure path (content_generation_error, ...) still records what
        # the verifier had established so far rather than nothing.
        math_state: Dict[str, Any] = {"runtime": None, "summary": None, "dependency_summary": None}

        def _math_summary_for_log() -> Optional[MathVerificationSummary]:
            if not self.math_verification_enabled:
                return None
            if math_state["summary"] is not None:
                return math_state["summary"]
            if math_state["runtime"] is None:
                return None
            try:
                return math_state["runtime"].summary()
            except Exception as exc:  # noqa: BLE001 -- instrumentation must not block the outcome record
                print(f"[Pipeline] Warning: could not summarize math verification: {exc}")
                return None

        def _dependency_summary_for_log() -> Optional[DependencyVerificationSummary]:
            if not self.dependency_verification_enabled:
                return None
            if math_state["dependency_summary"] is not None:
                return math_state["dependency_summary"]
            if math_state["runtime"] is None:
                return None
            try:
                return math_state["runtime"].dependency_summary()
            except Exception as exc:  # noqa: BLE001 -- instrumentation must not block the outcome record
                print(f"[Pipeline] Warning: could not summarize dependency verification: {exc}")
                return None

        def _write_log(
            status: str,
            error: Optional[BaseException] = None,
            compile_log_path: Optional[Path] = None,
        ) -> None:
            _write_run_log(
                project_dir, request_id, status=status, error=error, compile_log_path=compile_log_path,
                event_logger=event_logger, start_time=start_time, token_usage_records=token_usage_records,
                benchmark_item=benchmark_item, producer_models=producer_models, seed=self.seed,
                text_agent_enabled_validators=dict(self.text_agent.enabled_validators),
                planner_enabled_validators=dict(self.planner.enabled_validators),
                assembler_enabled_validators=dict(self.assembler.enabled_validators),
                math_verifier_enabled=self.math_verification_enabled,
                math_verification_summary=_math_summary_for_log(),
                dependency_verifier_enabled=self.dependency_verification_enabled,
                dependency_verification_summary=_dependency_summary_for_log(),
                calc_declaration_mode=self.text_agent.calc_declaration_mode,
                execution_mode=self.execution_mode,
                controller_policy=self.controller_policy if self.execution_mode == "controller" else None,
                controller_episodes=(
                    [r.model_dump(mode="json") for r in self._controller_runner.reports]
                    if self._controller_runner is not None else None
                ),
            )

        # 1. Initialize Shared Document Graph via Planner
        graph = DocumentGraph()
        try:
            planner_in = PlannerInput(
                request_id=request_id,
                user_query=user_query,
                template=TemplateSpec(name=template_name, main_tex_template="main.tex"),
                allow_figures=self.images_enabled,
                required_sections=benchmark_item.required_sections if benchmark_item else [],
                cross_section_dependencies=benchmark_item.cross_section_dependencies if benchmark_item else [],
                target_length=benchmark_item.target_length if benchmark_item else None,
            )

            print("[Pipeline] Phase 1: Planning Document Structure...")
            plan = self.planner.generate_plan(
                planner_in, event_logger=event_logger, usage_sink=token_usage_records
            )
            with open(project_dir / "plan.json", "w") as f:
                f.write(plan.model_dump_json(indent=2))

            # Construct the Graph from Planner Output
            for node_data in plan.nodes_to_create:
                node = DocumentNode(**node_data)
                graph.add_node(node)
            for parent, child in plan.hierarchy_edges:
                graph.add_edge(parent, child)
            graph.set_blueprint(plan.blueprint)
            for section_layout in plan.blueprint.sections:
                graph.nodes[section_layout.section_id].layout_block_ids = [
                    block.id for block in section_layout.blocks
                ]

            # Fix C (C2): a must_reuse/must_be_consistent_with dependency
            # cycle can never resolve by waiting -- every member needs
            # another member drafted first. Checked once, right after the
            # dependency edges above are wired, so this fails fast with a
            # precise diagnostic instead of silently burning every
            # iteration below and surfacing as a generic "never finished
            # drafting" error with no indication of why.
            dependency_cycles = graph.find_dependency_cycles()
            if dependency_cycles:
                raise RuntimeError(
                    "Cross-section dependency cycle(s) in the blueprint, cannot "
                    f"generate: {dependency_cycles}"
                )

            # Fix B / B4: built only after the blueprint exists (the
            # dependency mapping reads it). Disabled = no object at all, so
            # every call below is a plain `is not None` check.
            math_runtime: Optional[MathVerificationRuntime] = None
            self._controller_runner = None
            if self.math_verification_enabled or self.dependency_verification_enabled:
                math_runtime = self._build_math_runtime(
                    request_id, graph, benchmark_item,
                    event_logger=event_logger, token_usage_records=token_usage_records,
                )
                if math_runtime is not None and self.execution_mode == "controller":
                    self._controller_runner = ControllerModeRunner(
                        math_runtime, policy=self.controller_policy,
                        generator=self.text_agent.llm if self.controller_policy == "llm" else None,
                        model_name=self.text_model,
                    )
                math_state["runtime"] = math_runtime
            self.last_run = {
                "request_id": request_id, "project_dir": project_dir, "graph": graph,
                "benchmark_item": benchmark_item, "math_runtime": math_runtime,
            }

            # 2. Execution Loop: Process nodes until all are DRAFTED
            max_iterations = iterations
            for i in range(max_iterations):
                pending_nodes = [n for n in graph.nodes.values() if n.status in [NodeStatus.PENDING, NodeStatus.ERROR]]

                if not pending_nodes:
                    print("[Pipeline] All nodes drafted successfully.")
                    break

                # Fix C (C2): a SECTION/SUBSECTION with an unmet must_reuse/
                # must_be_consistent_with dependency (DocumentNode.dependencies,
                # wired by PlannerAgent._wire_cross_section_dependencies) must
                # not draft with that content simply missing -- omitting it
                # from the prompt (TextAgent._build_dependency_context) stops
                # the model from inventing the source's content, but by
                # itself does nothing to stop the target from drafting too
                # early. _dependency_ordered puts an in-batch dependency
                # before its dependent so the common case (both succeed this
                # same pass) needs no extra iteration; graph.
                # compute_ready_sections is still re-checked per node, right
                # before drafting it, against the graph's current (not a
                # stale start-of-iteration) state -- so a dependency that
                # fails to draft this pass correctly defers its dependent to
                # a later iteration instead of drafting it anyway. A node
                # with no such dependency is trivially ready, so a benchmark
                # item with no cross_section_dependencies at all sees no
                # change here.
                ordered_nodes = _dependency_ordered(pending_nodes)
                processed_count = 0
                blocked_ids: List[str] = []
                for node in ordered_nodes:
                    if node.type in (NodeType.SECTION, NodeType.SUBSECTION):
                        if node.id not in graph.compute_ready_sections({node.id}):
                            blocked_ids.append(node.id)
                            continue
                        self.text_agent.process_node(
                            node.id, graph, request_id, output_dir=str(self.output_base),
                            event_logger=event_logger, usage_sink=token_usage_records,
                            outer_iteration=i + 1,
                        )
                        # Fix B / B4, local check: recompute this section's
                        # declared calculations NOW, before any section that
                        # depends on it starts drafting, so a dependent is
                        # never written against a number the verifier
                        # already knows is wrong. Only a section that
                        # actually reached DRAFTED has anything to verify.
                        if math_runtime is not None and graph.nodes[node.id].status == NodeStatus.DRAFTED:
                            self._after_section_written(math_runtime, node.id, f"verify {node.id}")
                        processed_count += 1
                    elif node.type == NodeType.FIGURE:
                        self.image_agent.process_figure_node(
                            node.id, graph, request_id, output_dir=str(self.output_base),
                            event_logger=event_logger, usage_sink=token_usage_records,
                            outer_iteration=i + 1,
                        )
                        processed_count += 1
                    # Tables are handled inside TextAgent via tools

                if processed_count == 0:
                    # The upfront find_dependency_cycles() check already
                    # ruled out "can never become ready" -- this is just
                    # "not yet", resolved once whatever these are waiting on
                    # gets drafted in a later iteration.
                    print(
                        f"[Pipeline] Iteration {i+1}: {len(blocked_ids)} node(s) still waiting on an "
                        "undrafted dependency; nothing else is ready this pass."
                    )
                    continue

                print(
                    f"[Pipeline] Iteration {i+1}: Processed {processed_count} node(s)"
                    + (f" ({len(blocked_ids)} waiting on a dependency)" if blocked_ids else "") + "."
                )

            # Phase 3 reads each SECTION/SUBSECTION's persisted blocks.json and each
            # FIGURE's registered asset off disk -- if a node never reached DRAFTED
            # (its content agent kept failing every iteration, most often because a
            # blueprint instruction asks for something its block kind structurally
            # can't render, e.g. a numbered/labeled equation inside a `definition`
            # block), that artifact was never written. Failing loudly here, with
            # every unfinished node's last error, beats the alternative: silently
            # falling into Phase 3 and hitting a FileNotFoundError several stack
            # frames deep in LatexAssembler that doesn't say which content
            # agent actually failed or why.
            unfinished = [
                node for node in graph.nodes.values()
                if node.type in (NodeType.SECTION, NodeType.SUBSECTION, NodeType.FIGURE)
                and node.status != NodeStatus.DRAFTED
            ]
            if unfinished:
                details = "; ".join(
                    f"{node.id} ({node.status.value}: {node.last_error})" for node in unfinished
                )
                raise RuntimeError(
                    f"{len(unfinished)} node(s) never finished drafting after {max_iterations} "
                    f"iteration(s), cannot start LaTeX integration: {details}"
                )
        except Exception as exc:
            _write_log("content_generation_error", error=exc)
            raise

        # Fix B / B4, final consistency check: every section is drafted, so
        # shared values can be compared across them, and anything whose
        # latest version has no live verdict is verified now -- BEFORE
        # assembly, so a repair it makes is what gets assembled. Repairs
        # are only possible here; once the document is assembled/compiled
        # any later change would desync the PDF from the verified content.
        if math_runtime is not None:
            if self._controller_runner is not None:
                # I1: the controller decides checking, repair and
                # re-verification over the whole draft; the summary is the
                # same report over the same store
                self._run_controller_episode(math_runtime, "after drafting")
                math_state["summary"] = self._guarded_math(
                    math_runtime, "summary", math_runtime.summary, default=None
                )
            else:
                math_state["summary"] = self._guarded_math(
                    math_runtime, "finalize", lambda: math_runtime.finalize(), default=None
                )
            math_state["dependency_summary"] = self._guarded_math(
                math_runtime, "dependency summary", math_runtime.dependency_summary, default=None
            )
            self._write_math_report(math_runtime, project_dir, math_state["summary"])

        # 3. Integration & Self-Correcting Compilation
        print("[Pipeline] Phase 3: Integrating Assets and Compiling...")
        try:
            self.assembler.assemble(
                request_id, graph, output_dir=str(self.output_base), event_logger=event_logger
            )
        except Exception as exc:
            # Raised by LatexAssembler.assemble() itself (blueprint assembly /
            # pre-compile validation) -- before pdflatex ever runs, so no
            # compile.log exists yet to attach.
            _write_log("integration_error", error=exc)
            raise

        success = self.compiler.compile_pdf(
            request_id, output_dir=str(self.output_base), event_logger=event_logger
        )

        if not success:
            success = self._repair_and_recompile(
                request_id, graph, event_logger=event_logger, token_usage_records=token_usage_records,
                math_runtime=math_runtime,
            )
            if math_runtime is not None:
                # Compile repair rewrote content after the closing check
                # above. Re-verify the LATEST versions and report -- but do
                # not repair: the document is already assembled, and a
                # change now would desync the PDF from what was verified.
                # Anything found failing here stays in the unresolved list.
                math_state["summary"] = self._guarded_math(
                    math_runtime, "finalize after compile repair",
                    (math_runtime.summary if self._controller_runner is not None
                     else lambda: math_runtime.finalize(repair=False)),
                    default=math_state["summary"],
                )
                math_state["dependency_summary"] = self._guarded_math(
                    math_runtime, "dependency summary after compile repair", math_runtime.dependency_summary,
                    default=math_state["dependency_summary"],
                )
                self._write_math_report(math_runtime, project_dir, math_state["summary"])

        if success:
            print(f">>> Success! Final PDF located in: {project_dir}")
            _write_log("success")
        else:
            print(">>> Pipeline finished with compilation warnings/errors.")
            _write_log("compile_error", compile_log_path=project_dir / "compile.log")

    def _build_math_runtime(
        self,
        request_id: str,
        graph: DocumentGraph,
        benchmark_item: Optional[BenchmarkItem],
        *,
        event_logger: EventLogger,
        token_usage_records: List[dict],
        output_dir: Optional[str] = None,
    ) -> Optional[MathVerificationRuntime]:
        """Fix B / B4. ``None`` (verification skipped, said so on stdout) if
        the runtime cannot even be constructed -- instrumentation must not
        be able to stop generation, but the skip is never silent and the
        run log records ``math_verifier_enabled`` truthfully as requested
        with no summary. ``output_dir`` (default: the pipeline's own) lets a
        caller build a runtime over a COPY of a finished run's sections
        (the pilot's source-change experiment) without touching the run."""
        out = output_dir if output_dir is not None else str(self.output_base)
        try:
            report = build_dependency_mapping_report(benchmark_item, graph) if benchmark_item is not None else None

            def redraft_dependents(changed_section: str):
                redrafted: List[str] = []

                def _redraft(node_id: str) -> None:
                    self.text_agent.process_node(
                        node_id, graph, request_id, output_dir=out,
                        event_logger=event_logger, usage_sink=token_usage_records,
                    )
                    if node_id not in redrafted:
                        redrafted.append(node_id)

                settled = _redraft_stale_dependents_until_settled(
                    graph, _redraft,
                    log=lambda message: print(f"[Pipeline] Math repair to '{changed_section}': {message}"),
                )
                return settled, redrafted

            return MathVerificationRuntime(
                graph=graph, text_agent=self.text_agent, request_id=request_id,
                output_dir=out, dependency_report=report,
                event_logger=event_logger, usage_sink=token_usage_records,
                redraft_dependents=redraft_dependents,
                max_repair_rounds=self.max_math_repair_rounds,
                time_budget_s=self.math_time_budget_s,
                log=lambda message: print(f"[Pipeline] {message}"),
                math_checks_enabled=self.math_verification_enabled,
                dependency_checks_enabled=self.dependency_verification_enabled,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                "[Pipeline] WARNING: math/dependency verification could not be set up and is SKIPPED for this "
                f"run: {exc}"
            )
            return None

    def _after_section_written(self, runtime: MathVerificationRuntime, node_id: str, label: str) -> None:
        """A section was (re)drafted. Legacy: verify and repair it now.
        Controller mode (I1): only mirror it -- the controller episode
        decides what to check and repair, so nothing is checked twice."""
        if self._controller_runner is not None:
            self._guarded_math(
                runtime, f"mirror {node_id}", lambda: runtime.sync_section(node_id, new_section_version=True)
            )
        else:
            self._guarded_math(runtime, label, lambda: runtime.verify_and_repair_section(node_id))

    def _run_controller_episode(self, runtime: MathVerificationRuntime, label: str) -> None:
        runner = self._controller_runner
        if runner is None:
            return
        report = self._guarded_math(runtime, f"controller episode ({label})", lambda: runner.run_episode(label))
        if report is not None:
            print(
                f"[Pipeline] Controller episode '{label}': {report.steps} step(s), actions {report.actions}, "
                f"finish={report.finish_reason}, unresolved={report.unresolved_artifact_ids}"
            )

    @staticmethod
    def _guarded_math(runtime: MathVerificationRuntime, label: str, action, default: Any = None) -> Any:
        """Run one math-verification step; a bug in this instrumentation
        must never abort generation. The failure is not swallowed
        silently: it is printed and recorded on the runtime as an
        unresolved item (``check_not_executed``), so the summary can never
        read as verified over a step that did not run."""
        try:
            return action()
        except Exception as exc:  # noqa: BLE001
            print(f"[Pipeline] WARNING: math verification step '{label}' failed: {type(exc).__name__}: {exc}")
            runtime.record_internal_error(label, exc)
            return default

    @staticmethod
    def _write_math_report(
        runtime: MathVerificationRuntime, project_dir: Path, summary: Optional[MathVerificationSummary]
    ) -> None:
        try:
            runtime.write_report(
                project_dir, summary if summary is not None else runtime.summary(), runtime.dependency_summary()
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[Pipeline] WARNING: could not write math_verification.json: {exc}")

    def _repair_and_recompile(
        self,
        request_id: str,
        graph: DocumentGraph,
        *,
        event_logger: EventLogger,
        token_usage_records: List[dict],
        math_runtime: Optional[MathVerificationRuntime] = None,
    ) -> bool:
        """React to a failed compile_pdf() by regenerating exactly the block
        (or, failing that, the whole section) the compiler pointed at, then
        re-assembling and recompiling -- instead of giving up after the
        first failed compile the way this pipeline always has.

        Every location tectonic reports is against the physical file it was
        reading (``sections/{section_id}.tex``, one per graph section -- see
        ``LatexAssembler._write_main_tex``), so the section is known for
        free; the block within it is resolved via the
        ``% <layout-anchor:...>`` comment ``LatexAssembler._render_section``
        writes ahead of each block (``LatexAssembler.locate_block_at_line``).
        When no block resolves -- the error sits before the first anchor, or
        the error type isn't one TextAgent content can fix at all (a missing
        asset file, a broken document frame) -- the whole section is
        redrafted via the existing ``process_node`` instead, or the loop
        stops outright for a non-content error type.

        One AttemptTracker spans the whole repair loop, not one per
        recompile, so a fix that takes 2 rounds still pairs as a single
        failure -> recovery outcome -- the same semantics Planner/TextAgent's
        own inner retry loops already have (see AttemptTracker's docstring).
        """
        project_dir = self.output_base / request_id
        compile_log_path = project_dir / "compile.log"
        tracker: Optional[AttemptTracker] = None

        for attempt in range(1, self.max_compile_repair_attempts + 1):
            log_text = (
                compile_log_path.read_text(encoding="utf-8", errors="replace")
                if compile_log_path.is_file() else ""
            )
            engine_name = event_logger.compile_result.engine if event_logger.compile_result else None
            locations = extract_error_locations(log_text, engine_name or self.compiler.engine)
            regenerable = [
                loc for loc in locations
                if classify_recovery_action(loc.error_type) == RecoveryAction.REGENERATE_CONTENT
            ]
            if not regenerable:
                # Nothing here is a content problem TextAgent can fix
                # (missing asset, broken document frame, or no location at
                # all) -- stop and let the caller report the failure as before.
                break
            location = regenerable[0]
            if graph.nodes.get(location.section_id) is None:
                break

            if tracker is None:
                tracker = AttemptTracker(
                    event_logger,
                    stage=Stage.COMPILE,
                    verifier="latex_compiler",
                    recovery_action=RecoveryAction.REGENERATE_CONTENT.value,
                    artifact_id=request_id,
                    section_id=location.section_id,
                    producer_model=self.text_model,
                )
            tracker.record_failure(attempt, location.error_type, location.message)

            section_tex_path = project_dir / "sections" / f"{location.section_id}.tex"
            block_id = LatexAssembler.locate_block_at_line(section_tex_path, location.line)
            print(
                f"[Pipeline] Compile repair {attempt}/{self.max_compile_repair_attempts}: "
                f"{location.section_id}" + (f" block '{block_id}'" if block_id else " (whole section)") +
                f" -- {location.message}"
            )

            try:
                if block_id:
                    self.text_agent.regenerate_blocks(
                        location.section_id, block_id, location.message, graph, request_id,
                        output_dir=str(self.output_base), event_logger=event_logger,
                        usage_sink=token_usage_records,
                    )
                else:
                    self.text_agent.process_node(
                        location.section_id, graph, request_id,
                        output_dir=str(self.output_base), event_logger=event_logger,
                        usage_sink=token_usage_records,
                    )
            except Exception as exc:
                print(f"[Pipeline] Compile repair regeneration failed: {exc}")
                break

            if graph.nodes[location.section_id].status != NodeStatus.DRAFTED:
                # regenerate_blocks()/process_node() already marked the node
                # ERROR and logged its own failure -- nothing new to compile.
                break

            # Fix B / B4, re-check after repair: the regenerated block/section
            # is new content, so its declared calculations are verified (and
            # repaired, bounded) BEFORE the stale-dependent sweep and the
            # recompile below -- the latest version, not the pre-repair one.
            if math_runtime is not None:
                self._after_section_written(
                    math_runtime, location.section_id, f"verify {location.section_id} after compile repair"
                )

            # Fix C (C2): this compile-repair regeneration just gave
            # location.section_id a new attempt_count/last_updated -- any
            # already-drafted section whose own must_reuse/must_be_
            # consistent_with excerpt (DocumentNode.spec["dependency_versions_used"])
            # was read from the section's *previous* content is now stale
            # (find_stale_dependents), and must be redrafted against the
            # repaired content before this round recompiles -- see
            # _redraft_stale_dependents_until_settled's own docstring for
            # why this has to be a real fixed-point sweep, not a one-shot
            # redraft of a single computed list (a review found a
            # source -> A -> B chain where redrafting A, itself found
            # stale from source's change, silently left B reusing A's now-
            # outdated content, since a one-shot list never revisits B).
            def _redraft(node_id: str) -> None:
                self.text_agent.process_node(
                    node_id, graph, request_id, output_dir=str(self.output_base),
                    event_logger=event_logger, usage_sink=token_usage_records,
                )
                if math_runtime is not None and graph.nodes[node_id].status == NodeStatus.DRAFTED:
                    self._after_section_written(math_runtime, node_id, f"verify redrafted {node_id}")

            def _log(message: str) -> None:
                print(f"[Pipeline] Compile repair to '{location.section_id}': {message}")

            if not _redraft_stale_dependents_until_settled(graph, _redraft, log=_log):
                print(
                    f"[Pipeline] Compile repair to '{location.section_id}': could not settle "
                    "every stale dependent; aborting this repair attempt."
                )
                break

            if math_runtime is not None and self._controller_runner is not None:
                # I1: what the legacy path does section by section above
                # (verify and repair the regenerated content before
                # re-assembly), the controller decides over the store here
                self._run_controller_episode(math_runtime, f"after compile repair {attempt}")

            try:
                self.assembler.assemble(
                    request_id, graph, output_dir=str(self.output_base), event_logger=event_logger
                )
            except Exception as exc:
                print(f"[Pipeline] Re-assembly after compile repair failed: {exc}")
                break

            if self.compiler.compile_pdf(
                request_id, output_dir=str(self.output_base), event_logger=event_logger
            ):
                tracker.record_success(attempt)
                return True

        if tracker is not None:
            tracker.record_exhausted()
        return False

def run_batch(pipeline: DocGenPipeline, dataset_path: str, iterations: int):
    with open(dataset_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    for index, item in enumerate(tqdm(items, desc="Batch")):
        # New-schema items carry a stable sample_id (e.g. "math_real_analysis_0001");
        # fall back to the legacy stress_factor grouping when it's absent.
        group = item.get("sample_id") or item.get("stress_factor", "unknown")
        request_id = f"{group}/sample_{index:03d}"
        try:
            benchmark_item = BenchmarkItem.model_validate(item)
        except Exception:
            # Legacy WikiHow-schema rows (or any dict not shaped like the
            # current BenchmarkItem contract) degrade to no contract
            # checking rather than crashing the batch.
            benchmark_item = None
        try:
            pipeline.run(
                user_query=build_user_query(item),
                request_id=request_id,
                iterations=iterations,
                benchmark_item=benchmark_item,
            )
        except Exception as exc:
            print(f"[Batch] Error at index {index} ({request_id}): {exc}")
            traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description="MALaDocGen: Advanced Multi-Agent LaTeX Generator")
    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument("-q", "--query", help="User request for the document")
    query_group.add_argument("--dataset", help="Path to a JSONL dataset for batch generation")
    parser.add_argument("-id", "--request-id", default=f"req_{datetime.now().strftime('%Y%m%d_%H%M%S')}", help="Unique request ID (single-query mode only)")
    parser.add_argument("--planner-model", default=DEFAULT_MODEL, help="LLM for the Planner Agent, e.g. gpt-5.4-mini or gemini-3-flash")
    parser.add_argument("--text-model", default=DEFAULT_MODEL, help="LLM for the Text Generation Agent, e.g. gpt-5.4-mini or gemini-3-flash")
    parser.add_argument("--image-model", default="none", choices=['sdxl', 'flux', 'none'], help="Model for the Image Strategy Agent, or 'none' to disable image generation for this run (default)")
    parser.add_argument("--integrator-model", default=DEFAULT_MODEL, help="LLM slot shared by LatexAssembler/LatexCompiler (currently unused by either), e.g. gpt-5.4-mini or gemini-3-flash")
    parser.add_argument("--out-dir", default="outputs/generations", help="Output directory")
    parser.add_argument("--iterations", type=int, default=3, help="Maximum number of iterations")
    parser.add_argument(
        "--max-compile-repair-attempts", type=int, default=2,
        help="Max compile-failure repair rounds (regenerate the flagged block/section, "
             "re-assemble, recompile) before giving up (default 2).",
    )
    parser.add_argument(
        "--disable-math-verifier", action="store_true",
        help="Turn off the math verifier's TRIGGER for this run (Fix B, ablation): no recompute, "
             "no shared-value check, no math repair. Blocks can still declare calculations and the "
             "pipeline still renders their numbers -- only the checks are skipped, so this varies "
             "one axis. Use --disable-text-validator math_claim to also skip the declaration "
             "consistency check inside TextAgent.",
    )
    parser.add_argument(
        "--disable-dependency-verifier", action="store_true",
        help="Turn off the dependency verifier's TRIGGER for this run (Fix C, ablation): no "
             "must_reference/must_precede check and no citation repair. The prompt's dependency "
             "context and the dependency-aware drafting order (C2) stay as they are.",
    )
    parser.add_argument(
        "--execution-mode", choices=("legacy", "controller"), default="controller",
        help="Who decides checking, repair and re-verification after the first draft (I1): 'controller' "
             "(default) -- a LangGraph controller episode over the same store, checker, constraint set, routing "
             "and repair execution; 'legacy' -- the math/dependency runtime's fixed loops.",
    )
    parser.add_argument(
        "--controller-policy", choices=("rule", "llm"), default="rule",
        help="Controller mode only: 'rule' takes the first candidate action each step; 'llm' lets the text "
             "model pick one of the same candidates (the checks and repairs themselves are unchanged).",
    )
    parser.add_argument(
        "--calc-declaration-mode", choices=("extract", "inline"), default="extract",
        help="How calculations are declared for the math verifier. 'extract' (default, 2026-11-27): the "
             "writer writes plain text and a separate extraction call declares the calculations, accepted "
             "only if they reproduce the text exactly. 'inline': the writer declares math_claims with "
             "[[calc:...]] placeholders itself (B4).",
    )
    parser.add_argument(
        "--max-math-repair-rounds", type=int, default=2,
        help="Max math-repair attempts PER BLOCK (default 2). A claim still failing afterwards is "
             "reported unresolved in run_result.json / math_verification.json, never counted as verified.",
    )
    parser.add_argument(
        "--math-time-budget-s", type=float, default=None,
        help="Cooperative time budget per math CheckCall in seconds, checked between constraints "
             "(a constraint not reached is UNKNOWN/solver_timeout). Not a preemptive kill.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Fix the LLM sampling seed for every agent's LLMClient in this run, for "
             "reproducibility across runs on the same data. Gemini models honor a real "
             "seed (best effort, per Gemini's own docs). OpenAI models are called via "
             "the Responses API, which has no seed parameter at all -- passing --seed "
             "forces temperature=0 for OpenAI calls instead, as the closest available "
             "approximation; this is not a guaranteed-identical-output determinism, only "
             "a reduction in sampling randomness.",
    )
    parser.add_argument(
        "--disable-text-validator",
        action="append",
        choices=sorted(DEFAULT_ENABLED_VALIDATORS),
        metavar="CODE",
        help=(
            "Turn off one TextAgent content-quality verifier by code, for "
            "verifier ablation experiments (repeatable). Structural checks "
            "(block id/order/type, non-empty content) are never disabled. "
            f"Codes: {', '.join(sorted(DEFAULT_ENABLED_VALIDATORS))}"
        ),
    )
    parser.add_argument(
        "--disable-planner-validator",
        action="append",
        choices=sorted(DEFAULT_ENABLED_PLANNER_VALIDATORS),
        metavar="CODE",
        help=(
            "Turn off one Planner content-quality verifier by code, for "
            "verifier ablation experiments (repeatable). Referential-integrity "
            "checks (duplicate/unknown ids, empty section blocks, orphan "
            "figures, figure slot mismatches, ...) are never disabled -- the "
            "composer cannot build a document without them holding. "
            f"Codes: {', '.join(sorted(DEFAULT_ENABLED_PLANNER_VALIDATORS))}"
        ),
    )
    parser.add_argument(
        "--disable-assembler-validator",
        action="append",
        choices=sorted(DEFAULT_ENABLED_ASSEMBLER_VALIDATORS),
        metavar="CODE",
        help=(
            "Turn off one LatexAssembler verifier by code, for verifier "
            "ablation experiments (repeatable). forbidden_environment/"
            "manual_label/table_columns are the composer's own "
            "second-line-of-defense copy of the same check TextAgent runs "
            "first -- toggled independently, not mirrored from "
            "--disable-text-validator. The rest (layout_policy, "
            "figure_asset_completeness, figure_single_use, reference, "
            "document_frame) gate the composer's own pre-compile structural "
            "checks. Block id/order/type/asset_id consistency is never "
            "disabled -- the renderer assumes it already holds. "
            f"Codes: {', '.join(sorted(DEFAULT_ENABLED_ASSEMBLER_VALIDATORS))}"
        ),
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    if args.dataset:
        # Stamp each batch run into its own directory instead of overwriting
        # the previous batch's outputs at the same --out-dir path.
        timestamp = datetime.now().strftime("%m%d%H%M")
        out_dir = f"{out_dir.rstrip('/')}_{timestamp}"
        print(f"[Batch] Writing outputs to: {out_dir}")

    text_agent_enabled_validators = (
        {code: False for code in args.disable_text_validator} if args.disable_text_validator else None
    )
    if text_agent_enabled_validators:
        print(f"[Pipeline] TextAgent verifiers disabled for this run: {sorted(text_agent_enabled_validators)}")

    planner_enabled_validators = (
        {code: False for code in args.disable_planner_validator} if args.disable_planner_validator else None
    )
    if planner_enabled_validators:
        print(f"[Pipeline] Planner verifiers disabled for this run: {sorted(planner_enabled_validators)}")

    assembler_enabled_validators = (
        {code: False for code in args.disable_assembler_validator}
        if args.disable_assembler_validator else None
    )
    if assembler_enabled_validators:
        print(f"[Pipeline] Assembler verifiers disabled for this run: {sorted(assembler_enabled_validators)}")

    pipeline = DocGenPipeline(
        planner_model=args.planner_model,
        text_model=args.text_model,
        image_model=args.image_model,
        integrator_model=args.integrator_model,
        output_dir=out_dir,
        text_agent_enabled_validators=text_agent_enabled_validators,
        planner_enabled_validators=planner_enabled_validators,
        assembler_enabled_validators=assembler_enabled_validators,
        max_compile_repair_attempts=args.max_compile_repair_attempts,
        seed=args.seed,
        math_verification_enabled=not args.disable_math_verifier,
        max_math_repair_rounds=args.max_math_repair_rounds,
        math_time_budget_s=args.math_time_budget_s,
        dependency_verification_enabled=not args.disable_dependency_verifier,
        calc_declaration_mode=args.calc_declaration_mode,
        execution_mode=args.execution_mode,
        controller_policy=args.controller_policy,
    )

    if args.dataset:
        run_batch(pipeline, dataset_path=args.dataset, iterations=args.iterations)
    else:
        pipeline.run(user_query=args.query, request_id=args.request_id, iterations=args.iterations)

if __name__ == "__main__":
    start = time.perf_counter()
    main()
    print(f"Total duration: {time.perf_counter() - start:.4f} seconds")
