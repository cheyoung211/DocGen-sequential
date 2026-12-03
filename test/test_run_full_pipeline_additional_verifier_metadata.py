"""Coverage for scripts/run_full_pipeline.py's AdditionalVerifierRunMetadata
wiring (Revision (Additional verifiers), Stage 0 / P1; ``markdown_emphasis_
enabled``'s real-flag wiring added in Stage 1 / Fix A).

Importing run_full_pipeline.py pulls in its real top-level dependencies
(LLMClient, SDXLGenerator, FluxGenerator) -- this is the one module that
genuinely needs them at import time, so this test is slow (tens of
seconds) rather than light. test_pipeline_dependency_ordering.py was
previously excluded from the regression suite over an ImportError for
`_dependency_ordered` -- a review found that function was never actually
implemented (not "renamed/removed" as an earlier round here had assumed
without checking git history, which shows no prior commit ever defined
it); Fix C (C2) implemented it for real and that test file now passes
and needs no `--ignore=` anymore.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import run_full_pipeline as rfp  # noqa: E402  (sys.path setup must come first)

from src.evaluation.event_logger import EventLogger  # noqa: E402


class CurrentCodeCommitTest(unittest.TestCase):
    def test_matches_real_git_head(self) -> None:
        expected = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(rfp._current_code_commit(), expected)

    def test_is_cached_across_calls(self) -> None:
        # @lru_cache(maxsize=1): confirm this is actually the same cached
        # result object, not just two subprocess calls that happen to
        # agree -- the cache exists so a batch run over many benchmark
        # items doesn't shell out to git once per item.
        self.assertIs(rfp._current_code_commit(), rfp._current_code_commit())


class GitIsDirtyTest(unittest.TestCase):
    def test_matches_real_git_status(self) -> None:
        expected = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertEqual(rfp._git_is_dirty(), expected)


class TextAgentPromptHashTest(unittest.TestCase):
    def test_matches_a_direct_hash_of_the_live_system_prompt(self) -> None:
        from src.agents.text_agent import SYSTEM_PROMPT

        expected = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]
        self.assertEqual(rfp._text_agent_prompt_hash(), expected)


class PlannerPromptHashTest(unittest.TestCase):
    def test_matches_a_direct_hash_of_the_live_planner_templates(self) -> None:
        from src.agents.planner import (
            PLANNER_LEGACY_OUTPUT_FORMAT_PROMPT,
            PLANNER_NO_IMAGES_PROMPT,
            PLANNER_REQUIRED_SECTIONS_PROMPT,
            PLANNER_STRATEGY_PROMPT,
            PLANNER_WORD_BUDGET_PROMPT,
        )

        combined = (
            PLANNER_STRATEGY_PROMPT
            + PLANNER_NO_IMAGES_PROMPT
            + PLANNER_REQUIRED_SECTIONS_PROMPT
            + PLANNER_LEGACY_OUTPUT_FORMAT_PROMPT
            + PLANNER_WORD_BUDGET_PROMPT
        )
        expected = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]
        self.assertEqual(rfp._planner_prompt_hash(), expected)

    def test_differs_from_the_text_agent_prompt_hash(self) -> None:
        # Sanity check against the trivial bug of accidentally hashing the
        # same string for both agents.
        self.assertNotEqual(rfp._planner_prompt_hash(), rfp._text_agent_prompt_hash())


class BuildRunResultAdditionalVerifierMetadataTest(unittest.TestCase):
    def test_populates_metadata_with_real_commit_and_honest_disabled_flags(self) -> None:
        event_logger = EventLogger(run_id="test_run_stage0")
        result = rfp._build_run_result(
            request_id="test_run_stage0",
            status="success",
            error=None,
            event_logger=event_logger,
            start_time=None,
            token_usage_records=None,
            benchmark_item=None,
            producer_models={"text": "gpt-4o-mini"},
            project_dir=REPO_ROOT,
            text_agent_enabled_validators={"forbidden_environment": True, "table_columns": False},
            planner_enabled_validators={"plain_title": True},
            assembler_enabled_validators={"layout_policy": False},
        )
        metadata = result.additional_verifier_metadata
        self.assertEqual(metadata.code_commit, rfp._current_code_commit())
        self.assertEqual(metadata.git_dirty, rfp._git_is_dirty())
        self.assertEqual(metadata.text_agent_prompt_hash, rfp._text_agent_prompt_hash())
        self.assertEqual(metadata.planner_prompt_hash, rfp._planner_prompt_hash())
        self.assertEqual(
            metadata.text_agent_enabled_validators_snapshot,
            {"forbidden_environment": True, "table_columns": False},
        )
        self.assertEqual(metadata.planner_enabled_validators_snapshot, {"plain_title": True})
        self.assertEqual(metadata.assembler_enabled_validators_snapshot, {"layout_policy": False})
        # Fix A (Stage 1) is real now: the supplied text_agent_enabled_
        # validators dict doesn't mention "markdown_emphasis" at all (this
        # run didn't touch that toggle), so the honest reading is "on by
        # its own real default" -- True, matching TextAgent's own
        # DEFAULT_ENABLED_VALIDATORS. Fix B/C still don't exist, so both
        # stay honestly False, never a placeholder True for an unbuilt
        # verifier.
        self.assertTrue(metadata.markdown_emphasis_enabled)
        self.assertFalse(metadata.math_verifier_enabled)
        self.assertFalse(metadata.dependency_verifier_enabled)

    def test_markdown_emphasis_enabled_reflects_an_explicit_ablation_toggle(self) -> None:
        # Unlike the "not mentioned" case above, a run that explicitly
        # disabled the check for ablation must report that honestly too.
        event_logger = EventLogger(run_id="test_run_stage1_ablation")
        result = rfp._build_run_result(
            request_id="test_run_stage1_ablation",
            status="success",
            error=None,
            event_logger=event_logger,
            start_time=None,
            token_usage_records=None,
            benchmark_item=None,
            producer_models={"text": "gpt-4o-mini"},
            project_dir=REPO_ROOT,
            text_agent_enabled_validators={"markdown_emphasis": False},
        )
        self.assertFalse(result.additional_verifier_metadata.markdown_emphasis_enabled)

    def test_defaults_all_three_snapshots_to_empty_when_not_supplied(self) -> None:
        # Every pre-Stage-0 call shape (none exist yet, but the
        # parameters are optional) must not crash -- empty snapshots, not
        # an error.
        event_logger = EventLogger(run_id="test_run_stage0_no_validators")
        result = rfp._build_run_result(
            request_id="test_run_stage0_no_validators",
            status="success",
            error=None,
            event_logger=event_logger,
            start_time=None,
            token_usage_records=None,
            benchmark_item=None,
            producer_models={"text": "gpt-4o-mini"},
            project_dir=REPO_ROOT,
        )
        metadata = result.additional_verifier_metadata
        self.assertEqual(metadata.text_agent_enabled_validators_snapshot, {})
        self.assertEqual(metadata.planner_enabled_validators_snapshot, {})
        self.assertEqual(metadata.assembler_enabled_validators_snapshot, {})


class CalcDeclarationModeMetadataTest(unittest.TestCase):
    """2026-11-27: the writer prompt differs by calc_declaration_mode, and the
    extract mode adds an extractor prompt -- both must show in the hash and
    the mode must be recorded, or two runs with different prompts would
    read as the same configuration."""

    def test_the_hash_follows_the_mode(self) -> None:
        self.assertEqual(rfp._text_agent_prompt_hash("inline"), rfp._text_agent_prompt_hash())
        self.assertNotEqual(rfp._text_agent_prompt_hash("extract"), rfp._text_agent_prompt_hash("inline"))

    def test_the_extract_hash_covers_every_prompt_of_the_mode(self) -> None:
        """2026-12-03: the claim recheck's prompts are part of it too."""
        from unittest import mock

        from src.agents import text_agent

        names = ["EXTRACT_MODE_SYSTEM_PROMPT", "CALC_EXTRACTION_SYSTEM_PROMPT", "CALC_RECHECK_SYSTEM_PROMPT", "CALC_RECHECK_GUIDE"]
        rfp._text_agent_prompt_hash.cache_clear()
        before = rfp._text_agent_prompt_hash("extract")
        try:
            for name in names:
                with mock.patch.object(text_agent, name, getattr(text_agent, name) + " changed"):
                    rfp._text_agent_prompt_hash.cache_clear()
                    self.assertNotEqual(rfp._text_agent_prompt_hash("extract"), before, name)
        finally:
            rfp._text_agent_prompt_hash.cache_clear()

    def test_the_run_result_records_the_mode_and_its_hash(self) -> None:
        result = rfp._build_run_result(
            request_id="test_run_mode", status="success", error=None,
            event_logger=EventLogger(run_id="test_run_mode"), start_time=None, token_usage_records=None,
            benchmark_item=None, producer_models={}, project_dir=REPO_ROOT, calc_declaration_mode="extract",
        )
        metadata = result.additional_verifier_metadata
        self.assertEqual(metadata.calc_declaration_mode, "extract")
        self.assertEqual(metadata.text_agent_prompt_hash, rfp._text_agent_prompt_hash("extract"))

    def test_the_cli_pipeline_defaults_to_extract(self) -> None:
        import inspect

        default = inspect.signature(rfp.DocGenPipeline.__init__).parameters["calc_declaration_mode"].default
        self.assertEqual(default, "extract")


if __name__ == "__main__":
    unittest.main()
