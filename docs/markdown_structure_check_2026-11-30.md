# Markdown structure check with retry (2026-11-30)

The LaTeX-only prompt (docs/latex_only_output_2026-11-29.md) still left Markdown list lines in 5 of 16 pilot documents, all in first drafts.

The user decided to detect Markdown and send the block back. There should be at most 2 retries; if Markdown remains after that, the content is kept as written. There is no automatic conversion.

## Change (7face4f)

- **Detector: `find_markdown_structure` in `src/agents/latex_assembler.py`.**
  - It flags a line that starts with a Markdown list marker (`- `, `* `, `+ `, `• `, `1. `, `1) `).
  - It flags a pipe-table row (`| a | b |`, `|---|`).
  - It flags a `#` heading.
  - It looks only at the start of a line, and only in prose. Math (`$…$`, `\[…\]`, `$$…$$`, math environments), `tabular*`/`longtable`/`array` and `verbatim`/`lstlisting`/`minted` are skipped, as are comment lines.
  - It does not flag "-3 degrees", "3.5 percent", "2023.", "(a) …" or `\item - …`.
- **What counts: `find_literal_markdown_structure`.** Only Markdown that would print literally in the PDF counts. The composer already converts two cases correctly, so these are not counted:
  - a `list` block with no LaTeX environment (`_render_list` turns each line into `\item`);
  - the leading pipe table of a `table`/`notation_table`/`comparison` block (it becomes `tabularx`).

  Prose after that table is still checked, and `equation` blocks are never checked.
  An earlier version also flagged these two cases. 5 existing tests failed, because their scripted writers use Markdown tables and lists in table and list blocks, and those render correctly.
- **The check: `markdown_structure`** (in `DEFAULT_ENABLED_VALIDATORS`, and it can be turned off).
  - `TextAgent._validate_one_block` reports the flagged lines.
  - The retry prompt shows each line together with the LaTeX form to use (`REMEDIATION_HINTS["markdown_structure"]`).
- **Retry limit: `MARKDOWN_STRUCTURE_MAX_RETRIES = 2`, enforced in `_run_generation_loop`.**
  - A block is sent back for Markdown at most twice. The next generation is kept even if it still contains Markdown.
  - The remaining lines are recorded in the block's `metadata["markdown_structure_kept"]` (`rejections`, `findings`).
  - A rejection counts only when the Markdown error is the one the retry prompt shows. The prompt shows one error per block, the last one found, so this stops the 2 retries being used up before the writer has been told about the Markdown.
  - On the loop's last attempt, every pending block is kept the same way, so Markdown alone never fails a section. On the compile-repair path (`regenerate_blocks`, 2 attempts) this means 1 retry.
  - A kept block's other errors still fail it.
- **Run report: `run_result.json` → `additional_verifier_metadata.markdown_structure_report`.**
  - `rejections` is counted from `failed_attempt` files.
  - `kept_blocks` lists the blocks kept with Markdown.
  - `final_blocks_with_markdown` is a re-scan of the final `<id>.blocks.json` files.
- **Adapter.** `TextAgentValidatorAdapter` maps the new code, and `equation` is marked as not applicable.
- **Tests:** `test/test_markdown_structure.py` has 12 tests.
  - Four mutations were each caught: removing the retry cap, counting rejections that were not shown, removing the last-attempt keep, and removing the detection.
  - The full suite matches the baseline: the same 10 failures as before, with the 40 `instruction_builder` parametrized failures deselected.

## Detector on earlier output

- **v1 full run** (`outputs/full_run_11271900_11271647`, raw detector with no block-kind exemptions):
  - 208/1850 blocks in 104 documents are flagged.
  - Most are pipe tables in table blocks (converted by the composer, so not counted any more) and list lines in case_study/definition/proof_sketch blocks.
- **LaTeX-only pilot** (`outputs/latex_pilot_11291801_11291801`):
  - 7 blocks in 5 documents are flagged.
  - These are exactly the documents the separate line counter (`md_compare.py`) found.
  - Every flagged line is real Markdown.

## Pilot: same 16 items, real Qwen

- Output: `outputs/mdstruct_pilot_11301156_11301157`.
- Before = the LaTeX-only pilot.

| | LaTeX-only pilot | With the check |
|---|---|---|
| PDFs | 16/16 | 15/16 |
| Documents with literal Markdown | 5 | **0** |
| Blocks with literal Markdown | 7 | 0 |
| Markdown lines | 49 | 0 |
| Markdown list runs (independent `md_compare.py` count over the final .tex) | 12 | 0 |
| `itemize`/`enumerate` in the output | 4/8 | 6/13 |

- **5 blocks were sent back, in 5 documents.** All 5 were fixed on the first retry, so none needed a second retry and none were kept with Markdown.
  - 4 were rewritten with `enumerate`/`itemize`, keeping their wording.
  - 1 definition block rewrote its two numbered conditions as prose with display math.
- **The one failed PDF is unrelated.** `stats_ml_descriptive_statistics_0039` failed in the Planner: a `comparison` block was given the `tabularx` component, the known failure from the v1 run. The Planner runs before the writer.
- **Cost.** Median total tokens and time are unchanged, at 1.00× and 1.05×. Per-document ratios range from 0.26 to 1.64, and the large ones are run-to-run variation: documents with no rejection range just as widely.
