# Writer output in LaTeX only (2026-11-29)

## Cause

Markdown list lines in the LaTeX source print as text. LaTeX joins the lines into one paragraph and prints the hyphens and numbers literally.

In the v1 full run, 53/107 documents had such list lines; in the long run, 87/140.

There were two causes:

1. **The writer prompt offered Markdown as a valid format.**
   - `list` blocks were told to use "Markdown bullets/numbered lines".
   - `comparison`, `table` and `notation_table` blocks were told to use a "Markdown pipe table".
   - The composer converted these Markdown forms only in those block types.
   - Markdown written in prose blocks went to the PDF unconverted.
2. **Prose blocks had no LaTeX way to write a list.**
   - `forbidden_environment` rejected `itemize`/`enumerate` in every block type except `list`.
   - The affected types were paragraph, case_study, definition, warning, key_takeaway, theorem and proof_sketch.
   - So a worked example's steps, or a list of parameters, could only be written as "- " lines.

## Change (c35e04f, 33d9cf9)

- **`TextAgent.SYSTEM_PROMPT`**
  - New section `<Output format: LaTeX only, never Markdown>`. It says that content is compiled as written and that Markdown prints literally. It lists each Markdown form and the LaTeX form to use instead, and asks the writer to check its output before returning.
  - Block-type rules restated in LaTeX terms. Prose blocks may contain `itemize`/`enumerate`; `table`, `notation_table` and `comparison` use `tabularx`.
  - New section `<LaTeX tables>`: a booktabs example, how to build the column spec (2–5 column examples), escaping, and how a placeholder ends a table cell.
  - The two pipe-table illustrations in the prompt itself became plain lines, so the prompt no longer shows Markdown tables.
- **`ALLOWED_ENVIRONMENTS`**
  - Every prose type now allows `itemize`/`enumerate`.
  - Tables, display math and boxes are still refused in prose blocks.
  - `enumitem` is always loaded.
- **`validate_latex_table_columns`** (under the `table_columns` code, in both TextAgent and the composer)
  - Checks a LaTeX table's column count against its column spec, and rejects a bare `%`.
  - Before this, a Markdown table was escaped by the composer's converter. A LaTeX table is used as written, so a mistake would only surface as a compile error, where only this block can't be retried.
  - It falsely rejected none of the 113 LaTeX tables in the earlier runs.
- **Tests:** 14 in `test/test_latex_only_output.py`.
  - Two mutations were caught: removing the column check, and removing lists from case_study's allowed environments.
  - The full suite matches the baseline (the same 10 pre-existing failures).
  - `test_pilot_decisions` used itemize in a paragraph as an example of a forbidden environment; it now uses tabular.

## Pilot

16 items from v2_long whose long-run output had Markdown list lines (4 per difficulty), run with real Qwen. Output: `outputs/latex_pilot_11291801_11291801`.

| | Long run (same items) | After the change |
|---|---|---|
| PDFs | 16/16 | 16/16 |
| Documents with Markdown list runs (2+ lines) | 16 | **3** |
| Markdown list runs | 34 | 12 |
| Documents with any Markdown list line | 16 | 5 |
| Pipe-table rows | 1 document | 0 |
| `table`/`comparison` blocks written in LaTeX | — | 22/22 |
| `itemize`/`enumerate` in the output | 1/0 | 4/8 |

- **What's left is first drafts.** It is not repairs, and it is in case_study (5 blocks) and paragraph (2 blocks): worked-example steps written as "- …" lines.
- **The column check caught 11 attempts.** All were real mistakes: 4-column rows under the example's 3-column spec. They would otherwise have been compile errors.
  - After the prompt fix in 33d9cf9, the 3 affected items were rerun (`outputs/table_pilot_11291813_*`). This rerun had 3 column-check failures, down from 11.
  - One of the 3 rerun items failed for an existing reason, an undefined label `eq:blo_merge-eq-1`.

## Proposal

The detect-and-retry part was implemented on 2026-11-30, with at most 2 retries and no conversion (the user's decision). See docs/markdown_structure_check_2026-11-30.md.

A prompt alone does not reach zero. The same was true of Markdown emphasis, which is why that already has a validator. The proposal is to use the same mechanism for list structure:

- **A `markdown_structure` validator in TextAgent.** It would detect list lines (`- `, `* `, `+ `, `1. `, `1) `), pipe-table rows and `#` headings outside math, tables and verbatim, and reject the block with a rewrite hint. The block is then retried with feedback.
- **A deterministic fallback on the final attempt only.** A contiguous run of list lines would be converted to `itemize`/`enumerate` without changing the text, so a run is never aborted for this alone. Each conversion would be recorded, the same way `markdown_emphasis_conversion_*.json` records are now.
