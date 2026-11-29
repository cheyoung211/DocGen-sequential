# Section word budgets: implementation and pilot (2026-11-29)

## Change (a173f6c)

- `PlannerInput.target_length` is filled from `BenchmarkItem.target_length`.
  - The Planner receives a `### Length Budget` prompt.
  - It gives every section an integer `target_words`, weighted by importance.
  - The legacy output format (the path the local Qwen model uses) and the structured-output wire schema both carry this field.
- `PlannerAgent._apply_word_budget` normalizes the budgets (see `src/common/word_budget.py`).
  - The Planner's split between sections is always kept.
  - Rescaling to the midpoint of the range happens only when the total falls outside `[min, max]`.
  - Missing values are filled with the mean.
  - It never rejects a plan.
  - The record is stored in `blueprint.word_budget`.
- TextAgent's prompt states the section's budget and an acceptable range of ±15%.
  - When only some blocks are regenerated, the prompt states the remaining budget: the section budget minus the approved blocks' `count_prose_words`.
- `run_result.json` gets `additional_verifier_metadata.word_budget_report`: target vs. actual prose words per section.
- Tests: `test/test_word_budget.py`, 19 tests.
  - Two mutations were caught: skipping `_apply_word_budget`, and removing the budget line from the prompt.
  - The full suite's failures match the pre-change baseline exactly: the same 10 tests fail, as before this change.

## Pilot: real Qwen, 8 v2_long items (2 per difficulty)

- Output directory: `outputs/budget_pilot_11291724_11291724`.
- "Before" numbers come from the same items in `long_run_11291555`.

| Item | Range | Planned total | Prose (before → now) | Actual/target | Within range |
|---|---|---|---|---|---|
| sci_eng_computer_science_0004 (basic) | 1200–2200 | 1900 | 1453* → 1733 | 0.91 | ✓ |
| fin_econ_corporate_financial_analysis_0001 (basic) | 1200–2200 | 1700 | — | — | drafting failed (empty table, a known failure type) |
| fin_econ_valuation_concepts_0018 (intermediate) | 2200–3800 | 3500 | 2160* → 4281 | 1.22 | over by 13% |
| sci_eng_scientific_methodology_0017 (intermediate) | 2200–3800 | 3800 | 1716* → 4072 | 1.07 | over by 7% |
| fin_econ_monetary_policy_0023 (advanced) | 3500–6000 | 5550 | 2600* → 6806 | 1.23 | over by 13% |
| sci_eng_astronomy_and_planetary_science_0027 (advanced) | 3500–6000 | 5150 | 1598* → 4324 | 0.84 | ✓ |
| sci_eng_physics_0038 (extreme) | 5000–8000 | 7200 | 2355* → 5892 | 0.82 | ✓ |
| fin_econ_macroeconomic_analysis_0033 (extreme) | 5000–8000 | 7000 | 2096* → 7676 | 1.10 | ✓ |

\* "Before" values are PDF word counts, which also include the table of contents and table text.

- **Minimum length:** 7/7 completed documents reach their minimum length. Before the change, only 1 of these 7 did.
- **Over the maximum:** 3 documents exceed it by 7–13%.
  - The Planner plans near the top of the range rather than the midpoint (e.g. 3500 and 3800 against a 3800 maximum).
  - The writer then overshoots further.
- **Split by importance:** this works.
  - Introductions get 200–500 words and summaries 250–500.
  - Core analysis, derivations and worked examples get 700–1200.
- **Per-section compliance is loose (0.46–2.0×).**
  - Large budgets come out short (1000 → 460, 1200 → 623).
  - Small budgets come out long (300 → 607).
  - The writer drifts toward roughly 400–900 words per section.
- **Cost:** median tokens +25% (range +3% to +94%), time +5% to +88%.
- **Repetition:** checked against final `<id>.blocks.json` files only.
  - An earlier count mistakenly included the `pre_repair_N` snapshots.
  - Documents with 3 or more duplicated sentences: 1/7 in the pilot, 4/107 in v1, 5/140 in the long run. That is no increase.

## Open items (need a decision)

- **Calibrating the total.** Options:
  - (a) Always rescale to the midpoint, keeping the ratios.
  - (b) Ask the Planner to aim lower, e.g. min + 40% of the range.
- **Large-budget sections come out short.** Options:
  - The Planner could give them more blocks (for example, at least 1 block per 350 words).
  - The writer could get per-block budgets.
- **Separate existing issue.** TextAgent never sees the Planner's per-section `spec.instruction`, and `contextual_role` is dropped when `DocumentNode` is built, so the prompt shows `Contextual role: None`.
