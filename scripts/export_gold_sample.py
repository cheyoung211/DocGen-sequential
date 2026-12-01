"""G5 preparation: draw the gold-labeling document sample from a batch run and
export the evaluator workbooks, materials and the (evaluator-hidden) key.

Sampling (2026-12-01 decision: 16 of 160 documents):
  - one document per (domain, difficulty) cell -- the benchmark has 4 x 4 cells
    of 10 items each, so 16 documents cover every cell once;
  - only documents with a ``main.pdf`` and a ``math_verification.json`` are
    eligible (a document that did not compile cannot be read; completion is
    reported from the run itself, not from labels);
  - document codes D001..D016 are assigned in a shuffled order, so the code
    says nothing about domain or difficulty.

Output layout (``--out``)::

    evaluator/primary/D001_primary.xlsx ...   -> the primary rater (all tasks)
    evaluator/second/D001_second.xlsx ...     -> the second rater (stratified subset)
    evaluator/materials/D001/ ...             -> main.pdf, main.tex, sections/*.tex
    evaluator/README.txt                      -> labeling order for the evaluators
    after_blind/repair_snapshots/D001/ ...    -> *.draft.tex snapshots, for REPAIR-DMG
                                                 only, handed over after the other rows
    key/key.json                              -> tasks with hidden fields + verifier key
    key/manifest.json                         -> code -> sample/run, cell, counts, skipped
    key/second_rater_task_ids.json

Never hand anything under ``key/`` to an evaluator.

Usage:
    python scripts/export_gold_sample.py --run outputs/g4_frozen_11301513 \
        --dataset dataset2/long_benchmark/benchmark_v2_long.jsonl \
        --out outputs/gold_g4_frozen --seed 20261201
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.evaluation.gold_labels import (  # noqa: E402
    EvaluationType,
    RaterRole,
    build_document_quality_tasks,
    build_verifier_judgment_tasks,
    export_annotator_materials,
    export_repair_snapshots,
    select_second_rater_tasks,
    write_label_workbook,
    write_task_key,
)
from src.evaluation.gold_rubric import RUBRIC_VERSION  # noqa: E402
from src.dataset.schemas import BenchmarkItem  # noqa: E402

README = """평가 세트 ({rubric})

1. 문서마다 materials/<문서>/main.pdf를 읽고 primary/<문서>_primary.xlsx(2차 평가자는 second/)의 '라벨' 시트를 채운다.
   '안내' 시트의 annotator_id를 먼저 적는다. 규칙 R0-R11은 '안내' 시트에 있다.
2. 평가 종류가 document_quality인 행을 먼저, verifier_judgment인 행을 나중에 채운다.
   verifier_judgment 행은 '원문' 열에 보인 그 버전의 텍스트만 보고 판정한다.
3. 기준이 REPAIR-DMG인 행은 맨 마지막에 채운다. 다른 행을 모두 마친 뒤 복구 전 스냅샷 폴더를 따로 받는다.
4. 판정은 pass / fail / unknown / n/a. fail과 unknown에는 사유를, fail에는 근거 위치를 반드시 적는다.
"""

CONDITION_CODE = "C1"  # one condition in the G4 run (controller, rule policy)


def eligible_runs(run_root: Path):
    """sample_id -> run dir, for runs that produced a PDF and a verifier report."""
    found = {}
    for run_dir in sorted(p.parent for p in run_root.glob("*/*/run_result.json")):
        if (run_dir / "main.pdf").is_file() and (run_dir / "math_verification.json").is_file():
            found[run_dir.parent.name] = run_dir
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--per-cell", type=int, default=1)
    parser.add_argument("--second-fraction", type=float, default=0.2)
    parser.add_argument("--second-min", type=int, default=10)
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; refusing to overwrite an existing labeling set")

    items = {}
    for line in args.dataset.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            items[raw["sample_id"]] = raw
    runs = eligible_runs(args.run)

    rng = random.Random(args.seed)
    cells = defaultdict(list)
    for sample_id, raw in items.items():
        cells[(raw["domain"], raw["difficulty"])].append(sample_id)
    chosen, cell_report = [], {}
    for cell in sorted(cells):
        pool = sorted(s for s in cells[cell] if s in runs)
        cell_report["/".join(cell)] = {"items": len(cells[cell]), "eligible": len(pool)}
        if len(pool) < args.per_cell:
            sys.exit(f"cell {cell}: only {len(pool)} eligible documents")
        chosen.extend(rng.sample(pool, args.per_cell))
    rng.shuffle(chosen)

    evaluator = args.out / "evaluator"
    key_dir = args.out / "key"
    all_tasks, all_keys, manifest = [], [], []
    per_doc_tasks = {}
    for index, sample_id in enumerate(chosen, start=1):
        code = f"D{index:03d}"
        run_dir = runs[sample_id]
        raw = items[sample_id]
        item = BenchmarkItem.model_validate(raw)
        run_id = f"{args.run.name}/{sample_id}/{run_dir.name}"
        materials = f"materials/{code}/"
        dq_tasks, dq_keys = build_document_quality_tasks(
            item, run_dir, run_id=run_id, document_code=code, condition_code=CONDITION_CODE,
            materials_dir=materials,
        )
        vj_tasks, vj_keys, skipped = build_verifier_judgment_tasks(
            run_dir, run_id=run_id, sample_id=sample_id, document_code=code,
            condition_code=CONDITION_CODE, item=item,
        )
        export_annotator_materials(run_dir, evaluator / "materials" / code)
        snapshots = export_repair_snapshots(run_dir, args.out / "after_blind" / "repair_snapshots" / code)
        tasks = dq_tasks + vj_tasks
        per_doc_tasks[code] = tasks
        all_tasks.extend(tasks)
        all_keys.extend(dq_keys + vj_keys)
        manifest.append({
            "document_code": code, "sample_id": sample_id, "run_dir": str(run_dir),
            "domain": raw["domain"], "difficulty": raw["difficulty"], "document_type": raw["document_type"],
            "document_quality_tasks": len(dq_tasks), "verifier_judgment_tasks": len(vj_tasks),
            "criteria": dict(Counter(t.criterion_id for t in tasks)), "skipped": skipped,
            "repair_snapshots": len(snapshots),
        })

    # second rater: stratify per evaluation type so the per-document CALC-NUM
    # tasks are not swamped by the per-claim ones that share the criterion id
    second = []
    for evaluation_type in EvaluationType:
        group = [t for t in all_tasks if t.evaluation_type == evaluation_type]
        second.extend(select_second_rater_tasks(
            group, fraction=args.second_fraction, min_per_criterion=args.second_min, seed=args.seed,
        ))
    second_ids = {t.task_id for t in second}

    for code, tasks in per_doc_tasks.items():
        write_label_workbook(tasks, evaluator / "primary" / f"{code}_primary.xlsx", rater_role=RaterRole.PRIMARY)
        subset = [t for t in tasks if t.task_id in second_ids]
        if subset:
            write_label_workbook(subset, evaluator / "second" / f"{code}_second.xlsx", rater_role=RaterRole.SECOND)

    (evaluator / "README.txt").write_text(README.format(rubric=RUBRIC_VERSION), encoding="utf-8")
    write_task_key(all_tasks, all_keys, key_dir / "key.json")
    (key_dir / "second_rater_task_ids.json").write_text(
        json.dumps(sorted(second_ids), indent=2), encoding="utf-8")
    (key_dir / "manifest.json").write_text(json.dumps({
        "rubric_version": RUBRIC_VERSION, "run": str(args.run), "dataset": str(args.dataset),
        "seed": args.seed, "per_cell": args.per_cell, "condition_code": CONDITION_CODE,
        "second_rater": {"fraction": args.second_fraction, "min_per_criterion": args.second_min,
                         "stratified_by": "evaluation_type x criterion", "tasks": len(second_ids)},
        "cells": cell_report, "documents": manifest,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"documents: {len(chosen)}, tasks: {len(all_tasks)} "
          f"(document_quality {sum(t.evaluation_type == EvaluationType.DOCUMENT_QUALITY for t in all_tasks)}, "
          f"verifier_judgment {sum(t.evaluation_type == EvaluationType.VERIFIER_JUDGMENT for t in all_tasks)}), "
          f"second rater: {len(second_ids)}")
    for row in manifest:
        print(f"  {row['document_code']} {row['domain']:<24} {row['difficulty']:<12} "
              f"DQ {row['document_quality_tasks']:>3}  VJ {row['verifier_judgment_tasks']:>3}  skipped {len(row['skipped'])}")


if __name__ == "__main__":
    main()
