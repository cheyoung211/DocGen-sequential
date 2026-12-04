"""Re-check stored judge answers with the current quote rules (2026-12-04).

    python scripts/rescore_semantic_judge.py JUDGE_DIR \\
        --run full=outputs/g4_refreeze_12031059 --run noverif=outputs/baseline_noverif_12031326 \\
        --run single=outputs/baseline_single_1203

For every ``JUDGE_DIR/<condition>/<sample_id>.json`` whose condition has a
``--run``, ``contract_semantic.rescore_result`` checks each sample's quotes
again (``EVIDENCE_RULE``) and votes again. No judge call is made; the file is
rewritten in place and its ``judge.extra["evidence_rule"]`` names the rule.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset.schemas import BenchmarkItem  # noqa: E402
from src.evaluation.metrics.contract_semantic import rescore_result  # noqa: E402
from src.evaluation.schemas import SemanticContractResult  # noqa: E402

BENCH = ROOT / "dataset2/long_benchmark/benchmark_v2_long.jsonl"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judge_dir", type=Path)
    parser.add_argument("--run", action="append", default=[], help="condition=run_dir")
    args = parser.parse_args(argv)
    raw = [json.loads(line) for line in BENCH.read_text().splitlines() if line.strip()]
    items = {r["sample_id"]: (i, BenchmarkItem.model_validate(r)) for i, r in enumerate(raw)}
    for condition, run in (spec.split("=", 1) for spec in args.run):
        changed = total = 0
        for path in sorted((args.judge_dir / condition).glob("*.json")):
            if path.name == "run_config.json":
                continue
            before = SemanticContractResult.model_validate_json(path.read_text())
            index, item = items[before.sample_id]
            after = rescore_result(before, Path(run) / item.sample_id / f"sample_{index:03d}", item)
            total += 1
            flips = sum(1 for a, b in zip(before.judgments, after.judgments) if a.verdict != b.verdict)
            changed += flips
            path.write_text(after.model_dump_json(indent=1))
        print(f"{condition}: {total} documents rescored, {changed} verdicts changed")


if __name__ == "__main__":
    main()
