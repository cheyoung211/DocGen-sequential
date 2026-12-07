"""Record LLM-judged (semantic) contract satisfaction for one run (2026-12-04).

    python scripts/judge_semantic_contract.py --run outputs/g4_refreeze_12031059 --condition full \\
        --base-url http://localhost:8921/v1 --model gpt-oss-20b --items dev \\
        --out outputs/semantic_judge/gpt-oss-20b

Reads each document's ``main.tex`` (with its ``\\input`` files) at
``<run>/<sample_id>/sample_<index>/``, the same layout for every condition,
and writes one ``SemanticContractResult`` per document to
``<out>/<condition>/<sample_id>.json`` plus ``<out>/<condition>/run_config.json``.
The run directory is only read. ``--doc-align-v3`` records only DOC-ALIGN
with the doc_v3 checklist (title, overview concepts, purpose split into its
parts) and the content-only evidence rule; write it to its own ``--out``.
Documents already judged with the same
prompt fingerprint are skipped, so an interrupted run resumes; ``--force``
judges them again. The deterministic evaluators are untouched; see
``src/evaluation/metrics/contract_semantic.py`` and
``docs/av_stage5_semantic_judge.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset.schemas import BenchmarkItem  # noqa: E402
from src.evaluation.metrics.contract_semantic import (  # noqa: E402
    OpenAICompatibleJudge,
    doc_prompt_fingerprint,
    evaluate_contract_semantic,
    evaluate_document_alignment,
    prompt_fingerprint,
)

BENCH = ROOT / "dataset2/long_benchmark/benchmark_v2_long.jsonl"
DEV = ROOT / "dataset2/long_benchmark/dev_debug.jsonl"


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def select_items(spec: str):
    """(index in the benchmark, item) for ``all``, ``dev``, ``nondev`` or a
    comma-separated list of sample ids."""
    raw = [json.loads(line) for line in BENCH.read_text().splitlines() if line.strip()]
    dev = {json.loads(line)["sample_id"] for line in DEV.read_text().splitlines() if line.strip()}
    wanted = (None if spec == "all" else dev if spec == "dev" else {r["sample_id"] for r in raw} - dev if spec == "nondev"
              else set(spec.split(",")))
    return [(i, BenchmarkItem.model_validate(r)) for i, r in enumerate(raw) if wanted is None or r["sample_id"] in wanted]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--condition", required=True, help="name of the output subfolder, e.g. full / noverif / single")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--items", default="dev", help="all | dev | nondev | comma-separated sample ids")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-effort", default=None, help="gpt-oss: low / medium / high")
    parser.add_argument("--extra-body", default=None, help="JSON passed as extra_body (e.g. chat_template_kwargs)")
    parser.add_argument("--doc-workers", type=int, default=4)
    parser.add_argument("--task-workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--doc-align-v3", action="store_true",
                        help="only DOC-ALIGN with the doc_v3 checklist and the content-only rule (one call per document)")
    args = parser.parse_args(argv)

    judge = OpenAICompatibleJudge(args.base_url, args.model, n_samples=args.n, temperature=args.temperature,
                                  max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                                  extra_body=json.loads(args.extra_body) if args.extra_body else None)
    fingerprint = doc_prompt_fingerprint() if args.doc_align_v3 else prompt_fingerprint()
    judge.config.extra["prompt_fingerprint"] = fingerprint
    out_dir = args.out / args.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    items = select_items(args.items)
    config = {"run": str(args.run), "condition": args.condition, "items": args.items, "n_items": len(items),
              "judge": judge.config.model_dump(), "code_commit": _git("rev-parse", "HEAD"),
              "git_dirty": bool(_git("status", "--porcelain")), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=1))

    def todo(index: int, item: BenchmarkItem) -> bool:
        path = out_dir / f"{item.sample_id}.json"
        if args.force or not path.is_file():
            return True
        try:
            return json.loads(path.read_text())["judge"]["extra"].get("prompt_fingerprint") != fingerprint
        except (json.JSONDecodeError, KeyError):
            return True

    pending = [(i, it) for i, it in items if todo(i, it)]
    print(f"{args.condition}: {len(pending)} of {len(items)} documents to judge (prompt {fingerprint})", flush=True)

    def judge_one(index: int, item: BenchmarkItem) -> str:
        project = args.run / item.sample_id / f"sample_{index:03d}"
        if args.doc_align_v3:
            result = evaluate_document_alignment(project, item, judge)
        else:
            with ThreadPoolExecutor(args.task_workers) as pool:
                result = evaluate_contract_semantic(project, item, judge, map_fn=pool.map)
        (out_dir / f"{item.sample_id}.json").write_text(result.model_dump_json(indent=1))
        scores = {k: (round(v, 3) if v is not None else None)
                  for k, v in (("point", result.sec_point), ("purpose", result.sec_purpose),
                               ("cons", result.dep_cons), ("doc", result.doc_alignment))}
        return f"{item.sample_id}: {scores} errors={len(result.errors)} usage={result.usage}"

    started = time.time()
    with ThreadPoolExecutor(args.doc_workers) as docs:
        futures = [docs.submit(judge_one, i, it) for i, it in pending]
        for done, future in enumerate(as_completed(futures), start=1):
            print(f"[{done}/{len(futures)} {time.time() - started:.0f}s] {future.result()}", flush=True)
    config["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=1))


if __name__ == "__main__":
    main()
