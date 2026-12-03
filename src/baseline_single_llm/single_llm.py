"""Single-LLM baseline: one model call writes the whole LaTeX document.

No planner, no block validators, no verifiers, no controller, no compile
repair -- the control condition for the multi-agent pipeline. The output
is compiled with the pipeline's own ``LatexCompiler`` (same engine), so
compile success is comparable.

2026-12-03 (baseline experiment on benchmark_v2_long):
- ``--shard``/``--num-shards`` split the items like
  ``scripts/run_sharded_batch.py``; request ids keep the global index
  (``<sample_id>/sample_<idx>``), the same ids the pipeline runs use.
- Every item gets a ``baseline_result.json``: status, token usage, elapsed
  time, model/seed/limits, code commit. A response cut off at the token
  limit is recorded as ``truncated`` (the document is incomplete), not
  silently dropped.
- The only post-processing is removing one Markdown code fence around the
  whole answer (```latex ... ```), recorded as ``fence_stripped``.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.llm_client import DEFAULT_MODEL, LLMClient
from src.agents.latex_compiler import LatexCompiler

_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*\n(?P<body>.*?)\n\s*```\s*$", re.DOTALL)


def build_system_prompt() -> str:
    return (
        "You are an expert technical writer and LaTeX author.\n"
        "Your task is to write a COMPLETE self-contained LaTeX document "
        "in English that strictly follows the user's instructions.\n\n"
        "Output REQUIREMENTS:\n"
        "- Output ONLY valid LaTeX source code, no markdown fences, no explanations.\n"
        "- Use a single main .tex file that can be compiled with pdflatex.\n"
        "- Use \\documentclass{article} (or another standard class) and include preamble, "
        "title, sections, and content.\n"
        "- If the user mentions figures or tables, insert appropriate LaTeX environments "
        "(figure, table, tabular), but DO NOT include external image files; "
        "instead, you may use placeholder comments.\n"
        "- Ensure the length and depth match the user's specific constraints.\n"
    )


def build_user_prompt(instruction: str, title: str, overview: str) -> str:
    return "\n".join(
        [
            "### User Instructions:",
            instruction.strip(),
            "",
            "### Document Overview & Topic:",
            f"Title: {title}",
            f"Context: {overview}",
            "",
            "Please now write a single complete LaTeX document that satisfies all the instructions and incorporates the overview content effectively.",
            "Remember: output ONLY raw LaTeX code (no markdown, no ``` fences, no explanations).",
        ]
    )


def strip_code_fence(text: str) -> "tuple[str, bool]":
    """Remove one Markdown code fence wrapping the whole answer."""
    match = _FENCE.match(text)
    if match is None:
        return text, False
    return match.group("body"), True


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 -- provenance is best-effort
        return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset-path", default="stress_sample.jsonl", help="Path to JSONL dataset")
    parser.add_argument("-o", "--out-dir", default="outputs_baseline_batch", help="Output directory")
    parser.add_argument("--model-name", default=DEFAULT_MODEL, help="OpenAI model name")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Fix the LLM sampling seed, for reproducibility across runs on the same "
             "data (same meaning as run_full_pipeline.py's --seed -- see LLMClient).",
    )
    parser.add_argument("--shard", type=int, default=0, help="This process's shard (0-based).")
    parser.add_argument("--num-shards", type=int, default=1, help="Items with index %% num_shards == shard are run.")
    args = parser.parse_args()

    llm = LLMClient(model_name=args.model_name, max_new_tokens=args.max_new_tokens, seed=args.seed)
    print(f"Using model: {args.model_name}")

    # Same engine ("tectonic", falling back to pdflatex) and 2-pass run count as
    # DocGenPipeline's compiler, so compile success is comparable across baselines.
    compiler = LatexCompiler()

    root_dir = Path(args.out_dir)
    root_dir.mkdir(parents=True, exist_ok=True)

    with open(args.dataset_path, "r", encoding="utf-8") as file:
        samples = [json.loads(line) for line in file if line.strip()]

    code_commit, git_dirty = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain"))
    mine = [(index, item) for index, item in enumerate(samples) if index % args.num_shards == args.shard]

    for index, item in tqdm(mine, desc=f"Shard {args.shard}"):
        # New-schema benchmark items (data/benchmark/benchmark_v1.jsonl) already carry
        # a single self-contained instruction; use it directly instead of the
        # legacy WikiHow-schema instruction/input.title/input.overview fields below.
        natural_language_instruction = item.get("natural_language_instruction")
        if natural_language_instruction:
            instruction = natural_language_instruction
            title = item.get("title", f"Untitled_{index}")
            overview = item.get("overview", "")
        else:
            instruction = item.get("instruction", "")
            input_data = item.get("input", {})
            title = input_data.get("title", f"Untitled_{index}")
            overview = input_data.get("overview", "")
        stress_factor = item.get("sample_id") or item.get("stress_factor", "unknown")

        request_id = f"{stress_factor}/sample_{index:03d}"
        sample_dir = root_dir / request_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "meta.json").write_text(json.dumps(item, indent=2, ensure_ascii=False), encoding="utf-8")
        record = {
            "request_id": request_id, "sample_id": stress_factor, "index": index,
            "model": args.model_name, "seed": args.seed, "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens, "code_commit": code_commit, "git_dirty": git_dirty,
            "status": None, "error_message": None, "fence_stripped": False, "compile_success": False,
        }
        usage: list = []
        start = time.perf_counter()
        try:
            latex_out = llm.generate(
                build_system_prompt(),
                build_user_prompt(instruction, title, overview),
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                usage_sink=usage,
            )
            latex_out, record["fence_stripped"] = strip_code_fence(latex_out)
            (sample_dir / "main.tex").write_text(latex_out, encoding="utf-8")
            record["generation_s"] = round(time.perf_counter() - start, 3)
            if compiler.compile_pdf(request_id, output_dir=str(root_dir)):
                record["status"], record["compile_success"] = "success", True
                print(f"[{request_id}] PDF compiled successfully.")
            else:
                record["status"] = "compile_error"
                print(f"[{request_id}] PDF compilation failed; see compile.log.")
        except Exception as exc:  # noqa: BLE001 -- one item's failure must not stop the shard
            record["status"] = "truncated" if "truncated" in str(exc) else "generation_error"
            record["error_message"] = str(exc)
            print(f"Error at index {index}: {exc}")
        record["elapsed_s"] = round(time.perf_counter() - start, 3)
        record["token_usage"] = {
            "calls": len(usage),
            "input_tokens": sum(u.get("input_tokens", 0) or 0 for u in usage),
            "output_tokens": sum(u.get("output_tokens", 0) or 0 for u in usage),
            "total_tokens": sum(u.get("total_tokens", 0) or 0 for u in usage),
        }
        (sample_dir / "baseline_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"Done! Results are in {root_dir}")


if __name__ == "__main__":
    main()
