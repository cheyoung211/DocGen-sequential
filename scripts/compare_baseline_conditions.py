"""Compare the Full pipeline with the two baseline conditions (2026-12-03).

    python scripts/compare_baseline_conditions.py FULL_DIR NOVERIF_DIR SINGLE_DIR OUT_JSON

Every content metric is computed the same way for every condition, from the
files the run left: ``main.pdf`` (compile success), ``main.tex`` with its
``\\input`` files (contract satisfaction via ``contract_tex``, prose length,
residual defects) and the run record (tokens, calls, time). Only the failure
classification reads condition-specific records. See
``docs/av_stage5_baseline_conditions.md``.
"""

from __future__ import annotations

import collections
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.latex_assembler import find_literal_markdown_structure  # noqa: E402
from src.agents.text_agent import UNICODE_MATH_SYMBOLS  # noqa: E402
from src.common.word_budget import count_prose_words  # noqa: E402
from src.dataset.schemas import BenchmarkItem  # noqa: E402
from src.evaluation.compile_log_parser import parse_compile_log  # noqa: E402
from src.evaluation.metrics.contract_tex import document_body, evaluate_contract_tex, expand_source  # noqa: E402

BENCH = ROOT / "dataset2/long_benchmark/benchmark_v2_long.jsonl"
FIELDS = ["overall", "required_sections", "required_components", "terminology", "notation"]
DIFFICULTIES = ("basic", "intermediate", "advanced", "extreme")


def load_items():
    raw = [json.loads(line) for line in BENCH.read_text().splitlines() if line.strip()]
    items = {r["sample_id"]: BenchmarkItem.model_validate(r) for r in raw}
    return items, [(i, r["sample_id"]) for i, r in enumerate(raw)]


def _first_compile_error(d: Path) -> str | None:
    cr = d / "compile_result.json"
    if cr.is_file():
        return json.loads(cr.read_text()).get("first_error_type")
    log = d / "compile.log"
    if log.is_file():
        return parse_compile_log(log.read_text(errors="replace"), "tectonic")[2]
    return None


def pipeline_record(d: Path) -> dict:
    out = {"pdf": (d / "main.pdf").is_file(), "tex": (d / "main.tex").is_file()}
    rr = d / "run_result.json"
    r = json.loads(rr.read_text()) if rr.is_file() else {}
    out["status"] = r.get("status")
    tu = r.get("token_usage") or {}
    out["tokens"], out["calls"], out["elapsed"] = tu.get("total_tokens"), tu.get("call_count"), r.get("elapsed_time")
    meta = r.get("additional_verifier_metadata") or {}
    out["code_commit"], out["git_dirty"] = meta.get("code_commit"), meta.get("git_dirty")
    comp = [e for e in r.get("verification_events") or [] if e.get("stage") == "compile" and e.get("section_id") in (None, "None")]
    out["reached_compile"] = bool(comp) or (d / "compile.log").is_file()
    out["first_compile_ok"] = bool(comp) and comp[0].get("result") == "pass"
    if out["pdf"]:
        out["failure"] = None
    elif out["reached_compile"]:
        out["failure"] = f"compile:{_first_compile_error(d)}"
    else:
        msg = str(r.get("error_message") or "")
        if r.get("status") == "integration_error":
            out["failure"] = ("compose:stray $ in equation block" if "stray '$'" in msg
                              else "compose:duplicate label" if "Duplicate LaTeX label" in msg
                              else f"compose:{r.get('error_type')}")
        elif "DocumentNode" in msg:
            out["failure"] = "planner:schema"
        else:
            out["failure"] = ("planner" if "Planner" in msg else "draft" if "never finished drafting" in msg
                              else "pre-compile" if "Pre-compile" in msg else f"other:{r.get('error_type')}")
    return out


def single_record(d: Path) -> dict:
    br = d / "baseline_result.json"
    r = json.loads(br.read_text()) if br.is_file() else {}
    tu = r.get("token_usage") or {}
    out = {"pdf": (d / "main.pdf").is_file(), "tex": (d / "main.tex").is_file(), "status": r.get("status"),
           "tokens": tu.get("total_tokens"), "calls": tu.get("calls"), "elapsed": r.get("elapsed_s"),
           "output_tokens": tu.get("output_tokens"), "fence_stripped": r.get("fence_stripped"),
           "code_commit": r.get("code_commit"), "git_dirty": r.get("git_dirty")}
    out["reached_compile"], out["first_compile_ok"] = out["tex"], out["pdf"]
    out["failure"] = None if out["pdf"] else (f"compile:{_first_compile_error(d)}" if out["tex"] else (r.get("status") or "missing"))
    if out["failure"] and (d / "compile.log").is_file():
        first = next((line for line in (d / "compile.log").read_text(errors="replace").splitlines() if line.startswith("error:")), "")
        out["compile_message"] = re.sub(r"^error: \S+?:\d+: ", "", first)
    return out


def content_metrics(d: Path, item: BenchmarkItem, rec: dict) -> None:
    if not rec["tex"]:
        rec["contract"] = rec["words"] = rec["defects"] = None
        return
    c = evaluate_contract_tex(d, item)
    rec["contract"] = {f: getattr(c, f) for f in FIELDS}
    rec["component_status"] = {x.item_id: x.status for x in c.details.get("required_components", [])}
    body = document_body(expand_source(d))
    rec["words"] = count_prose_words(body)
    rec["defects"] = {
        "markdown_lines": len(find_literal_markdown_structure(body, "paragraph")),
        "markdown_bold": len(re.findall(r"(?<![\\*])\*\*[^*\n]+\*\*", body)),
        "unicode_math": sum(1 for ch in body if ch in UNICODE_MATH_SYMBOLS),
    }


def collect(run: Path, kind: str, items, order) -> dict:
    recs = {}
    for index, sid in order:
        d = run / sid / f"sample_{index:03d}"
        rec = single_record(d) if kind == "single" else pipeline_record(d)
        content_metrics(d, items[sid], rec)
        diff = items[sid].difficulty
        rec["difficulty"] = getattr(diff, "value", diff)
        rec["min_w"], rec["max_w"] = items[sid].target_length.min_words, items[sid].target_length.max_words
        rec["component_types"] = {c.component_id: c.type.value for c in items[sid].required_components}
        recs[sid] = rec
    return recs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def boot_ci(diffs, n=5000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(name: str, recs: dict) -> dict:
    vals = list(recs.values())
    pdf = [r for r in vals if r["pdf"]]
    s = {"condition": name, "n": len(vals), "pdf": len(pdf),
         "reached_compile": sum(r["reached_compile"] for r in vals),
         "first_compile_ok": sum(r["first_compile_ok"] for r in vals),
         "failures": dict(collections.Counter(r["failure"] for r in vals if r["failure"]).most_common()),
         "code_commits": dict(collections.Counter(r.get("code_commit") for r in vals)),
         "git_dirty": dict(collections.Counter(str(r.get("git_dirty")) for r in vals))}
    s["pdf_by_difficulty"] = {d: f"{sum(r['pdf'] for r in vals if r['difficulty'] == d)}/{sum(1 for r in vals if r['difficulty'] == d)}" for d in DIFFICULTIES}
    s["contract_pdf"] = {f: mean(r["contract"][f] for r in pdf if r["contract"]) for f in FIELDS}
    overall = [r["contract"]["overall"] for r in pdf if r["contract"]]
    s["contract_pdf_sd"] = round(statistics.stdev(overall), 3) if len(overall) > 1 else None
    s["contract_all_failures_zero"] = round(sum((r["contract"]["overall"] or 0) if (r["pdf"] and r["contract"]) else 0 for r in vals) / len(vals), 3)
    s["contract_pdf_by_difficulty"] = {d: mean(r["contract"]["overall"] for r in pdf if r["difficulty"] == d and r["contract"]) for d in DIFFICULTIES}
    comp = collections.defaultdict(lambda: [0, 0])
    for r in pdf:
        for cid, st in (r.get("component_status") or {}).items():
            comp[r["component_types"][cid]][1] += 1
            comp[r["component_types"][cid]][0] += st == "satisfied"
    s["components_pdf"] = {k: f"{a}/{b}" for k, (a, b) in sorted(comp.items())}
    words = [r for r in pdf if r["words"] is not None]
    s["words_median_by_difficulty"] = {d: (statistics.median([r["words"] for r in words if r["difficulty"] == d]) if any(r["difficulty"] == d for r in words) else None) for d in DIFFICULTIES}
    s["length_in_range"] = sum(r["min_w"] <= r["words"] <= r["max_w"] for r in words)
    s["length_below_min"] = sum(r["words"] < r["min_w"] for r in words)
    s["length_above_max"] = sum(r["words"] > r["max_w"] for r in words)
    s["tokens_median"] = statistics.median([r["tokens"] for r in vals if r["tokens"]]) if any(r["tokens"] for r in vals) else None
    s["tokens_total"] = sum(r["tokens"] or 0 for r in vals)
    s["tokens_per_pdf"] = round(s["tokens_total"] / len(pdf)) if pdf else None
    s["calls_mean"] = mean(r["calls"] for r in vals)
    s["elapsed_median_s"] = statistics.median([r["elapsed"] for r in vals if r["elapsed"]]) if any(r["elapsed"] for r in vals) else None
    s["defect_docs"] = {k: sum(1 for r in pdf if r["defects"] and r["defects"][k]) for k in ("markdown_lines", "markdown_bold", "unicode_math")}
    return s


def paired(a: dict, b: dict) -> dict:
    """b minus a over items where both produced a PDF; compile 2x2 counts."""
    both = [k for k in a if a[k]["pdf"] and b[k]["pdf"] and a[k]["contract"] and b[k]["contract"]]
    out = {"n_both_pdf": len(both)}
    for f in FIELDS:
        diffs = [b[k]["contract"][f] - a[k]["contract"][f] for k in both
                 if b[k]["contract"][f] is not None and a[k]["contract"][f] is not None]
        out[f"{f}_diff_mean"] = round(statistics.mean(diffs), 3) if diffs else None
        out[f"{f}_diff_ci95"] = boot_ci(diffs) if diffs else None
    only_a = sum(1 for k in a if a[k]["pdf"] and not b[k]["pdf"])
    only_b = sum(1 for k in a if b[k]["pdf"] and not a[k]["pdf"])
    out.update({"pdf_both": sum(1 for k in a if a[k]["pdf"] and b[k]["pdf"]), "pdf_only_a": only_a, "pdf_only_b": only_b,
                "pdf_neither": sum(1 for k in a if not a[k]["pdf"] and not b[k]["pdf"]),
                "mcnemar_p": mcnemar_exact(only_a, only_b)})
    return out


def main(argv) -> None:
    full, nov, single, out = (Path(a) for a in argv[1:5])
    items, order = load_items()
    R = {"Full": collect(full, "pipeline", items, order), "No-verifier": collect(nov, "pipeline", items, order),
         "Single-LLM": collect(single, "single", items, order)}
    S = {k: summarize(k, v) for k, v in R.items()}
    P = {"No-verifier -> Full": paired(R["No-verifier"], R["Full"]),
         "Single-LLM -> Full": paired(R["Single-LLM"], R["Full"]),
         "Single-LLM -> No-verifier": paired(R["Single-LLM"], R["No-verifier"])}
    S["single_status"] = dict(collections.Counter(r["status"] for r in R["Single-LLM"].values()))
    S["single_fence_stripped"] = sum(1 for r in R["Single-LLM"].values() if r.get("fence_stripped"))
    Path(out).write_text(json.dumps({"summary": S, "paired": P, "records": R}, indent=1, default=str))
    print(json.dumps({"summary": S, "paired": P}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv)
