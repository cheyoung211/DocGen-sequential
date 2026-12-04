"""Summarize LLM-judged contract satisfaction (2026-12-04).

    python scripts/summarize_semantic_judge.py OUT_JSON JUDGE_DIR [JUDGE_DIR ...] \\
        --run full=outputs/g4_refreeze_12031059 --run noverif=outputs/baseline_noverif_12031326 \\
        --run single=outputs/baseline_single_1203

Each JUDGE_DIR holds ``<condition>/<sample_id>.json`` written by
``judge_semantic_contract.py``. Reported per judge and condition:

- scores: mean over judged documents of each criterion's pass share;
- judge health: invalid samples (no verdict, or a required quote not found in
  the text), unknown targets (tie or no valid sample), unanimity (share of
  decided targets whose valid samples all agree), truncated/unparsed answers;
- paired differences between conditions on documents both have (bootstrap CI);
- SEC-POINT against the deterministic keyword check (``_point_is_evidenced``
  on the matched section), so the cases where the keyword check passes a
  point the judge fails (and the reverse) are counted; needs ``--run``;
- with two or more judges: agreement and Cohen's kappa per criterion on
  targets both decided.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset.schemas import BenchmarkItem  # noqa: E402
from src.evaluation.metrics.contract_satisfaction import _point_is_evidenced  # noqa: E402
from src.evaluation.metrics.contract_semantic import SCORE_FIELD  # noqa: E402
from src.evaluation.metrics.contract_tex import document_body, expand_source, match_sections, split_sections  # noqa: E402
from src.evaluation.schemas import SemanticContractResult  # noqa: E402

BENCH = ROOT / "dataset2/long_benchmark/benchmark_v2_long.jsonl"
FIELDS = list(SCORE_FIELD.values()) + ["overall"]


def load(judge_dir: Path):
    out = {}
    for cond_dir in sorted(p for p in judge_dir.iterdir() if p.is_dir()):
        docs = {}
        for path in sorted(cond_dir.glob("*.json")):
            if path.name == "run_config.json":
                continue
            docs[path.stem] = SemanticContractResult.model_validate_json(path.read_text())
        out[cond_dir.name] = docs
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def boot_ci(diffs, n=5000, seed=0):
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)


def health(docs) -> dict:
    samples = invalid = targets = unknown = unanimous = decided = elsewhere = 0
    usage = collections.Counter()
    per = collections.Counter()
    for r in docs.values():
        usage.update(r.usage)
        for j in r.judgments:
            if not j.samples and j.verdict.value == "fail":
                per["no_call"] += 1
                continue
            targets += 1
            samples += len(j.samples)
            invalid += sum(1 for s in j.samples if not s.valid)
            if j.verdict.value == "unknown":
                unknown += 1
                per[f"unknown:{j.criterion_id}"] += 1
                continue
            if j.verdict.value == "n/a":
                per[f"n/a:{j.criterion_id}"] += 1
            decided += 1
            # the deciding phase's samples: the last n (whole-document answer for retried points)
            n = r.judge.n_samples
            valid = [s.verdict for s in j.samples[-n:] if s.valid]
            unanimous += len(set(valid)) == 1
            elsewhere += j.elsewhere
    return {"docs": len(docs), "targets_called": targets, "samples": samples,
            "invalid_sample_rate": round(invalid / samples, 3) if samples else None,
            "unknown_rate": round(unknown / targets, 3) if targets else None,
            "unanimous_rate": round(unanimous / decided, 3) if decided else None,
            "points_passed_elsewhere": elsewhere, "breakdown": dict(per),
            "errors": sum(len(r.errors) for r in docs.values()), "usage": dict(usage)}


def scores(docs) -> dict:
    return {f: mean(getattr(r, f) for r in docs.values()) for f in FIELDS}


def paired(a, b) -> dict:
    common = sorted(set(a) & set(b))
    out = {"n": len(common)}
    for f in FIELDS:
        diffs = [getattr(b[s], f) - getattr(a[s], f) for s in common
                 if getattr(a[s], f) is not None and getattr(b[s], f) is not None]
        out[f] = {"mean_diff": round(statistics.mean(diffs), 3) if diffs else None, "ci95": boot_ci(diffs), "n": len(diffs)}
    return out


def lexical_vs_judge(docs, run: Path, items, index) -> dict:
    """Per SEC-POINT target: keyword check on the matched section vs the
    judge's section answer and its final verdict."""
    table = collections.Counter()
    for sid, r in docs.items():
        item = items[sid]
        body = document_body(expand_source(run / sid / f"sample_{index[sid]:03d}"))
        sections = split_sections(body)
        matches = match_sections(sections, item)
        verdicts = {j.target_id: j for j in r.judgments if j.criterion_id == "SEC-POINT"}
        for req in item.required_sections:
            at = matches[req.section_id][0]
            for n, point in enumerate(req.required_points, start=1):
                j = verdicts.get(f"{req.section_id}#p{n}")
                if j is None or at is None:
                    continue
                lexical = "pass" if _point_is_evidenced(point, sections[at][1].casefold()) else "fail"
                if "section_pass" in j.votes:
                    section_judge = "pass" if j.votes["section_pass"] > j.votes["section_fail"] else \
                        "fail" if j.votes["section_fail"] > j.votes["section_pass"] else "unknown"
                else:
                    section_judge = j.verdict.value
                table[f"lexical_{lexical}/judge_section_{section_judge}"] += 1
                table[f"lexical_{lexical}/judge_final_{j.verdict.value}"] += 1
    return dict(sorted(table.items()))


def kappa(pairs) -> dict:
    n = len(pairs)
    if not n:
        return {"n": 0}
    agree = sum(1 for a, b in pairs if a == b) / n
    pa = sum(1 for a, _ in pairs if a == "pass") / n
    pb = sum(1 for _, b in pairs if b == "pass") / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    k = (agree - expected) / (1 - expected) if expected < 1 else None
    return {"n": n, "agreement": round(agree, 3), "kappa": round(k, 3) if k is not None else None,
            "pass_rate": [round(pa, 3), round(pb, 3)]}


def between_judges(a, b) -> dict:
    out = {}
    for cond in sorted(set(a) & set(b)):
        per = collections.defaultdict(list)
        for sid in set(a[cond]) & set(b[cond]):
            va = {(j.criterion_id, j.target_id): j.verdict.value for j in a[cond][sid].judgments if j.samples}
            vb = {(j.criterion_id, j.target_id): j.verdict.value for j in b[cond][sid].judgments if j.samples}
            for key in set(va) & set(vb):
                if va[key] in ("pass", "fail") and vb[key] in ("pass", "fail"):
                    per[key[0]].append((va[key], vb[key]))
        out[cond] = {c: kappa(p) for c, p in sorted(per.items())}
        out[cond]["all"] = kappa([x for p in per.values() for x in p])
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("judges", nargs="+", type=Path)
    parser.add_argument("--run", action="append", default=[], help="condition=run_dir, for the keyword comparison")
    args = parser.parse_args(argv)

    raw = [json.loads(line) for line in BENCH.read_text().splitlines() if line.strip()]
    items = {r["sample_id"]: BenchmarkItem.model_validate(r) for r in raw}
    index = {r["sample_id"]: i for i, r in enumerate(raw)}
    runs = dict(spec.split("=", 1) for spec in args.run)

    data = {j.name: load(j) for j in args.judges}
    report = {}
    for judge, conds in data.items():
        rep = {"scores": {c: scores(d) for c, d in conds.items()}, "health": {c: health(d) for c, d in conds.items()}}
        names = list(conds)
        rep["paired"] = {f"{x} -> {y}": paired(conds[x], conds[y]) for i, x in enumerate(names) for y in names[i + 1:]}
        rep["lexical_vs_judge"] = {c: lexical_vs_judge(d, Path(runs[c]), items, index) for c, d in conds.items() if c in runs}
        report[judge] = rep
    names = list(data)
    report["between_judges"] = {f"{x} vs {y}": between_judges(data[x], data[y]) for i, x in enumerate(names) for y in names[i + 1:]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
