"""Breakdowns of one judge's semantic contract results over the benchmark (2026-12-05).

    python scripts/analyze_semantic_judge.py OUT_JSON JUDGE_DIR \\
        --baseline outputs/baseline_comparison_1203.json

``JUDGE_DIR`` holds ``<condition>/<sample_id>.json`` (``judge_semantic_contract.py``)
for the conditions ``full``, ``noverif`` and ``single``. ``--baseline`` is the
per-document record of ``compare_baseline_conditions.py`` (PDF, deterministic
contract scores, difficulty). Reported, for all items and for the non-dev items
(the prompt was tuned on dev):

- coverage: documents judged, documents without a body, PDFs;
- mean scores per condition, by difficulty and by domain;
- paired differences (bootstrap CI) on documents both conditions have, and on
  documents both compiled to a PDF (the subset of the 2026-12-03 comparison);
- judge vs deterministic contract: per-document Spearman correlation of
  SEC-POINT with the deterministic ``required_sections`` score;
- where the failures are: SEC-POINT fail rate by section, SEC-PURPOSE fails by
  section, DOC-ALIGN fails by checklist kind, points passed elsewhere (R3);
- within No-verifier and Single-LLM, documents with and without a PDF.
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

from src.evaluation.schemas import SemanticContractResult  # noqa: E402

DEV = ROOT / "dataset2/long_benchmark/dev_debug.jsonl"
CONDITIONS = {"full": "Full", "noverif": "No-verifier", "single": "Single-LLM"}
FIELDS = ["sec_point", "sec_purpose", "dep_cons", "doc_alignment", "overall"]
DIFFICULTIES = ("basic", "intermediate", "advanced", "extreme")
DOMAINS = ("math", "stats_ml", "sci_eng", "fin_econ")


def domain(sample_id: str) -> str:
    return next((d for d in DOMAINS if sample_id.startswith(d + "_")), "other")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def boot_ci(diffs, n=5000, seed=0):
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return [round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)]


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    try:
        return round(statistics.correlation(rx, ry), 3)
    except statistics.StatisticsError:
        return None


def load(judge_dir: Path):
    out = {}
    for cond in CONDITIONS:
        docs = {}
        for path in sorted((judge_dir / cond).glob("*.json")):
            if path.name == "run_config.json":
                continue
            docs[path.stem] = SemanticContractResult.model_validate_json(path.read_text())
        out[cond] = docs
    return out


def judged(docs):
    """Documents with a body (no ``errors``)."""
    return {s: r for s, r in docs.items() if not r.errors}


def scores(docs, ids):
    return {f: mean(getattr(docs[s], f) for s in ids) for f in FIELDS} | {"n": len(ids)}


def paired(a, b, ids):
    out = {"n": len(ids)}
    for f in FIELDS:
        diffs = [getattr(b[s], f) - getattr(a[s], f) for s in ids
                 if getattr(a[s], f) is not None and getattr(b[s], f) is not None]
        out[f] = {"mean_diff": round(statistics.mean(diffs), 3) if diffs else None, "ci95": boot_ci(diffs), "n": len(diffs)}
    return out


def failures(docs, ids):
    point = collections.defaultdict(lambda: [0, 0])  # section -> [fail, decided]
    purpose = collections.Counter()
    align = collections.Counter()
    align_n = collections.Counter()
    cons = [0, 0]
    elsewhere = na = unknown = 0
    for s in ids:
        for j in docs[s].judgments:
            v = j.verdict.value
            if v == "unknown":
                unknown += 1
                continue
            if v == "n/a":
                na += 1
                continue
            if j.criterion_id == "SEC-POINT":
                sec = j.target_id.split("#")[0]
                point[sec][1] += 1
                point[sec][0] += v == "fail"
                elsewhere += j.elsewhere
            elif j.criterion_id == "SEC-PURPOSE":
                purpose[j.target_id] += v == "fail"
            elif j.criterion_id == "DOC-ALIGN":
                kind = j.target_id.split("#")[0]
                align_n[kind] += 1
                align[kind] += v == "fail"
            elif j.criterion_id == "DEP-CONS":
                cons[1] += 1
                cons[0] += v == "fail"
    top = sorted(((sec, f, n) for sec, (f, n) in point.items() if n >= 10), key=lambda x: -x[1] / x[2])[:10]
    return {
        "sec_point_fail_by_section_top": [{"section": s, "fail": f, "decided": n, "rate": round(f / n, 3)} for s, f, n in top],
        "sec_point_failed_points": sum(f for f, _ in point.values()),
        "sec_point_decided": sum(n for _, n in point.values()),
        "sec_point_passed_elsewhere": elsewhere,
        "sec_purpose_fail_by_section": {k: v for k, v in purpose.most_common(10) if v},
        "doc_align_fail_by_kind": {k: f"{align[k]}/{align_n[k]}" for k in sorted(align_n)},
        "dep_cons_fail": f"{cons[0]}/{cons[1]}",
        "n/a": na, "unknown": unknown,
    }


def analyse(data, records, ids_filter):
    ids_of = {c: sorted(s for s in judged(d) if ids_filter(s)) for c, d in data.items()}
    rep = {"coverage": {}, "scores": {}, "by_difficulty": {}, "by_domain": {}, "paired_all": {}, "paired_both_pdf": {},
           "judge_vs_deterministic": {}, "failures": {}, "pdf_vs_no_pdf": {}}
    for c, d in data.items():
        rec = records[CONDITIONS[c]]
        ids = ids_of[c]
        everything = [s for s in d if ids_filter(s)]
        rep["coverage"][c] = {"files": len(everything), "judged": len(ids),
                              "no_body": len(everything) - len(ids), "judged_with_pdf": sum(rec[s]["pdf"] for s in ids)}
        rep["scores"][c] = scores(d, ids)
        rep["by_difficulty"][c] = {k: scores(d, [s for s in ids if rec[s]["difficulty"] == k]) for k in DIFFICULTIES}
        rep["by_domain"][c] = {k: scores(d, [s for s in ids if domain(s) == k]) for k in DOMAINS}
        xs, ys = [], []
        for s in ids:
            det = (rec[s].get("contract") or {}).get("required_sections")
            if det is not None and d[s].sec_point is not None:
                xs.append(d[s].sec_point)
                ys.append(det)
        rep["judge_vs_deterministic"][c] = {"n": len(xs), "spearman_sec_point_vs_required_sections": spearman(xs, ys),
                                             "judge_mean": mean(xs), "deterministic_mean": mean(ys)}
        rep["failures"][c] = failures(d, ids)
        if c != "full":
            rep["pdf_vs_no_pdf"][c] = {"pdf": scores(d, [s for s in ids if rec[s]["pdf"]]),
                                       "no_pdf": scores(d, [s for s in ids if not rec[s]["pdf"]])}
    names = list(data)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            common = sorted(set(ids_of[x]) & set(ids_of[y]))
            rep["paired_all"][f"{x} -> {y}"] = paired(data[x], data[y], common)
            both = [s for s in common if records[CONDITIONS[x]][s]["pdf"] and records[CONDITIONS[y]][s]["pdf"]]
            rep["paired_both_pdf"][f"{x} -> {y}"] = paired(data[x], data[y], both)
    return rep


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("judge", type=Path)
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/baseline_comparison_1203.json")
    args = parser.parse_args(argv)

    dev = {json.loads(line)["sample_id"] for line in DEV.read_text().splitlines() if line.strip()}
    records = json.loads(args.baseline.read_text())["records"]
    data = load(args.judge)
    report = {"judge_dir": str(args.judge),
              "all": analyse(data, records, lambda s: True),
              "nondev": analyse(data, records, lambda s: s not in dev)}
    usage = collections.Counter()
    for d in data.values():
        for r in d.values():
            usage.update(r.usage)
    report["usage"] = dict(usage)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
