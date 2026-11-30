"""Run ``scripts/run_full_pipeline.py``'s own ``main()`` over one shard of a
dataset: the items whose global index ``% nshards == shard``.

Usage (one process per shard, all against the same vLLM server):

    python scripts/run_sharded_batch.py SHARD NSHARDS --dataset ... --out-dir ... [any run_full_pipeline option]

Request ids keep the GLOBAL index (``<sample_id>/sample_<idx>``), exactly as
``run_batch`` names them, so the shards' outputs merge into one batch
directory. Every pipeline option is the CLI's own; this wrapper only changes
which items a process takes. This is the launcher the 2026-11-27/29 full
runs used (then kept in a session scratchpad), committed for G4 so the
frozen run can be reproduced from the repository alone.

Note: ``run_full_pipeline.main()`` appends a batch timestamp (``%m%d%H%M``)
to ``--out-dir``; shards started in the same minute share one directory.
"""

import json
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import scripts.run_full_pipeline as R  # noqa: E402


def main() -> None:
    shard, nshards = int(sys.argv[1]), int(sys.argv[2])
    rest = sys.argv[3:]

    def sharded_run_batch(pipeline, dataset_path, iterations):
        items = [json.loads(line) for line in open(dataset_path, encoding="utf-8") if line.strip()]
        for index, item in enumerate(items):
            if index % nshards != shard:
                continue
            request_id = f"{item.get('sample_id')}/sample_{index:03d}"
            try:
                benchmark_item = R.BenchmarkItem.model_validate(item)
            except Exception:  # noqa: BLE001 -- same tolerance as run_batch
                benchmark_item = None
            try:
                pipeline.run(user_query=R.build_user_query(item), request_id=request_id,
                             iterations=iterations, benchmark_item=benchmark_item)
            except Exception as exc:  # noqa: BLE001 -- one item's failure must not stop the shard
                print(f"[Batch] Error at index {index} ({request_id}): {exc}")
                traceback.print_exc()
            print(f"[Shard {shard}] DONE {index} {request_id}", flush=True)

    R.run_batch = sharded_run_batch
    sys.argv = ["run_full_pipeline.py"] + rest
    R.main()


if __name__ == "__main__":
    main()
