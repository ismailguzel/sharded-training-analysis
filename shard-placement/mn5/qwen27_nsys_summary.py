import json
import math
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from overlap_from_nsys import analyze_rank


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_trace(trace):
    result = analyze_rank(str(trace))
    require(result["n_comm_kernels"] > 0 and result["n_compute_kernels"] > 0, f"Incomplete trace: {trace}")
    with sqlite3.connect(trace) as con:
        columns = {row[1] for row in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        name = "demangledName" if "demangledName" in columns else "shortName"
        rows = con.execute(f"""
            SELECT s.value, count(*), sum(k.end - k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.{name} = s.id
            WHERE lower(s.value) LIKE '%nccl%'
            GROUP BY s.value
        """).fetchall()
    collective_counts = Counter()
    collective_times = Counter()
    for kernel, count, duration in rows:
        match = re.search(r"allgather|reducescatter|allreduce|broadcast", kernel, re.IGNORECASE)
        label = match.group().lower() if match else "other_or_unidentified"
        collective_counts[label] += count
        collective_times[label] += duration / 1e9
    result.update(collective_counts=dict(collective_counts), collective_kernel_s=dict(collective_times))
    return result


def summarize_run(out):
    records = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    require([r["event"] for r in records] == ["start", "mem_setup"] + ["iter"] * 13 + ["done"],
            f"Training did not complete: {out}")
    start = records[0]
    cfg = start["cfg"]
    expected = dict(seq_len=4096, micro_batch=1, grad_accum=8, iters=13, warmup_iters=10,
                    profile_start=10, profile_end=12, num_layers_override=None,
                    activation_checkpointing=True, seed=1234)
    require(start["world"] == 16 and start["strategy"] == out.name, f"Unexpected strategy or world: {out}")
    require(all(cfg[k] == v for k, v in expected.items()), f"Unexpected model settings: {out}")
    require(Path(cfg["model_name"]).name == "Qwen3.6-27B", f"Unexpected model: {out}")
    for i, row in enumerate(records[2:-1]):
        require(row["it"] == i and row["profiled"] == (10 <= i < 12) and row["warmup"] == (i < 10)
                and math.isfinite(row["loss"]) and math.isfinite(row["sec"]) and row["sec"] > 0,
                f"Invalid step {i}: {out}")
    ranks = [json.loads((out / f"nsys_rank{i}.json").read_text()) for i in range(16)]
    keys = ("window_s", "compute_s", "comm_total_s", "comm_overlapped_s", "comm_exposed_s",
            "overlap_efficiency", "idle_s", "n_comm_kernels", "n_compute_kernels")
    return {
        "steps_profiled": [10, 11],
        "profiled_rank0_seconds": [row["sec"] for row in records[2:-1] if row["profiled"]],
        "rank_mean": {key: mean(r[key] for r in ranks) for key in keys},
        "ranks": ranks,
    }


def main(path):
    if path.suffix == ".sqlite":
        return summarize_trace(path)
    require(len(set((path / "nodes.txt").read_text().splitlines())) == 4, "Expected four distinct nodes")
    return {strategy: summarize_run(path / strategy) for strategy in ("s2_zero3_nooverlap", "s1_zero3")}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
