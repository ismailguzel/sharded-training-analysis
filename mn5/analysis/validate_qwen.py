"""Check a complete MN5 27B run, keeping smoke and timing measurements separate."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(run, strategy, steps, world):
    job = run.parent
    nodes = (job / "nodes.txt").read_text().splitlines()
    require(len(set(nodes)) == len(nodes) == world // 4, "node inventory mismatch")
    with (job / "gpus.csv").open() as f:
        cards = [row for row in csv.reader(f, skipinitialspace=True)
                 if len(row) == 4 and row[1].startswith("GPU-")]
    require(len(cards) == len({r[1] for r in cards}) == world, "GPU count or UUID mismatch")
    for node in range(world // 4):
        local = [r for r in cards if r[0].split(":")[0].strip() == str(node)]
        require(len(local) == 4 and all("H100" in r[0] for r in local), "GPU layout mismatch")

    with (run / "train_log.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    require([r["event"] for r in records] == ["start", "mem_setup"] + ["iter"] * steps + ["done"],
            "incomplete or unexpected events")
    start, setup = records[:2]
    require(start["strategy"] == strategy and start["world"] == world, "unexpected strategy or world")
    cfg = start["cfg"]
    require(Path(cfg["model_name"]).name == "Qwen3.6-27B", "wrong model")
    expected = dict(seq_len=4096, micro_batch=1, grad_accum=8, iters=steps,
                    num_layers_override=None, activation_checkpointing=True, seed=1234,
                    warmup_iters=10 if steps == 80 else 0, profile_start=40, profile_end=50)
    for key, value in expected.items():
        require(cfg[key] == value, f"unexpected {key}")
    iters = records[2:-1]
    previous = 0
    for i, row in enumerate(iters):
        require(row["it"] == i and math.isfinite(row["loss"]), f"invalid iteration {i}")
        require(row["warmup"] == (i < expected["warmup_iters"]) and
                row["profiled"] == (40 <= i < 50), f"wrong window at step {i}")
        for k in ("sec", "mem_gb", "mem_reserved_gb"):
            require(math.isfinite(row[k]) and row[k] > 0, f"invalid {k} at step {i}")
        require(previous < row["start_unix_ns"] < row["end_unix_ns"], f"clock error at step {i}")
        previous = row["end_unix_ns"]
    summary = dict(job=job.name, strategy=strategy, world=world, steps=steps,
                   gpu_memory_mib=sorted({int(r[2].split()[0]) for r in cards}),
                   setup_rank0_gib=setup["peak_allocated_gb"],
                   allocated_rank0_gib=max(r["mem_gb"] for r in iters),
                   reserved_rank0_gib=max(r["mem_reserved_gb"] for r in iters),
                   last_loss=iters[-1]["loss"])
    if steps == 80:
        times = [r["sec"] for r in iters if not r["warmup"] and not r["profiled"]]
        require(len(times) == 60, "incorrect retained window")
        summary.update(retained=len(times), rank0_mean_seconds=mean(times))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("strategy")
    parser.add_argument("steps", type=int, choices=(3, 80))
    parser.add_argument("world", type=int, choices=(16, 32))
    args = parser.parse_args()
    print(json.dumps(validate(args.run, args.strategy, args.steps, args.world), indent=2))
