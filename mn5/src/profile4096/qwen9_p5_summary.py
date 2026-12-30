"""Verify the four P5 traces and compare logical collective counts."""

from collections import defaultdict
import argparse
import json
from pathlib import Path
from statistics import mean


def assert_valid(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(root, layout=2, length=2048):
    cases = ("L-E", "X-E", "L-D", "X-D")
    training = {case: json.loads((root / case / "training.json").read_text()) for case in cases}
    rank_map = training["L-E"]["rank_map"]
    assert_valid(len(rank_map) == len({item["uuid"] for item in rank_map}) == 16, "Expected 16 GPUs")
    nodes = {item["rank"]: item["node"] for item in rank_map}
    assert_valid(len(set(nodes.values())) == 4, "Expected four nodes")
    ranks_by_case = {}
    results = {}
    for case, data in training.items():
        assert_valid(data["case"] == case and data["layout_block"] == layout and data["sequence_length"] == length
                     and data["gradient_accumulation"] == 8 and data["rank_map"] == rank_map,
                     f"Protocol or GPU assignment changed in {case}")
        profiled = data["profiled_steps"]
        assert_valid(profiled == [5, 6] and data["collective_audit_step"] == 7, f"Unexpected windows in {case}")
        ranks = {r["rank"]: r for r in data["ranks"]}
        assert_valid(set(ranks) == set(range(16)), f"Incomplete ranks in {case}")
        ranks_by_case[case] = ranks
        counts = defaultdict(int)
        byte_totals = defaultdict(int)
        for rank in ranks.values():
            shard = rank["shard_group"]
            replica = rank["replica_group"]
            assert_valid(len(shard) == len(replica) == 4 and len({nodes[x] for x in shard}) == (1 if case[0] == "L" else 2),
                         f"Incorrect shard/replica group in {case} rank {rank['rank']}")
            assert_valid([s["step"] for s in rank["steps"]] == list(range(8))
                         and len(rank["audited_collectives"]) == 8, f"Incomplete steps in {case}")
            for micro, events in enumerate(rank["audited_collectives"]):
                calls = {e["operation"] for e in events}
                required = {"all_gather_into_tensor", "reduce_scatter_tensor"}
                if case.endswith("-E") or micro == 7:
                    required.add("all_reduce")
                assert_valid(calls == required, f"Unexpected collectives in {case} rank {rank['rank']} micro {micro}")
                for event in events:
                    kind = event["operation"]
                    counts[kind] += event["calls"]
                    byte_totals[kind] += event["calls"] * event["buffer_bytes"]

        traces = [json.loads((root / case / f"nsys_rank{i}.json").read_text()) for i in range(16)]
        assert_valid(all(r["n_comm_kernels"] and r["n_compute_kernels"] for r in traces), f"Incomplete trace in {case}")
        metrics = ("window_s", "compute_s", "comm_total_s", "comm_overlapped_s", "comm_exposed_s", "idle_s")
        results[case] = {"profiled_steps": profiled, "profiled_rank_mean_seconds_per_step": {
            field: mean(r[field] for r in traces) / len(profiled) for field in metrics},
            "logical_calls_sum_over_ranks_in_audited_step": dict(counts),
            "logical_buffer_bytes_sum_over_ranks_in_audited_step": dict(byte_totals)}

    equal = {}
    for sync in ("E", "D"):
        left, right = ranks_by_case[f"L-{sync}"], ranks_by_case[f"X-{sync}"]
        assert_valid(all(set(left[i]["replica_group"]) == set(right[i]["replica_group"]) for i in left),
                     f"Replica membership changed between L and X for {sync}")
        equal[sync] = all(left[i]["audited_collectives"] == right[i]["audited_collectives"] for i in left)
    return {"job": root.name, "case_order": (root / "order.txt").read_text().splitlines(),
            "equal_logical_collectives_between_placements": equal, "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--layout-block", type=int, default=2)
    parser.add_argument("--length", type=int, default=2048)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.layout_block, args.length), indent=2, allow_nan=False))
