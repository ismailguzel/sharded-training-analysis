"""Freeze orders and validate the supplementary timing blocks."""

import argparse
import json
import math
from pathlib import Path


def design(family, gpus, block):
    if gpus == 8 and family in ("qwen9", "gemma12"):
        orders = (("FSDP2", "L-E", "L-D"), ("L-E", "L-D", "FSDP2"),
                  ("FSDP2", "L-D", "L-E"), ("L-D", "L-E", "FSDP2"))
        mesh = {"L": [list(range(4)), list(range(4, 8))]}
    elif gpus == 16 and family == "qwen27":
        orders = (("L-E", "X-D", "L-D", "X-E"), ("X-D", "X-E", "L-E", "L-D"),
                  ("L-D", "L-E", "X-E", "X-D"), ("X-E", "L-D", "X-D", "L-E"))
        nodes = (0, 1, 2, 3) if block < 3 else (0, 2, 1, 3)
        slots = [4 * node + local for node in nodes for local in range(4)]
        local = [slots[:8], slots[8:]]
        crossed = [row[:] for row in local]
        for column in (2, 3, 6, 7):
            crossed[0][column], crossed[1][column] = crossed[1][column], crossed[0][column]
        mesh = {"L": local, "X": crossed}
    elif gpus in (16, 32, 64, 128) and family == "gemma31":
        orders = (("FSDP2", "HSDP8-E"), ("HSDP8-E", "FSDP2"),
                  ("HSDP8-E", "FSDP2"), ("FSDP2", "HSDP8-E"))
        mesh = {}
    else:
        raise ValueError("Unsupported model and allocation")
    return {"family": family, "gpus": gpus, "block": block, "order": orders[block - 1], "hsdp4": mesh,
            "sequence_length": 4096, "warmup": 10, "measured": 30, "audit_collectives": family == "qwen27"}


def validate(root):
    spec = json.loads((root / "design.json").read_text())
    cases, gpus = spec["order"], spec["gpus"]
    statuses = (root / "case-status.tsv").read_text().splitlines()[1:]
    if statuses != [case + "\tPASS" for case in cases]:
        raise ValueError("One or more conditions did not complete")
    result, rank_maps, records = {}, [], {}
    for case in cases:
        data = json.loads((root / f"{case}.json").read_text())
        details = data["results"]
        rank_map = data["rank_map"]
        if data["status"] != "PASS" or (details["block"], details["case"], details["seq_len"],
                                       details["warmup"], details["measured"]) != (spec["block"], case, 4096, 10, 30):
            raise ValueError(f"Invalid timing metadata for {case}")
        if len({r["uuid"] for r in rank_map}) != gpus or len({r["node"] for r in rank_map}) != gpus // 4:
            raise ValueError(f"Unexpected GPU allocation for {case}")
        rank_maps.append(rank_map)
        ranks = {r["rank"]: r for r in details["ranks"]}
        if sorted(ranks) != list(range(gpus)) or not all(
            len(r["seconds"]) == len(r["loss_and_norm"]) == 40
            and all(math.isfinite(x) and x > 0 for x in r["seconds"])
            for r in ranks.values()
        ):
            raise ValueError(f"Incomplete rank timings for {case}")
        step_max = [max(r["seconds"][i] for r in ranks.values()) for i in range(10, 40)]
        if step_max != details["max_rank_seconds"] or not math.isclose(sum(step_max) / 30, details["mean_seconds"]):
            raise ValueError(f"Inconsistent timing summary for {case}")
        records[case] = ranks
        result[case] = {"seconds": details["mean_seconds"],
                        "peak_gib": max(r["train_peak_bytes"] for r in ranks.values()) / 2**30}
    if any(r != rank_maps[0] for r in rank_maps):
        raise ValueError("Accelerator assignments changed within the allocation")
    summary = {"family": spec["family"], "gpus": gpus, "block": spec["block"], "order": cases, "cases": result}
    if spec["audit_collectives"]:
        nodes = {r["rank"]: r["node"] for r in rank_maps[0]}
        equal = {}
        for case, ranks in records.items():
            for r in ranks.values():
                audit = r["audited_collectives"]
                if len(r["shard_group"]) != 8 or len(r["replica_group"]) != 2 or len(audit) != 8:
                    raise ValueError(f"Unverified groups or microsteps in {case}")
                if len({nodes[x] for x in r["shard_group"]}) != (2 if case[0] == "L" else 4):
                    raise ValueError(f"Unverified placement in {case}")
                for i, events in enumerate(audit):
                    required = {"reduce_scatter_tensor", "all_gather_into_tensor"}
                    if case.endswith("E") or i == 7:
                        required.add("all_reduce")
                    if {event[0] for event in events} != required:
                        raise ValueError(f"Unexpected collective operations in {case} microstep {i}")
        for sync in ("E", "D"):
            left, right = records[f"L-{sync}"], records[f"X-{sync}"]
            if any(set(left[i]["replica_group"]) != set(right[i]["replica_group"]) for i in left):
                raise ValueError("Replica group membership changed across placement")
            equal[sync] = all(left[i]["audited_collectives"] == right[i]["audited_collectives"] for i in left)
        summary["equal_logical_collective_buffers_by_policy"] = equal
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    create = sub.add_parser("design")
    create.add_argument("family")
    create.add_argument("gpus", type=int)
    create.add_argument("block", type=int, choices=range(1, 5))
    check = sub.add_parser("validate")
    check.add_argument("root", type=Path)
    args = parser.parse_args()
    data = validate(args.root) if args.operation == "validate" else design(args.family, args.gpus, args.block)
    print(json.dumps(data, indent=2, allow_nan=False))
