"""Reproduce the Nsight Systems comparisons for Qwen 9B and Gemma 12B."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARMS = ("L-E", "X-E", "L-D", "X-D")
METRICS = ("compute_s", "comm_total_s", "comm_overlapped_s", "comm_exposed_s", "idle_s", "window_s")


def read_files():
    if (HERE / "measurements.json").exists():
        files = {p.name: p.read_bytes() for p in HERE.iterdir() if p.is_file()}
    else:
        with ZipFile(HERE.parent / "shard-placement/nsight-mn5.zip") as z:
            files = {n: z.read(n) for n in z.namelist()}
    for line in files["SHA256SUMS"].decode().splitlines():
        digest, name = line.split()
        assert hashlib.sha256(files[name]).hexdigest() == digest, name
    return files


def check_groups(spec, cases):
    """Check rank order, replica sets and exact logical buffer lists by rank."""
    width = 4
    layouts = spec["mesh"]
    for layout in layouts.values():
        assert sorted(r for row in layout for r in row) == list(range(16))
    for case, data in cases.items():
        rows = layouts[case[0]]
        calls, sizes = Counter(), Counter()
        assert len(data["groups"]) == len(data["audits"]) == 16
        for rank, (row, column) in enumerate(data["groups"]):
            assert row in rows and len(row) == width
            assert column == [r[row.index(rank)] for r in rows]
            assert len({r // 4 for r in row}) == width // 4 * (2 if case.startswith("X") else 1)
            if "L-E" in cases:
                assert set(column) == set(cases["L-E"]["groups"][rank][1])
            audit = data["audits"][rank]
            assert len(audit) == 8
            for i, events in enumerate(audit):
                expected = {"all_gather_into_tensor", "reduce_scatter_tensor"}
                if case.endswith("E") or i == 7:
                    expected.add("all_reduce")
                assert {e[0] for e in events} == expected
                for op, size, dtype, count in events:
                    assert size > 0 and count > 0 and dtype.startswith("torch.")
                    calls[op] += count
                    sizes[op] += count * size
        if "reference" in data:
            assert calls == data["reference"]["logical_calls_sum_over_ranks_in_audited_step"]
            assert sizes == data["reference"]["logical_buffer_bytes_sum_over_ranks_in_audited_step"]
        assert data["audits"] == cases["L" + case[1:]]["audits"]
    print("Replica calls and decimal GB by policy", end="")
    for case in ("L-E", "L-D"):
        events = [e for rank in cases[case]["audits"] for step in rank for e in step if e[0] == "all_reduce"]
        print(f"  {case[-1]} {sum(e[3] for e in events)} {sum(e[1]*e[3] for e in events)/1e9:.6f}", end="")
    print()


def profile_row(label, cases):
    exposure = [cases[c]["profiled_rank_mean_seconds_per_step"]["comm_exposed_s"] for c in ARMS]
    le, xe, ld, xd = exposure
    a, b = xe - le, xd - ld

    def interaction(field):
        le, xe, ld, xd = [cases[c]["profiled_rank_mean_seconds_per_step"][field] for c in ARMS]
        return (xd - ld) - (xe - le)

    union = interaction("comm_total_s")
    overlap = interaction("comm_overlapped_s")
    assert math.isclose(union - overlap, b - a, abs_tol=1e-10)
    values = exposure + [a, b, union, overlap, b - a]
    print(label, " ".join(f"{v:.3f}" for v in values))
    return [label] + [f"{v:.9f}" for v in values]


def trace_summary(data):
    traces = data["traces"]
    assert len(traces) == 16
    for r in traces:
        assert r["n_compute_kernels"] > 0 and r["n_comm_kernels"] > 0
        assert all(math.isfinite(r[m]) and r[m] >= 0 for m in METRICS)
        assert math.isclose(r["comm_total_s"], r["comm_overlapped_s"] + r["comm_exposed_s"])
        assert math.isclose(r["window_s"], r["compute_s"] + r["comm_exposed_s"] + r["idle_s"])
    averaged = {k: mean(r[k] for r in traces) / 2 for k in METRICS}
    ref = data["reference"]
    assert ref["profiled_steps"] == [5, 6]
    assert all(math.isclose(v, ref["profiled_rank_mean_seconds_per_step"][k], rel_tol=1e-12)
               for k, v in averaged.items())
    return {"profiled_rank_mean_seconds_per_step": averaged}


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    files = read_files()
    specs = json.loads(files["designs.json"])
    records = json.loads(files["measurements.json"])
    assert specs.keys() == records.keys() == json.loads(files["launch_digests.json"]).keys()
    assert set(records) == {"qwen9-4096-profile-1", "qwen9-4096-profile-2", "gemma12-4096-profile-1", "gemma12-4096-profile-2"}
    for model in ("qwen9", "gemma12"):
        first, second = (model + "-4096-profile-" + str(i) for i in (1, 2))
        assert specs[first]["order"] == specs[second]["order"][::-1]
        for i, key in enumerate((first, second), start=1):
            assert specs[key]["layout"] == i
            pairs = sorted({tuple(sorted({r // 4 for r in g})) for g in specs[key]["mesh"]["X"]})
            assert pairs == {1: [(0, 1), (2, 3)], 2: [(0, 2), (1, 3)]}[i]
        for arm in ARMS:
            assert records[first][arm]["audits"] == records[second][arm]["audits"]
    reference = json.loads(files["qwen2048.json"])
    assert reference["sequence_length"] == 2048 and reference["gpus"] == 16
    print("Exposed seconds per step: L-E X-E L-D X-D X-L(E) X-L(D), interactions for NCCL, overlap, exposure")
    rows = [profile_row("qwen9-2048-profile-2", reference["cases"])]
    for label, cases in records.items():
        spec = specs[label]
        assert spec["complete"] and set(cases) == set(ARMS) and spec["order"] == list(cases)
        assert spec["profiled_steps"] == [5, 6] and spec["collective_audit_step"] == 7
        check_groups(spec, cases)
        rows.append(profile_row(label, {c: trace_summary(v) for c, v in cases.items()}))
    assert rows == list(csv.reader(files["exposure.csv"].decode().splitlines()))[1:]
    print("Verified 256 rank summaries at 4,096 tokens and five allocation-level exposure contrasts.")


if __name__ == "__main__":
    main()
