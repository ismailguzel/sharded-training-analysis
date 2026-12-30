"""Reproduce the paired MN5 Qwen 27B comparisons at 4,096 tokens."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, mean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
def read_files():
    if (HERE / "measurements.json").exists():
        files = {p.name: p.read_bytes() for p in HERE.iterdir() if p.is_file()}
    else:
        with ZipFile(HERE.parent / "shard-placement/qwen27-paired.zip") as z:
            files = {n: z.read(n) for n in z.namelist()}
    for line in files["SHA256SUMS"].decode().splitlines():
        digest, name = line.split()
        assert hashlib.sha256(files[name]).hexdigest() == digest, name
    return files


def check_groups(spec, cases, width):
    """Check rank order, replica sets and exact logical buffer lists by rank."""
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
        assert data["audits"] == cases["L" + case[1:]]["audits"]
    if spec["complete"]:
        print("Replica calls and decimal GB by policy", end="")
        for case in ("L-E", "L-D"):
            events = [e for rank in cases[case]["audits"] for step in rank for e in step if e[0] == "all_reduce"]
            print(f"  {case[-1]} {sum(e[3] for e in events)} {sum(e[1]*e[3] for e in events)/1e9:.6f}", end="")
        print()


def effect(label, ratios):
    pct = [100 * (r - 1) for r in ratios]
    print(label, "change, min, max (%), negative blocks, block effects",
          *(f"{p:+.4f}" for p in (100 * (geometric_mean(ratios) - 1), min(pct), max(pct))),
          f"{sum(p < 0 for p in pct)}/{len(pct)}", [round(x, 4) for x in pct])


def paired(name, blocks, pairs):
    print(name, "geometric mean s, input tokens/s, peak GiB")
    for key in blocks[0]:
        t = geometric_mean(b[key][0] for b in blocks)
        print(key, f"{t:.3f} {16 * 4096 * 8 / t:.0f} {max(b[key][1] for b in blocks):.2f}")
    contrasts = []
    for a, b in pairs:
        ratios = [row[a][0] / row[b][0] for row in blocks]
        contrasts.append(ratios)
        effect(a + "/" + b, ratios)
    effect("Second ratio / first ratio", [b / a for a, b in zip(*contrasts, strict=True)])


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    files = read_files()
    specs = json.loads(files["designs.json"])
    records = json.loads(files["measurements.json"])
    assert records.keys() == specs.keys()
    m27, wiki = [], []
    for label, cases in records.items():
        spec = specs[label]
        assert len(spec["order"]) == len(set(spec["order"])) == 4
        assert spec["complete"]
        assert list(cases) == [key for key in spec["order"] if key != spec.get("missing")]
        if label.startswith("m27-"):
            check_groups(spec, cases, 8)
        else:
            i = int(label.split("-")[-1])
            assert spec["source_rows"] == [(i - 1) * 5120, i * 5120]
            assert cases["real-HSDP8-E"]["checkpoint_bytes"] == 2 * cases["real-FSDP2"]["checkpoint_bytes"] > 0
            assert cases["synthetic-HSDP8-E"]["checkpoint_bytes"] == cases["synthetic-FSDP2"]["checkpoint_bytes"] == 0
        run = {}
        for case, v in cases.items():
            assert len(v["seconds"]) == len(v["peak_bytes"]) == 16
            assert all(len(rank) == 30 and all(math.isfinite(t) and t > 0 for t in rank) for rank in v["seconds"])
            seconds = mean(map(max, zip(*v["seconds"], strict=True)))
            assert math.isclose(seconds, v["mean_s"], rel_tol=1e-12)
            run[case] = (seconds, max(v["peak_bytes"]) / 2**30)
        (m27 if label.startswith("m27-") else wiki).append(run)
    assert len(m27) == len(wiki) == 4
    for batch in (m27, wiki):
        for pos in range(4):
            assert len({list(run)[pos] for run in batch}) == 4
    paired("Qwen 27B placement", m27, [("X-E", "L-E"), ("X-D", "L-D")])
    paired("Qwen 27B workload", wiki, [(w + "-HSDP8-E", w + "-FSDP2") for w in ("synthetic", "real")])


if __name__ == "__main__":
    main()
