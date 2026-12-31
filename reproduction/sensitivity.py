"""Offline sensitivity checks for S1-S4. Python 3.10+, standard library."""
import argparse
import csv
import hashlib
import json
from math import exp, log, sqrt
from pathlib import Path
from statistics import geometric_mean, mean, median, stdev
from zipfile import ZipFile

F, LE, LD, XE, XD, HE, HD = "FSDP2", "L-E", "L-D", "X-E", "X-D", "HSDP8-E", "HSDP8-D"
ARMS = (F, LE, LD, XE, XD, HE, HD)


def read(folder, archive, name):
    with ZipFile(folder / (archive + ".zip")) as z:
        hashes = {}
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, member = line.split()
            assert member not in hashes
            hashes[member] = digest
            assert hashlib.sha256(z.read(member)).hexdigest() == digest, member
        assert name in hashes
        data = z.read(name)
        if name.endswith(".csv"):
            return list(csv.DictReader(data.decode().splitlines()))
        return json.loads(data)


def maxima(ranks):
    return list(map(max, zip(*ranks, strict=True)))


def pct(ratio):
    return round(100 * (ratio - 1), 4)


def interval(values):
    # Exploratory 95% t interval for the mean log ratio, converted to percent.
    logs = list(map(log, values))
    critical = {3: 4.30265273, 4: 3.18244631}[len(logs)]
    half_width = critical * stdev(logs) / sqrt(len(logs))
    return [pct(exp(mean(logs) + k * half_width)) for k in (0, -1, 1)]


def contrasts(t):
    return {
        "interaction": (t[XD] / t[LD]) / (t[XE] / t[LE]),
        "L-D/F": t[LD] / t[F], "L-E/F": t[LE] / t[F],
        "X-D/F": t[XD] / t[F], "L-D/H-D": t[LD] / t[HD],
        "best(F,L-E)/best(F,L-E,L-D)": min(t[LE], t[F]) / min(t[LE], t[F], t[LD]),
    }


def effect(blocks, key):
    return pct(geometric_mean(contrasts(t)[key] for t in blocks))


def first_launch(blocks, first):
    # Remove arm and block effects from the indicator for launching first.
    # Each block contains exactly one first launch and the same seven arms.
    weights = [{k: int(k == label) - first.count(k) / len(first) for k in ARMS}
               for label in first]
    beta = (sum(log(t[k]) * w[k] for t, w in zip(blocks, weights) for k in ARMS)
            / sum(q * q for w in weights for q in w.values()))
    adjusted = [{k: v * exp(-beta * (k == label)) for k, v in t.items()}
                for t, label in zip(blocks, first)]
    print("First launch excess (%)", pct(exp(beta)), "adjusted effects (%)",
          {k: effect(adjusted, k) for k in contrasts(blocks[0])})


def trial(blocks, runs):
    # Price 10 warmup and 30 measured steps per discarded run at the same rate.
    seconds = 40 * mean(sum(t[k] for k in runs) for t in blocks)
    saving = mean(t[F] - t[LD] for t in blocks)
    assert saving > 0
    print(f"Trial {runs}, blocks 1-{len(blocks)}: {seconds * 16 / 3600:.5f} GPU-h, "
          f"{saving:.6f} s saved/step, {seconds / saving:.2f} updates for one trial, "
          f"{4 * seconds / saving:.2f} for four")


def placement(family, length, timings, records):
    print("\n", family, length, "tokens, 16 GPUs")
    averages, medians, first = [], [], []
    for i in range(1, 5):
        name = f"{family}-16-{length}-{i}"
        cases = timings[name]
        assert set(cases) == set(ARMS)
        order = sorted(cases, key=lambda k: int(records[name, k]["order"]))
        first.append(order[0])
        steps = {k: maxima(cases[k]["s"]) for k in order}
        avg = {k: mean(v) for k, v in steps.items()}
        med = {k: median(v) for k, v in steps.items()}
        assert all(abs(float(records[name, k]["seconds"]) - avg[k]) < 1e-8 for k in avg)
        averages.append(avg)
        medians.append(med)
        gaps = [pct(avg[k] / med[k]) for k in order]
        print("Block", i, "first arm", order[0], "mean/median change (%)", gaps[0],
              "largest subsequent gap (%)", max(gaps[1:]), "L-D/F (%)", pct(avg[LD] / avg[F]))
    for key in contrasts(averages[0]):
        print(key, "mean-based estimate, lower and upper limits (%)",
              interval(contrasts(t)[key] for t in averages), "median-based (%)", effect(medians, key))
    if family == "m16":
        first_launch(averages, first)
    if length == 4096:
        for runs in [(F, LD), (F, LE, LD), (F, LD, F)]:
            trial(averages, runs)
        if family == "v16":
            for k in ARMS:
                base = mean(t[k] for t in medians[:3])
                print(k, "mean of medians for blocks 1-3 (s), block 4 (s), change (%)",
                      round(base, 3), round(med[k], 3), pct(med[k] / base))
            print("H-E block 4 mean and four longest steps (s)", avg[HE], sorted(steps[HE])[-4:])
            for key in ("L-D/F", "interaction"):
                print("Omit block 4", key, "estimate and limits (%)",
                      interval(contrasts(t)[key] for t in averages[:3]))
            trial(averages[:3], (F, LD))


def profile_times(case):
    metrics = ("comm_total_s", "comm_overlapped_s", "comm_exposed_s")
    if "traces" in case:
        # Each trace spans two optimizer steps.
        return [mean(t[m] for t in case["traces"]) / 2 for m in metrics]
    return [case["profiled_rank_mean_seconds_per_step"][m] for m in metrics]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="folder holding the four ZIP files")
    folder = parser.parse_args().directory
    if folder is None:
        here = Path(__file__).resolve().parent
        folder = next(p for p in (here.parent / "shard-placement", Path.cwd(), here.parent)
                      if (p / "shard-evidence.zip").is_file())
    rows = read(folder, "shard-evidence", "conditions.csv")
    records = {(v["allocation"], v["condition"]): v for v in rows if v["included"] == "1"}
    timings = read(folder, "mn5-audit", "timings.json")
    for family in ("m16", "v16"):
        for length in (2048, 4096):
            placement(family, length, timings, records)
    for early, deferred in [(LE, LD), (XE, XD), (HE, HD)]:
        pairs = [(float(v["seconds"]), float(records[name, deferred]["seconds"]))
                 for (name, arm), v in records.items() if arm == early and (name, deferred) in records]
        print(early, deferred, "shorter with deferral", sum(t > s for t, s in pairs), "of", len(pairs))
    qwen = read(folder, "nsight-mn5", "qwen2048.json")["cases"]
    profiles = read(folder, "nsight-mn5", "measurements.json")
    print("\nProfiles: total, overlapped and exposed s/step for E then D, "
          "exposed share of reduction (%), overlap change (s/step)")
    for name, group in [("qwen2048", qwen), *profiles.items()]:
        for early, deferred in [(LE, LD), (XE, XD)]:
            a, b = profile_times(group[early]), profile_times(group[deferred])
            assert all(abs(t - o - u) < 1e-8 for t, o, u in (a, b))
            assert all(x > y for x, y in zip(a, b))
            print(name, early, deferred, *[f"{v:.3f}" for v in a + b],
                  f"{100 * (a[2] - b[2]) / (a[0] - b[0]):.1f}", f"{b[1] - a[1]:.3f}")
    for n in (8, 16, 32):
        print("TRUBA", n, "GPUs, condition and run label",
              [(v["condition"], v["allocation"].split("-")[-1]) for v in rows
               if v["series"] == "truba" and int(v["gpus"]) == n])
    paired = read(folder, "qwen27-paired", "measurements.json")
    for label, reduce in [("rank zero", lambda v: mean(v[0])),
                          ("step maximum", lambda v: mean(maxima(v)))]:
        ratios = []
        for i in range(1, 5):
            block = paired[f"wiki27-{i}"]
            ratios.append(reduce(block["synthetic-" + HE]["seconds"]) /
                          reduce(block["synthetic-" + F]["seconds"]))
        print("S4 synthetic H-E/F (%)", label, pct(geometric_mean(ratios)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
