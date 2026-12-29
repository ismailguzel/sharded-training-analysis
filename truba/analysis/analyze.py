"""Reproduce the main configuration table and selected descriptive comparisons for TRUBA."""
import argparse
import csv
from collections import Counter, defaultdict
from io import TextIOWrapper
from math import isclose
from pathlib import Path
from statistics import correlation, mean, stdev
from zipfile import ZipFile


def read_cells(archive, filename):
    cells = defaultdict(list)
    with archive.open(filename) as raw, TextIOWrapper(raw, encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            cells[(row["configuration"], int(row["gpus"]))].append(row)
    return cells


def communication_volume(groups):
    """Sum bus-equivalent bytes using the communicator size on each record."""
    totals = Counter()
    for row in groups:
        totals[row["collective"]] += int(row["bytes"])
    equivalent = 0.0
    for row in groups:
        op = row["collective"]
        if totals[op] < 10**9:
            continue
        n = int(row["nranks"])
        factors = {"AllGather": n - 1, "ReduceScatter": n - 1,
                   "AllReduce": 2 * (n - 1) / n, "Broadcast": (n - 1) / n}
        equivalent += int(row["bytes"]) * factors[op]
    return sum(totals.values()), equivalent


def analyze(path):
    with ZipFile(path) as archive:
        timings = read_cells(archive, "timing.csv")
        timelines = read_cells(archive, "timelines.csv")
        counts = read_cells(archive, "collective-counts.csv")
        volumes = read_cells(archive, "volume.csv")
    if not timings.keys() == timelines.keys() == counts.keys() == volumes.keys():
        raise ValueError("Configuration and GPU-count keys differ across input files.")

    times = {}
    logged_volumes, job_volumes, rank_volumes = [], [], []
    print("configuration\tGPUs\truns\tmean_s\tsd_s\texposed_s\tnon_NCCL_s\toverlap_pct\tGB_per_rank_iter")
    for key, launches in timings.items():
        configuration, gpus = key
        if len(launches) != 3 or len({r["launch"] for r in launches}) != 3:
            raise ValueError(f"{key}: expected three independent launch records")
        profiles = timelines[key]
        if len(profiles) != gpus or {int(r["rank"]) for r in profiles} != set(range(gpus)):
            raise ValueError(f"{key}: missing or duplicate rank")
        launch_means = [float(r["rank_zero_mean_s"]) for r in launches]
        times[key] = mean(launch_means)
        exposed = mean(float(r["comm_exposed_s"]) for r in profiles) / 10
        compute = mean(float(r["compute_s"]) for r in profiles) / 10
        overlap = 100 * mean(float(r["overlap_efficiency"]) for r in profiles)
        logged, job = communication_volume(counts[key])
        per_rank = job / (80 * gpus * 10**9)
        recorded, = volumes[key]
        if (logged != int(recorded["logged_bytes"])
                or not isclose(job / 10**12, float(recorded["bus_equivalent_TB"]), rel_tol=1e-10)
                or not isclose(per_rank, float(recorded["bus_equivalent_GB_per_rank_per_iteration"]), rel_tol=1e-10)):
            raise ValueError(f"{key}: recalculated volume disagrees with volume.csv")
        logged_volumes.append(logged)
        job_volumes.append(job)
        rank_volumes.append(per_rank)
        print(f"{configuration}\t{gpus}\t{len(launches)}\t{times[key]:.2f}\t{stdev(launch_means):.2f}"
              f"\t{exposed:.2f}\t{compute:.2f}\t{overlap:.2f}\t{per_rank:.1f}")

    print("\nZeRO-3 timing contrast (enabled / disabled - 1)")
    for gpus in sorted({n for _, n in times}):
        contrast = times["ZeRO-3", gpus] / times["ZeRO-3 (no overlap)", gpus] - 1
        print(f"{gpus} GPUs\t{contrast:.2%}")
    print("\nPooled R-squared across configuration means (intercept included)")
    for name, volume in [("Raw logged total", logged_volumes), ("Bus-equivalent full job", job_volumes),
                         ("Bus-equivalent per rank and iteration", rank_volumes)]:
        print(f"{name}\t{correlation(volume, list(times.values())) ** 2:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?",
                        default=Path(__file__).resolve().parents[2] / "data" / "truba" / "truba-measurements.zip",
                        help="Path to Data S1 (defaults to the copy bundled with this repository)")
    analyze(parser.parse_args().archive)
