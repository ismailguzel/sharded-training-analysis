"""Summarize per-GPU samples inside rank-zero iteration windows on MN5."""

import argparse
from bisect import bisect_right
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()

    intervals = []
    with (args.run / "train_log.jsonl").open() as log:
        for line in log:
            rec = json.loads(line)
            if rec["event"] != "iter" or rec["warmup"] or rec["profiled"]:
                continue
            if "start_unix_ns" not in rec or "end_unix_ns" not in rec:
                parser.error("This run predates UTC iteration markers.")
            intervals.append((rec["start_unix_ns"], rec["end_unix_ns"]))
    if not intervals:
        parser.error("No eligible iteration windows found.")
    if any(start >= end for start, end in intervals) or any(
        left[1] > right[0] for left, right in zip(intervals, intervals[1:])
    ):
        parser.error("Invalid or overlapping iteration windows.")

    starts = [start for start, _ in intervals]
    files = sorted(args.run.glob("nvmon_*.csv"))
    if not files:
        parser.error("No GPU telemetry files found.")

    all_rows = 0
    print("node,gpu,samples,mean_gpu_util_pct,peak_device_mem_gib,mean_power_w")
    for path in files:
        samples = {}
        with path.open(newline="") as csv_file:
            for row in csv.reader(csv_file):
                if not row:
                    continue
                raw_stamp, gpu, util, memory, power = (value.strip() for value in row)
                stamp = datetime.fromisoformat(raw_stamp.replace("/", "-"))
                stamp = stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp
                stamp_ns = round(stamp.timestamp() * 1_000_000_000)
                index = bisect_right(starts, stamp_ns) - 1
                if index >= 0 and stamp_ns < intervals[index][1]:
                    samples.setdefault(gpu, []).append(
                        (float(util.split()[0]), int(memory.split()[0]), float(power.split()[0]))
                    )
        for gpu, values in sorted(samples.items(), key=lambda item: int(item[0])):
            util, memory, power = zip(*values)
            print(f"{path.stem[6:]},{gpu},{len(values)},{mean(util):.2f},"
                  f"{max(memory) / 1024:.2f},{mean(power):.2f}")
            all_rows += len(values)
    if not all_rows:
        parser.error("No GPU samples overlapped the UTC windows.")


if __name__ == "__main__":
    main()
