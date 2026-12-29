"""Measure overlap between NCCL and other GPU kernels in an Nsight Systems SQLite export.

Merge intervals within each class to count concurrent kernels only once.
Exposed time is the duration of the NCCL union outside the intersection.
"""
import glob
import json
import os
import sqlite3
import sys

COMM_MARKERS = ("nccl",)


def merge_intervals(iv):
    """Merge unordered intervals into disjoint spans."""
    if not iv:
        return []
    iv = sorted(iv)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def total(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    """Compute total intersection duration with two pointers."""
    i = j = 0
    tot = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s < e:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def kernels_from_sqlite(path):
    """Yield CUPTI kernel start and end times in nanoseconds and the kernel name."""
    con = sqlite3.connect(path)
    # Resolve kernel names through StringIds using the available name column.
    for name_col in ("demangledName", "shortName"):
        try:
            rows = con.execute(
                f"SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                f"JOIN StringIds s ON k.{name_col} = s.id"
            ).fetchall()
            con.close()
            return rows
        except sqlite3.OperationalError:
            continue
    con.close()
    raise RuntimeError(f"{path}: Cannot read kernel table. Check the Nsight Systems schema.")


def analyze_rank(sqlite_path):
    rows = kernels_from_sqlite(sqlite_path)
    comm, comp = [], []
    for start, end, name in rows:
        (comm if any(m in name.lower() for m in COMM_MARKERS) else comp).append((start, end))
    C, K = merge_intervals(comp), merge_intervals(comm)
    if not K and not C:
        raise RuntimeError(f"{sqlite_path}: No kernels found. Check the capture range.")

    window = (min(iv[0][0] for iv in (C, K) if iv),
              max(iv[-1][1] for iv in (C, K) if iv))
    union = merge_intervals(C + K)
    overlapped = intersect(C, K)
    comm_total = total(K)
    return {
        "sqlite": os.path.basename(sqlite_path),
        "window_s": (window[1] - window[0]) / 1e9,
        "compute_s": total(C) / 1e9,
        "comm_total_s": comm_total / 1e9,
        "comm_overlapped_s": overlapped / 1e9,
        "comm_exposed_s": (comm_total - overlapped) / 1e9,
        "overlap_efficiency": overlapped / comm_total if comm_total else None,
        "idle_s": ((window[1] - window[0]) - total(union)) / 1e9,
        "n_comm_kernels": len(comm),
        "n_compute_kernels": len(comp),
    }


def main():
    run_dir = sys.argv[1]
    sqlites = sorted(glob.glob(os.path.join(run_dir, "*.sqlite")))
    if not sqlites:
        sys.exit(f"{run_dir}: No SQLite export found. Run 'nsys export --type sqlite <rep>'.")
    import re
    for i, sq in enumerate(sqlites):
        res = analyze_rank(sq)
        m = re.search(r"rank(\d+)", os.path.basename(sq))
        rank = m.group(1) if m else str(i)
        out = os.path.join(run_dir, f"overlap_rank{rank}.json")
        with open(out, "w") as f:
            json.dump(res, f, indent=2)
        efficiency = res['overlap_efficiency']
        efficiency_text = 'undefined' if efficiency is None else f'{efficiency:.3f}'
        print(f"rank {rank}: overlap_eff={efficiency_text} "
              f"exposed={res['comm_exposed_s']:.2f}s compute={res['compute_s']:.2f}s "
              f"idle={res['idle_s']:.2f}s -> {out}")


if __name__ == "__main__":
    main()
