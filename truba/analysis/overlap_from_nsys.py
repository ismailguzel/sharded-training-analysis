"""Çalışmanın metodolojik çekirdeği: nsys SQLite → overlap ayrıştırması.

Her rank izinden compute (C) ve iletişim (K) kernel aralıklarını çıkarır:
    overlapped = |K ∩ C|,  exposed = |K \\ C|,  overlap_efficiency = |K ∩ C| / |K|
    idle = pencere - |C ∪ K|

Kullanım (HPC'de, nsys export sonrası):
    nsys export --type sqlite results/s1_zero3/4n/rep1/nsys_rank0.nsys-rep
    python analysis/overlap_from_nsys.py results/s1_zero3/4n/rep1
Çıktı: aynı dizine overlap_rank<i>.json (küçük dosya — geri senkronize edilir).
"""
import glob
import json
import os
import sqlite3
import sys

COMM_MARKERS = ("nccl",)  # ncclDevKernel_*, ncclKernel_* → iletişim; gerisi compute


def merge_intervals(iv):
    """Sıralı olmayan (start,end) listesini birleşik ayrık aralıklara indirger."""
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
    """İki birleşik aralık listesinin kesişim toplamı (iki işaretçi)."""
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
    """(start_ns, end_ns, name) — CUPTI kernel kayıtları."""
    con = sqlite3.connect(path)
    # nsys şemasında kernel adı StringIds üzerinden çözülür; sürüme göre kolon
    # demangledName veya shortName olabilir — ikisini de dene.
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
    raise RuntimeError(f"{path}: kernel tablosu okunamadı — nsys şemasını kontrol et")


def analyze_rank(sqlite_path):
    rows = kernels_from_sqlite(sqlite_path)
    comm, comp = [], []
    for start, end, name in rows:
        (comm if any(m in name.lower() for m in COMM_MARKERS) else comp).append((start, end))
    C, K = merge_intervals(comp), merge_intervals(comm)
    if not K and not C:
        raise RuntimeError(f"{sqlite_path}: hiç kernel yok — capture-range çalışmamış olabilir")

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
    # nsys sürümüne göre çıktı adı değişebilir (nsys_rank0.sqlite / nsys_rank0.nsys-rep.sqlite):
    sqlites = sorted(glob.glob(os.path.join(run_dir, "*.sqlite")))
    if not sqlites:
        sys.exit(f"{run_dir}: .sqlite yok — önce 'nsys export --type sqlite <rep>' çalıştır")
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
