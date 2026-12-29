# TRUBA analysis

For the public records use [analyze.py](analyze.py) for the TRUBA results or [replay.py](../../reproduction/replay.py) for the combined paper. The other two readers require a private profile directory.

From the truba directory, set RUN_DIR to the profile path and RANKS to the GPU count. Run [count_nccl.py](count_nccl.py) on the per-rank NCCL logs to recover counts by operation, data type and communicator size. Use the matching Nsight Systems CLI for new trace exports.

```sh
python3 analysis/count_nccl.py "$RUN_DIR" --ranks "$RANKS" > "$RUN_DIR/collective-counts.json"
for report in "$RUN_DIR"/*.nsys-rep; do
    nsys export --type sqlite -o "${report%.nsys-rep}.sqlite" "$report"
done
python3 analysis/overlap_from_nsys.py "$RUN_DIR"
```

[overlap_from_nsys.py](overlap_from_nsys.py) reports the union of communication intervals and their intersection with other GPU work. Exposed kernel time is the difference. These rank-level diagnostics do not measure the step-time change caused by changing a configuration. The public [TRUBA data](../../data/truba/) contain rank summaries.
