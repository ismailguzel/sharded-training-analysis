# Shard placement and replica synchronization in hybrid sharded data parallel training

This directory accompanies the MareNostrum 5 and TRUBA study. The repository root also contains the earlier TRUBA analysis. Each study has its own supplement.

## Reproduce the measurements in the paper

From the repository root, use Python 3.9 or later with assertions enabled.

```shell
cd shard-placement/evidence
python3 -I replay.py
```

Alternatively, download [Supplementary material S1](shard-evidence.zip), extract it into an empty directory and run the same Python command there. The archive contains the exact files in [evidence](evidence). The script checks the bundled SHA-256 digests and calculates the results offline using only the standard library. No GPU, checkpoint, corpus or profiler installation is needed.

* [Data definitions](evidence/README.md) describe the time windows, units, exclusions and level of aggregation.
* [Condition records](evidence/conditions.csv) use an allocation label to pair configurations. The 16-GPU interaction uses the complete m16 and v16 blocks. For the local scaling comparison use m8 for Qwen and g8 for Gemma. The wiki series changes the input and initial weights together.
* The 27B series includes separate TRUBA timing and profiling launches. Match their configurations only. The DeepSpeed overlap comparison changes a different setting from replica synchronization under hybrid sharding.
* [Versions](evidence/versions.json) records the available software and data revisions. Read the script output together with the exclusion flags and the scope of each diagnostic.

## Measurement source

The [MN5 sources](mn5) show the timing and collective checks, including mesh construction in qwen9_mesh.py, condition timing in qwen9_m16.py, eight-GPU orders in mn5_extra_design.py and the separate Gemma WikiText comparison in gemma12_wikitext_timing.py. The plan.py excerpt contains only the pilot mapping helpers. gemma31_shard.py supplies shared loading and memory utilities. For the 27B profiler reader, include the repository's analysis directory on the Python import path.

These are study source snapshots for inspection. The mesh source matches the local digest in versions.json. Historical pilot code had a different digest. The archived records cannot recover runtime process-group membership, every rank trace or every launch environment. GPU runs would require a compatible distributed setup, independently obtained model and data access and site-specific launch configuration. No model weights, training text, raw profiler databases, scheduler logs or physical node identifiers are distributed here.
