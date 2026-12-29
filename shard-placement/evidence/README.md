# Shard placement and replica synchronization

Offline analysis supplement, 29 December 2026 snapshot. Extract the archive into an empty folder. Run `python3 -I replay.py` there with Python 3.9+ and assertions enabled. The script checks SHA-256 digests before computing the results. It needs no cluster, external package, network access or model weights.

## Data and replication units

* conditions.csv gives seconds per optimizer update and peak PyTorch allocation in GiB for each run. Each allocation label denotes one block. Order is the one-based launch position. Omit rows with included=0 from all estimates. The five surviving cases from an incomplete block remain for audit. The TRUBA allocations are independent runs per configuration with no pairing by run number.
* m16 and v16 are the 16-GPU Qwen 9B and Gemma 12B matrices. L and X indicate four-GPU shards on one and two nodes. E and D synchronize replicas every microstep and at the eighth microstep, respectively. HSDP8 uses contiguous eight-GPU rows. FSDP2 uses the world group. m8 uses local rows only. wiki pairs FSDP2 and L-D within each of two Gemma workloads on the same allocation. Each case aggregates the last 30 of 40 per-update rank maxima. Peaks include warmup and exclude setup. Individual rank times for these series are unavailable in this snapshot.
* b16 and b32 are MN5 Qwen 27B. F is full sharding, H is HSDP-8 E, A/K are ZeRO-3 with overlap on/off. TRUBA names include the strategy. rank0_steps.csv contains 80 zero-indexed optimizer steps for each TRUBA and b16 run. The retained windows are 10–39 and 50–79. For b32 only condition summaries are available. Rank-zero memory includes setup on TRUBA only.
* protocol.json records the planned logical mesh, order, workload windows and exclusions. Four consecutive slots denote one node. It does not disclose physical identities. versions.json documents available versions, input digests and preflight results. The current mesh harness and the archived pilot have different hashes. diagnostics.json contains reduced FP32 checks and profiles, separate from timing estimates. Repeated entries in the FP32 record are per-rank diagnostics, not independent trials.

## Analysis map

The m16/v16 sections reproduce the placement effects, individual observations in the interaction plot, additive and multiplicative sensitivity checks, rankings, rates and peaks. The signed launch contrast is position(X-D) minus position(L-D) minus position(X-E) plus position(L-E). The m8, wiki, b16/b32 and truba sections give the separate scale, workload and cluster checks. Comparisons report 100 times the ratio minus 100. Negative counts refer to the numerator being faster or the interaction being negative. The 1% and 2% thresholds are exploratory decision scenarios. Weak scaling compares aggregate times at constant tokens per GPU. Diagnostics cover collective totals and rank-mean exposed kernel times.

This archive supports reanalysis of the recorded quantities. It excludes raw profiler databases, unavailable per-rank steps, private filesystem paths, hardware identifiers, scheduler logs, model weights and training text. It does not claim to recreate a training environment. The archived inputs are sufficient to run replay.py offline.

## TRUBA profile and volume records

The TRUBA section of replay.py reads four additional de-identified files. Match profiles to timings only by configuration and GPU count. They come from separate launches. The strategy codes s1 through s6 refer to ZeRO-3 on, ZeRO-3 off, FSDP2, HSDP-4, HSDP-8 and ZeRO-2, respectively.

* truba-ranks.csv contains 328 rank summaries for 17 accepted profiles. Times are seconds per ten-step capture. Divide by ten before averaging durations over ranks. Average overlap_efficiency directly over ranks.
* truba-counts.csv groups NCCL records by collective, communicator size and data type. Codes 4, 7, 8 and 9 use 8, 4, 8 and 2 bytes per element. Apply the decimal 1 GB threshold to the full-job sum for each collective type before converting retained groups using their individual communicator sizes.
* truba-volume.csv gives audited payload totals and bus-equivalent TB per job and GB per rank per step. The latter includes setup and warmup and divides by 80 steps. Physical link bytes cannot be recovered from these values.
* truba-match.csv marks whether the timing allocation used the same node set as the accepted profile. The common-cell fit keeps all three timing launches in each cell with a match. The restricted fit retains only the matched launches in those same cells.

For the Qwen 9B traces, diagnostics.json contains the durations already averaged per captured step. Their logical byte counts refer to a separate update. For the configuration-choice plot use the log-ratio report's individual L-E/F and L-D/F changes for each complete 4096-token m16 or v16 allocation in block order. The incomplete Gemma allocation contributes neither point.

## Parallel Computing revision

Run python3 -I replay.py in this directory. The final section checks all planned matrices,
including the plan for the incomplete block. It reports symbolic process ranks r(slot)
and planned replica memberships. The printed mappings assume the order-preserving
construction shown in implementation.txt. They cannot certify a historical launch.

For Table 7 the restricted screen is the faster of FSDP2 and L-E in each allocation.
The denominator is the fastest of those two and L-D. HSDP8 is outside this screen.
The percentage is 100 times the geometric mean of the per-block ratios minus 100.
The script prints the relative positions of L-E and L-D with respect to FSDP2 and
the descriptive L-E/F split by order. The g8 rows extend conditions.csv with four validated Gemma 12B allocations
on eight GPUs at 4,096 tokens. FSDP2, L-E and L-D were measured within each
allocation. These synthetic runs used the local mesh only, with ten warmup and
thirty measured updates. The eight-GPU and sixteen-GPU allocations are distinct.
The g8 series contributes to Table 8, not the four-condition interaction or
the separate WikiText comparison. All previously included observations are unchanged.
