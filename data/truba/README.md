# TRUBA measurements

[Timing summaries](conditions.csv) and [rank-zero steps](rank0_steps.csv) contain 51 unprofiled launches. The [matrix](../../truba/configs/experiments.json) has three independent launches per cell. Match the separate profiles by configuration and GPU count. Preserve each launch as a distinct observation.

* [Rank records](truba-ranks.csv) contain 328 rank summaries from 17 ten-step traces. Divide durations by ten and average over ranks. Average overlap fractions directly.
* [Collective counts](truba-counts.csv) group operations by data type and communicator size. NCCL codes 4, 7, 8 and 9 represent 8, 4, 8 and 2 bytes per element. Apply the decimal 1 GB threshold to the full-job sum for each collective type.
* [Volume totals](truba-volume.csv) give payload and bus-equivalent estimates. The per-rank per-step normalization divides the job total, including setup and warmup, by ranks and 80 steps. This cannot identify physical link traffic.
* [Node matches](truba-match.csv) record whether a timing launch used the same node set as the accepted profile. The appendix checks sensitivity to this restriction.

[Earlier TRUBA supplement](legacy-truba.zip) is reserved for the [legacy analysis](../../truba/analysis/analyze.py). The combined report uses the files above.
