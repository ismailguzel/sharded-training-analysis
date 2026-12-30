# Design and input files

Use [block.py](block.py) from any directory to select one of four one-based blocks. The selector reads [m16-design.json](m16-design.json) for both 16-GPU families. The JSON identifies Qwen. Gemma uses the same length-specific order and mesh with its own model flag. [The eight-GPU generator](../src/m8/mn5_extra_design.py) produces separate Qwen and Gemma JSON files. Only m16 and v16 allow length 2048.

For Qwen 27B, [the order matrix](qwen27.json) identifies the four measured strategies. F and H use PyTorch. A and K load [ZeRO-3 on](ds_s1_zero3.json) and [ZeRO-3 off](ds_s2_zero3_nooverlap.json). The ZeRO-2 configuration is outside the MN5 comparison. The common settings use one sequence, eight microsteps, 80 updates, ten warmups and a held-out window of ten steps.

## Input preparation for WikiText-103

Obtain the two tokenizer snapshots and the Gemma weights through authorized model access. [Model manifests](manifests/) specify the repositories and revisions. The training sources read local files. From the mn5 directory, use an external inputs directory with these paths.

```text
inputs/
  manifests/Qwen3.5-9B.json
  manifests/gemma-4-12B.json
  models/Qwen/Qwen3.5-9B/
  models/google/gemma-4-12B/
  datasets/salesforce--wikitext/wikitext-103-raw-v1/train-*.parquet
```

Copy the two model manifests from this folder. Use both train parts of the Salesforce/wikitext revision listed in [wiki.json](wiki.json). The packer uses article order seed 1234 and produces both tokenizations. With INPUTS set to the external directory and a fresh output path, run

```sh
python3 src/pack_wikitext.py --inputs "$INPUTS" --out "$INPUTS/packed/wikitext-103-raw-v1-4096"
```

Check the article order and Gemma token file hashes against wiki.json. In a private directory for each block, put the ordered nodes.txt, the Gemma manifest as model.json and the packer's manifest.json as wikitext.json. The [timing program](../src/wiki/gemma12_wikitext_timing.py) accepts `--inputs INPUTS --output BLOCK_DIR --block N --workload real|synthetic --strategy FSDP2|L-D`. Use the paired order in wiki.json. Windows are half-open sequence indices.

## Source provenance

[provenance.json](provenance.json) groups the input records by series. The 37 S1 timing allocations cover 17 placement attempts, eight scale checks, four WikiText blocks and eight Qwen 27B blocks. The separate pilot and profile records cover three Qwen pilot allocations, the 2,048-token Qwen trace, three 4,096-token allocations for Qwen 9B and Gemma 12B, and the short 27B profile. One placement block failed before completing all cases.

* measurement_sha256 identifies the files recorded at launch. source_sha256 identifies the public files. English documentation and messages affect the Qwen 27B training and Nsight interval reader digests. The placement and timing modules for 9B and 12B match their launch digests.
* block_design_sha256 gives the four eight-GPU JSON digests in block order for each model.
* other_inputs lists hashes for externally supplied model configurations, the site-specific common.yaml and the complete internal plan.py where recorded. The public [plan.py](../src/plan.py) contains the placement and pilot functions. The internal scheduler template generator is omitted. The public common.yaml uses a portable model path and the measured training settings.
* Runtime records, model weights, node maps and private launcher files are outside this manifest. The public manifests contain only the model ID and pinned revision needed by the readers.

The [Qwen 27B reference manifest](manifests/Qwen3.6-27B.json) pins a configuration with the same SHA-256 as the B16 and B32 inputs. It also matches the [TRUBA configuration](../../truba/configs/provenance.json). The synthetic 27B series use the same text architecture and workload settings across systems. Their peak memory counters have different reset points.

The [S4 archive](../../shard-placement/qwen27-paired.zip) supplies designs and launch digests for eight Qwen 27B paired blocks. The [random initialization reference](manifests/Qwen3.6-27B.json) identifies a matching configuration. The [released weights](manifests/Qwen3.6-27B-weights.json) use a separate revision and 15 checkpoint shards.
