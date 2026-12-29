# TRUBA training matrix

[Common settings](common.yaml) specify a 4,096-token sequence, micro-batch one, eight gradient accumulation steps and 80 optimizer updates. The [matrix](experiments.json) gives the eligible GPU counts. The model path /model is the container mount for Qwen3.6-27B. The workload uses the text configuration with random initial weights. Load the model configuration independently. Its recorded SHA-256 is under qwen27_input_sha256 in [versions.json](../../data/versions.json).

| Strategy | Configuration | GPU counts |
| --- | --- | --- |
| s1_zero3 | [ZeRO-3 with overlap](ds_s1_zero3.json) | 8, 16, 32 |
| s2_zero3_nooverlap | [ZeRO-3 without overlap](ds_s2_zero3_nooverlap.json) | 8, 16, 32 |
| s3_fsdp2 | Full-world PyTorch sharding | 8, 16, 32 |
| s4_hsdp4 | Four-rank shard groups | 8, 16, 32 |
| s5_hsdp8 | Eight-rank shard groups | 16, 32 |
| s6_zero2 | [ZeRO-2](ds_s6_zero2.json) | 8, 16, 32 |

[train.py](../src/train.py) constructs the PyTorch meshes and sets DeepSpeed micro-batch size and accumulation from common.yaml. The PyTorch runs synchronize each microstep. For each launch retain zero-based steps 10–39 and 50–79. The separate ten-step trace spans 40–49.

## Source and model identity

The [source record](provenance.json) lists SHA-256 digests for the measurement files and the public files. English documentation and messages affect source digests. The YAML uses a portable model path. Its training settings match those in the measurement configuration. The model configuration digest matches [this Qwen revision](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1b559cf7215ebe67ff10758e14f6293ba883223b/config.json). Individual TRUBA launches lack model digests.
