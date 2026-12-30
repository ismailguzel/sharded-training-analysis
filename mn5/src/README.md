# Training and diagnostics

Use the [entry points and arguments](../README.md) for the desired series. Each directory contains a matched set of Python modules. Keep sibling imports together.

* [m16](m16/) and [v16](v16/) implement the Qwen and Gemma placement experiments. In each qwen9_mesh.py, build_mesh resolves physical slots, constructs ordered groups and checks coordinates. time_case controls replica all-reduce on each microstep.
* [m8](m8/) implements the eight-GPU local comparisons. [wiki](wiki/) loads the paired input windows and Gemma weights.
* [pilot](pilot/) contains the reduced FP32 reference test and the Qwen collective audit. [plan.py](plan.py) defines the placement permutations for these checks.
* [train.py](train.py) runs the Qwen 27B comparison. The [training configurations](../configs/) define the DeepSpeed overlap settings.

The [measurement manifest](../configs/provenance.json) gives SHA-256 digests by series. The [audit data](../../shard-placement/) contain anonymous slot indices and separate profile records.

[profile4096](profile4096/) captures the four placement and schedule conditions on Qwen 9B and Gemma 12B. The launch digests are in [provenance.json](../configs/provenance.json).

[m8](m8/) also implements Qwen 27B placement on 16 GPUs. [wiki27](wiki27/) contains the matched modules for Qwen 27B on WikiText-103. See the [launch arguments](../README.md) and [S4](../../shard-placement/qwen27-paired.zip).
