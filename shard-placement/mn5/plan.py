from random import Random

def placement(pairing):
    """Physical slots in logical mesh order, assuming four GPUs per node."""
    local = [[4 * node + gpu for gpu in range(4)] for node in range(4)]
    cross = [row[:] for row in local]
    for a, b in pairing:
        cross[a][2:], cross[b][2:] = local[b][2:], local[a][2:]
    assert sorted(rank for row in cross for rank in row) == list(range(16))
    assert all(set(a) == set(b) for a, b in zip(zip(*local), zip(*cross)))
    assert all(len({rank // 4 for rank in row}) == 2 for row in cross)
    return {"L": local, "X": cross}


def pilot():
    order = ["L-E", "X-E", "L-D", "X-D", "FSDP2", "HSDP8-E", "HSDP8-D"]
    Random(1234).shuffle(order)
    return {
        "status": "planning only; physical mapping and synchronization require validation",
        "model": "Qwen/Qwen3.5-9B",
        "sequence_length": 2048,
        "micro_batch": 1,
        "accumulation": 8,
        "warmup": 10,
        "measured": 10,
        "slots": "4 * node_index + local_gpu_index; resolve actual ranks from runtime",
        "replica_all_reduce_microsteps_1_based": {"E": list(range(1, 9)), "D": [8]},
        "blocks": [
            {"order": order, "hsdp4": placement([(0, 1), (2, 3)])},
            {"order": order[::-1], "hsdp4": placement([(0, 2), (1, 3)])},
        ],
    }
