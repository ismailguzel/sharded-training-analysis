#!/usr/bin/env python3
"""Check Qwen 9B mesh semantics and run the two planned timing pilot blocks."""

import argparse
from datetime import timedelta
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoConfig, AutoModelForCausalLM

from model_preflight import build_tiny_model
from plan import pilot

SEED = 1234
WORLD = 16
GRAD_ACCUM = 8
TINY_LAYERS = 4
OPTIMIZER = {"lr": 1e-4, "betas": (0.9, 0.95), "weight_decay": 0.1, "foreach": False}


def gather(value):
    items = [None] * dist.get_world_size()
    dist.all_gather_object(items, value)
    return items


def start(nodes):
    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world = 4 * len(nodes)
    if len(nodes) not in (2, 4, 8) or int(os.environ["SLURM_NTASKS"]) != world:
        raise ValueError("Expected four ranks on each of two, four or eight nodes")
    count = torch.cuda.device_count()
    if count not in (1, 4) or not 0 <= local_rank < 4:
        raise ValueError(f"Unexpected GPU visibility: rank {rank}, local {local_rank}, visible {count}")
    device = torch.device("cuda", 0 if count == 1 else local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=device, timeout=timedelta(minutes=5))
    node = os.environ["SLURMD_NODENAME"]
    props = torch.cuda.get_device_properties(device)
    ranks = gather({
        "rank": rank, "node": node, "local_rank": local_rank,
        "uuid": str(props.uuid), "total_memory": props.total_memory,
    })
    slots = {4 * nodes.index(x["node"]) + x["local_rank"]: x["rank"] for x in ranks}
    if sorted(slots) != list(range(world)) or len({x["uuid"] for x in ranks}) != world:
        raise ValueError(f"Allocation does not map to {world} unique GPU slots: {ranks}")
    return device, ranks, slots


def build_mesh(block, case, slots, *, hsdp4=None):
    if case == "FSDP2":
        return DeviceMesh.from_group(dist.group.WORLD, "cuda", mesh_dim_names=("shard",))
    if case.startswith("HSDP8"):
        if len(slots) % 8 or len(slots) < 16:
            raise ValueError("HSDP-8 requires at least two complete shard groups")
        layout = [list(range(start, start + 8)) for start in range(0, len(slots), 8)]
    else:
        placements = pilot()["blocks"][block - 1]["hsdp4"] if hsdp4 is None else hsdp4
        layout = placements[case[0]]
    layout = [[slots[slot] for slot in row] for row in layout]
    columns = list(map(list, zip(*layout)))
    rank = dist.get_rank()
    local_groups = []
    for dimension in (columns, layout):
        for members in dimension:
            group = dist.new_group(ranks=members, sort_ranks=False)
            if rank in members:
                if dist.get_process_group_ranks(group) != members or dist.get_rank(group) != members.index(rank):
                    raise ValueError(f"Process group order differs from planned rank order: {members}")
                local_groups.append(group)
    mesh = DeviceMesh.from_group(local_groups, "cuda", mesh=layout, mesh_dim_names=("replicate", "shard"))
    row, column = mesh.get_coordinate()
    if layout[row][column] != rank:
        raise ValueError("Rank coordinates differ from the planned mesh")
    return mesh


def wrap(model, mesh, dtype):
    policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    return torch.optim.AdamW(model.parameters(), **OPTIMIZER)


def clean_memory():
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def cases_for_validation():
    yield from ((1, case) for case in pilot()["blocks"][0]["order"])
    yield 2, "X-E"
    yield 2, "X-D"


def collectives(mesh, records):
    """Record invoked PyTorch collective buffer sizes during one microstep."""
    expected = {"all_gather_into_tensor": mesh.get_group("shard"),
                "reduce_scatter_tensor": mesh.get_group("shard")}
    if mesh.ndim == 2:
        expected["all_reduce"] = mesh.get_group("replicate")

    def record(name):
        operation = getattr(dist, name)
        def counted(*args, **kwargs):
            group = kwargs.get("group")
            if name not in expected or (group or dist.group.WORLD) != expected[name]:
                raise ValueError(f"Unexpected group in {name}")
            buffer = kwargs.get("tensor" if name == "all_reduce" else "input")
            if buffer is None:
                buffer = args[0 if name == "all_reduce" else 1]
            records.append((name, buffer.numel() * buffer.element_size(), str(buffer.dtype)))
            return operation(*args, **kwargs)
        return counted
    return patch.multiple(dist, **{name: record(name) for name in (
        "all_gather_into_tensor", "reduce_scatter_tensor", "all_reduce")})


def compare_gradient_and_update(config, device, mesh, case, gas):
    torch.manual_seed(SEED)
    model = build_tiny_model(config, TINY_LAYERS, device)
    optim = wrap(model, mesh, torch.float32)
    vocab = config.get_text_config().vocab_size
    if model.config.vocab_size >= vocab:
        raise ValueError("Expected the reduced vocabulary for this check")
    tokens = torch.randint(4, model.config.vocab_size, (gas, WORLD, 24),
                           generator=torch.Generator().manual_seed(SEED)).to(device)
    torch.manual_seed(SEED)
    ref = build_tiny_model(config, TINY_LAYERS, device)
    ref_optim = torch.optim.AdamW(ref.parameters(), **OPTIMIZER)
    ref_loss = ref(input_ids=tokens.flatten(0, 1), labels=tokens.flatten(0, 1)).loss
    ref_loss.backward()
    recorded = []
    total_loss = torch.zeros((), device=device)
    for step in range(gas):
        batch = tokens[step, dist.get_rank()].unsqueeze(0)
        if mesh.ndim == 2:
            model.set_requires_all_reduce(not case.endswith("-D") or step == gas - 1)
        events = []
        with collectives(mesh, events):
            loss = model(input_ids=batch, labels=batch).loss
            (loss / gas).backward()
        total_loss += loss.detach() / gas
        counts = {key: sorted((size, dtype) for tag, size, dtype in events if tag == key)
                  for key in ("all_gather_into_tensor", "reduce_scatter_tensor", "all_reduce")}
        should_reduce = mesh.ndim == 2 and (not case.endswith("-D") or step == gas - 1)
        if (not counts["all_gather_into_tensor"] or not counts["reduce_scatter_tensor"]
                or bool(counts["all_reduce"]) != should_reduce):
            raise ValueError(f"Unexpected collective counts for {case}, microstep {step + 1}: {counts}")
        recorded.append(counts)
    dist.all_reduce(total_loss, op=dist.ReduceOp.AVG)
    torch.testing.assert_close(total_loss, ref_loss.detach(), rtol=3e-4, atol=1e-5)
    gradient_max_error = 0.0
    for (name, p), (ref_name, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        if name != ref_name or p.grad is None or ref_p.grad is None:
            raise ValueError(f"Missing gradient or mismatched parameter name: {name}")
        full_grad = p.grad.full_tensor()
        torch.testing.assert_close(full_grad, ref_p.grad, rtol=0.02, atol=2e-5, msg=lambda m: f"{name}: {m}")
        gradient_max_error = max(gradient_max_error, (full_grad - ref_p.grad).abs().max().item())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).full_tensor()
    ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
    torch.testing.assert_close(norm, ref_norm, rtol=5e-4, atol=2e-5)
    first = next(model.parameters())
    old = first.to_local().detach().clone()
    initial_reference = [parameter.detach().clone() for parameter in ref.parameters()]
    optim.step()
    ref_optim.step()
    update = (first.to_local().detach() - old).abs().max()
    dist.all_reduce(update, op=dist.ReduceOp.MAX)
    if not update.item() > 0:
        raise ValueError("Optimizer did not update the checked parameter")
    update_max_error = 0.0
    update_squared_error = 0.0
    reference_squared_norm = 0.0
    for p, ref_p, initial in zip(model.parameters(), ref.parameters(), initial_reference, strict=True):
        full_p = p.full_tensor().detach()
        update_max_error = max(update_max_error, (full_p - ref_p).abs().max().item())
        update_squared_error += (full_p - ref_p).double().square().sum().item()
        reference_squared_norm += (ref_p.detach() - initial).double().square().sum().item()
    relative_update_error = math.sqrt(update_squared_error / reference_squared_norm)
    if not math.isfinite(relative_update_error) or relative_update_error > 0.01:
        raise ValueError(f"AdamW update differs from reference by {relative_update_error:.6g} in relative L2")
    if mesh.ndim == 2:
        replica = mesh.get_group("replicate")
        flat = torch.cat([p.to_local().detach().flatten() for p in model.parameters()])
        others = [torch.empty_like(flat) for _ in range(dist.get_world_size(replica))]
        dist.all_gather(others, flat, group=replica)
        for other in others:
            torch.testing.assert_close(other, flat, rtol=5e-5, atol=1e-6)
    return {"loss": total_loss.item(), "gradient_norm": norm.item(), "gradient_max_error": gradient_max_error,
            "parameter_max_error": update_max_error, "relative_update_error": relative_update_error,
            "max_update": update.item(), "collectives": recorded}


def check_collective_equivalence(checks):
    for block, left, right in [(1, "L-E", "X-E"), (1, "L-D", "X-D"),
                               (1, "HSDP8-E", "HSDP8-D"), (2, "X-E", "X-D")]:
        a, b = checks[block, left], checks[block, right]
        for x, y in zip(a, b, strict=True):
            for kind in ("all_gather_into_tensor", "reduce_scatter_tensor"):
                if x[kind] != y[kind]:
                    raise ValueError(f"Collective {kind} changed between {left} and {right}")
            if left[-1] == right[-1] and x["all_reduce"] != y["all_reduce"]:
                raise ValueError("Same synchronization policy changed its all-reduce buffers")
        if left[-1] != right[-1] and a[-1]["all_reduce"] != b[-1]["all_reduce"]:
            raise ValueError("Final replica all-reduce buffers changed")
    a, b = checks[1, "L-E"], checks[1, "L-D"]
    if any(x["reduce_scatter_tensor"] != y["reduce_scatter_tensor"] for x, y in zip(a, b, strict=True)):
        raise ValueError("Deferring replica synchronization changed local reduce-scatter buffers")
    if a[-1]["all_reduce"] != b[-1]["all_reduce"]:
        raise ValueError("Final local replica all-reduce buffers changed")
    for case in ("X-E", "X-D"):
        if checks[1, case] != checks[2, case]:
            raise ValueError(f"Changing the paired nodes altered collective buffers for {case}")


def validate(config, device, slots):
    checks = {}
    summaries = []
    meshes = {}
    for block, case in cases_for_validation():
        key = (block, case if case == "FSDP2" else case.rsplit("-", 1)[0])
        if key not in meshes:
            meshes[key] = build_mesh(block, case, slots)
        mesh = meshes[key]
        for gas in (1, GRAD_ACCUM):
            report = compare_gradient_and_update(config, device, mesh, case, gas)
            summaries.append({"block": block, "case": case, "gas": gas, **report})
            if gas == GRAD_ACCUM:
                checks[block, case] = report["collectives"]
            if dist.get_rank() == 0:
                print(f"Validated block {block}, {case}, accumulation {gas}", flush=True)
            clean_memory()
    check_collective_equivalence(checks)
    return gather(summaries)


def time_case(config, device, slots, block, case, *, hsdp4=None, length=2048, warmup=10, measured=10,
              audit=False, checkpoint=None):
    mesh = build_mesh(block, case, slots, hsdp4=hsdp4)
    torch.manual_seed(SEED)
    text = config.get_text_config()
    text.use_cache = False
    torch.cuda.reset_peak_memory_stats(device)
    local_bytes = 0
    if checkpoint is not None:
        from qwen9_wikitext import load_model

        model, parameters, _, local_bytes = load_model(checkpoint, device, "gemma31", mesh=mesh)
        optim = torch.optim.AdamW(model.parameters(), **OPTIMIZER)
    elif text.model_type == "gemma4_unified_text":
        model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optim = wrap(model, mesh, torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16).to(device).train()
        model.gradient_checkpointing_enable()
        optim = wrap(model, mesh, torch.bfloat16)
    setup_peak = torch.cuda.max_memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator().manual_seed(SEED + dist.get_rank())
    timed_updates = warmup + measured
    tokens = torch.randint(4, text.vocab_size, (timed_updates + int(audit), GRAD_ACCUM, 1, length),
                           generator=generator).to(device)
    duration, loss_check, audit_counts = [], [], []
    dist.barrier()
    for index, update in enumerate(tokens):
        audited_update = index == timed_updates
        torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(update):
            if mesh.ndim == 2:
                model.set_requires_all_reduce(not case.endswith("-D") or step == GRAD_ACCUM - 1)
            records = []
            capture = collectives(mesh, records) if audited_update else nullcontext()
            with capture:
                loss = model(input_ids=batch, labels=batch).loss
                (loss / GRAD_ACCUM).backward()
            if audited_update:
                audit_counts.append(sorted((name, size, dtype, count)
                                           for (name, size, dtype), count in Counter(records).items()))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        torch.cuda.synchronize(device)
        if not audited_update:
            duration.append(time.perf_counter() - start_time)
            loss_check.append((float(loss.detach()), float(norm.to_local())))
    if not all(math.isfinite(v) for item in loss_check for v in item):
        raise ValueError("Timing pilot produced a non-finite loss or gradient norm")
    record = {"rank": dist.get_rank(), "seconds": duration, "loss_and_norm": loss_check,
              "setup_peak_bytes": setup_peak, "train_peak_bytes": torch.cuda.max_memory_allocated(device)}
    if audit:
        record.update(audited_collectives=audit_counts,
                      shard_group=dist.get_process_group_ranks(mesh.get_group("shard")),
                      replica_group=dist.get_process_group_ranks(mesh.get_group("replicate")))
    if checkpoint is not None:
        record["checkpoint_shard_bytes"] = local_bytes
    rank_records = gather(record)
    if checkpoint is not None:
        expected_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        replicas = mesh.size(0) if mesh.ndim == 2 else 1
        if expected_bytes != 2 * parameters or sum(x["checkpoint_shard_bytes"] for x in rank_records) != replicas * expected_bytes:
            raise ValueError("Loaded shards do not cover the checkpoint for every replica")
    step_max = [max(x["seconds"][i] for x in rank_records) for i in range(warmup, warmup + measured)]
    return {"block": block, "case": case, "seq_len": length, "warmup": warmup, "measured": measured,
            "mean_seconds": sum(step_max) / measured, "max_rank_seconds": step_max, "ranks": rank_records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, choices=(1, 2))
    parser.add_argument("--case", choices=pilot()["blocks"][0]["order"])
    args = parser.parse_args()
    if (args.block is None) != (args.case is None):
        parser.error("provide both --block and --case for timing")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device, ranks, slots = start(args.nodes.read_text().splitlines())
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != "qwen3_5" or config.get_text_config().num_hidden_layers != 32:
        raise ValueError("This pilot expects Qwen3.5-9B")
    if args.block is None:
        results = validate(config, device, slots)
    else:
        results = time_case(config, device, slots, args.block, args.case)
    if dist.get_rank() == 0:
        args.output.write_text(json.dumps({"status": "PASS", "rank_map": ranks, "results": results}, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
