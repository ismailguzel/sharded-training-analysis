"""Ortak eğitim betiği — TÜM stratejiler (S1–S6) bu dosyayı koşar.

Tasarım ilkesi: model kurulumu, veri, zamanlama, profiler penceresi ve loglama ORTAK;
yalnızca sarmalayıcı (DeepSpeed vs FSDP2/HSDP) --strategy'ye göre değişir.
Saf PyTorch döngüsü; Lightning/Trainer/Accelerate KULLANILMAZ.

Kullanım:
    python src/train.py --strategy s1_zero3 --config configs/common.yaml --out results/...
    python src/train.py --strategy s3_fsdp2 --pilot          # küçültülmüş model, tek düğüm

Stratejiler (H200-141GB matrisi):
    s1_zero3            DeepSpeed ZeRO-3, overlap_comm=true   (configs/ds_s1_zero3.json)
    s2_zero3_nooverlap  DeepSpeed ZeRO-3, overlap_comm=false  (configs/ds_s2_zero3_nooverlap.json)
    s3_fsdp2            PyTorch FSDP2 tam shard
    s4_hsdp4            HSDP, shard grubu 4 GPU (düğüm içi — NVLink)
    s5_hsdp8            HSDP, shard grubu 8 GPU (yalnızca 4+ düğümde)
    s6_zero2            DeepSpeed ZeRO-2                      (configs/ds_s6_zero2.json)
"""
import argparse
import json
import os
import time

import torch
import yaml

from data import SyntheticBatches
from dist_utils import init_from_slurm, is_rank0

DS_CONFIGS = {
    "s1_zero3": "configs/ds_s1_zero3.json",
    "s2_zero3_nooverlap": "configs/ds_s2_zero3_nooverlap.json",
    "s6_zero2": "configs/ds_s6_zero2.json",
}
HSDP_SHARD = {"s4_hsdp4": 4, "s5_hsdp8": 8}


# ---------------------------------------------------------------- ayar override (p1 testleri)
def _parse_value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def apply_overrides(d, items):
    """'a.b.c=deger' biçimindeki override'ları iç içe sözlüğe uygular (deger JSON olarak okunur)."""
    for item in items or []:
        key, val = item.split("=", 1)
        node = d
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = _parse_value(val)
    return d


# ---------------------------------------------------------------- model
def build_model(cfg):
    """Qwen3.6-27B'nin YALNIZCA dil modeli bileşenini rastgele başlatımla kurar.

    PILOT-VERIFY: Qwen3.6-27B çok modallidir (vision encoder + LM). text_config'ten
    causal LM kurma yolunun kümedeki transformers sürümüyle çalıştığı pilotta doğrulanmalı.
    Gated DeltaNet katmanları flash-linear-attention (fla) kernellerine dayanır.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    conf = AutoConfig.from_pretrained(cfg["model_name"], trust_remote_code=True)
    text_conf = getattr(conf, "text_config", conf)
    if cfg.get("num_layers_override"):
        text_conf.num_hidden_layers = int(cfg["num_layers_override"])
    text_conf.use_cache = False

    model = AutoModelForCausalLM.from_config(
        text_conf, dtype=torch.bfloat16, trust_remote_code=True
    )
    if cfg.get("activation_checkpointing", True):
        model.gradient_checkpointing_enable()
    vocab = cfg.get("vocab_size") or getattr(text_conf, "vocab_size")
    return model, vocab


def find_decoder_layers(model):
    """FSDP wrap birimi olarak decoder katman listesini bulur (model.model.layers tipik)."""
    for attr_chain in (("model", "layers"), ("transformer", "h"), ("layers",)):
        obj = model
        ok = True
        for a in attr_chain:
            if hasattr(obj, a):
                obj = getattr(obj, a)
            else:
                ok = False
                break
        if ok and isinstance(obj, torch.nn.ModuleList):
            return obj
    raise RuntimeError("Decoder katman listesi bulunamadi — model yapisini kontrol et (PILOT-VERIFY)")


# ---------------------------------------------------------------- strateji sarmalayıcıları
def setup_deepspeed(model, cfg, strategy):
    import deepspeed

    with open(DS_CONFIGS[strategy]) as f:
        ds_cfg = json.load(f)
    # Tek doğruluk kaynağı common.yaml — micro batch/GAS override:
    ds_cfg["train_micro_batch_size_per_gpu"] = cfg["micro_batch"]
    ds_cfg["gradient_accumulation_steps"] = cfg["grad_accum"]
    apply_overrides(ds_cfg, cfg.get("_ds_set"))   # p1 testleri: ör. zero_optimization.stage3_prefetch_bucket_size=1e8
    engine, _, _, _ = deepspeed.initialize(model=model, config=ds_cfg)
    return engine


def setup_fsdp(model, cfg, strategy, world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if strategy == "s3_fsdp2":
        mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("shard",))
    else:
        shard = HSDP_SHARD[strategy]
        assert world % shard == 0, f"world={world} shard grubu {shard} ile bolunmuyor"
        mesh = init_device_mesh(
            "cuda", (world // shard, shard), mesh_dim_names=("replicate", "shard")
        )

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    wrap = cfg.get("fsdp_wrap", "layer")   # p1 testleri: "layer" (varsayılan) | "sublayer"
    for layer in find_decoder_layers(model):
        if wrap == "sublayer":
            # Katmanın parametreli büyük alt modüllerini (dikkat / doğrusal dikkat / MLP) ayrı birim yap:
            # aynı toplam bayt, daha çok ve daha küçük all-gather.
            for child in layer.children():
                if sum(p.numel() for p in child.parameters()) > 1_000_000:
                    fully_shard(child, mesh=mesh, mp_policy=mp)
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
        weight_decay=cfg["weight_decay"],
    )
    return model, opt


# ---------------------------------------------------------------- eğitim döngüsü
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", required=True,
                   choices=list(DS_CONFIGS) + ["s3_fsdp2", "s4_hsdp4", "s5_hsdp8"])
    p.add_argument("--config", default="configs/common.yaml")
    p.add_argument("--out", default="results/dev")
    p.add_argument("--pilot", action="store_true", help="küçültülmüş model (8 katman, 20 iter)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="common.yaml override (ör. iters=20, fsdp_wrap=sublayer)")
    p.add_argument("--ds-set", action="append", default=[], metavar="KEY=VALUE",
                   help="DeepSpeed config override (ör. zero_optimization.stage3_prefetch_bucket_size=1e8)")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    apply_overrides(cfg, args.set)
    cfg["_ds_set"] = args.ds_set
    if args.pilot:
        cfg["num_layers_override"] = 8
        cfg["iters"], cfg["warmup_iters"] = 20, 5
        cfg["profile_start"], cfg["profile_end"] = 10, 15

    rank, world, local_rank, dev = init_from_slurm()
    torch.manual_seed(cfg["seed"])
    os.makedirs(args.out, exist_ok=True)
    is_ds = args.strategy in DS_CONFIGS

    # Telemetri artık süreç İÇİNDE toplanmıyor (nvidia-ml-py thread'i + GC etkileşimi
    # uzun koşumlarda segfault üretti). sbatch, düğüm başına ayrı bir nvidia-smi
    # süreci başlatıyor; eğitim süreci saf kalıyor.
    sampler = None
    if local_rank == 0 and cfg.get("nvml_in_process", False):
        from nvml_sampler import NvmlSampler
        node = os.environ.get("SLURMD_NODENAME", f"node{rank}")
        sampler = NvmlSampler(os.path.join(args.out, f"nvml_{node}.csv"),
                              cfg.get("nvml_sample_ms", 100))
        sampler.start()

    model, vocab = build_model(cfg)
    if is_ds:
        engine = setup_deepspeed(model, cfg, args.strategy)
        device = engine.device
    else:
        model = model.cuda()
        model, opt = setup_fsdp(model, cfg, args.strategy, world)
        device = torch.device("cuda")

    batches = SyntheticBatches(vocab, cfg["micro_batch"], cfg["seq_len"],
                               cfg["seed"], rank, device)
    # "w": aynı rep yeniden koşulursa eski (muhtemelen yarım) log silinir — bir rep = bir koşum
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w") if is_rank0() else None
    tokens_per_iter = cfg["micro_batch"] * cfg["grad_accum"] * cfg["seq_len"] * world

    def log(rec):
        if log_f:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

    log({"event": "start", "strategy": args.strategy, "world": world, "cfg": cfg})

    # Bellek: kurulum (model.cuda(), sharding, DS init) tepesini ayrı kaydet, sonra sıfırla; böylece
    # iterasyon loglarındaki mem_gb eğitimin kendi tepesidir (önceki sürümde başlatma tepesi karışıyordu).
    torch.cuda.synchronize()
    log({"event": "mem_setup",
         "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
         "allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
         "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2)})
    torch.cuda.reset_peak_memory_stats()

    for it in range(cfg["iters"]):
        # nsys capture-range penceresi + iterasyon NVTX işareti
        if it == cfg["profile_start"]:
            torch.cuda.profiler.start()
        if it == cfg["profile_end"]:
            torch.cuda.profiler.stop()
        torch.cuda.nvtx.range_push(f"iter{it}")

        start_unix_ns = time.time_ns() if log_f else None
        t0 = time.perf_counter()
        if is_ds:
            for _ in range(cfg["grad_accum"]):
                b = batches.next()
                loss = engine(input_ids=b["input_ids"], labels=b["labels"]).loss
                engine.backward(loss)
                engine.step()  # DS, GAS sınırında optimizer'ı kendisi tetikler
        else:
            opt.zero_grad(set_to_none=True)
            for _ in range(cfg["grad_accum"]):
                b = batches.next()
                loss = model(input_ids=b["input_ids"], labels=b["labels"]).loss
                (loss / cfg["grad_accum"]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
        # Zamanlama sınırı: tüm stratejilere eşit uygulanan tek senkronizasyon noktası
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        end_unix_ns = time.time_ns() if log_f else None
        torch.cuda.nvtx.range_pop()

        log({"event": "iter", "it": it, "sec": round(dt, 4),
             "start_unix_ns": start_unix_ns, "end_unix_ns": end_unix_ns,
             "tokens_per_s": round(tokens_per_iter / dt, 1),
             "loss": round(loss.item(), 4),
             "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
             "mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
             "profiled": cfg["profile_start"] <= it < cfg["profile_end"],
             "warmup": it < cfg["warmup_iters"]})

    log({"event": "done"})
    if log_f:
        log_f.close()
    if sampler:
        sampler.stop()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
