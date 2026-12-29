#!/usr/bin/env python3
"""Check offline checkpoint loading and a small text-only training update."""

import argparse
import copy
from contextlib import nullcontext
import gc
import json
import platform
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


MODELS = {
    "qwen9": ("Qwen/Qwen3.5-9B", "qwen3_5", "qwen3_5_text", 4),
    "gemma12": ("google/gemma-4-12B", "gemma4_unified", "gemma4_unified_text", 6),
}
TEXT = "A short example for checking the language model on a fixed sequence of text."


def check_checkpoint(path, config, device):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model_class = getattr(transformers, config.architectures[0])
    model, loading = model_class.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True,
        attn_implementation="eager",
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise ValueError(f"{key}: {loading[key]}")
    model = model.to(device).eval()
    text_config = config.get_text_config()
    input_embedding = model.get_input_embeddings()
    output_embedding = model.get_output_embeddings()
    tied = input_embedding.weight.data_ptr() == output_embedding.weight.data_ptr()
    if tied != bool(text_config.tie_word_embeddings):
        raise ValueError("Checkpoint embedding weights do not match the text configuration")
    tokenized = tokenizer(TEXT, return_tensors="pt")
    inputs = {name: tokenized[name].to(device) for name in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False).logits
    expected = (*inputs["input_ids"].shape, text_config.vocab_size)
    if logits.shape != expected or not torch.isfinite(logits).all().item():
        raise ValueError(f"Invalid full-checkpoint logits: {logits.shape}, expected {expected}")
    report = {
        "model_class": type(model).__name__,
        "parameters": sum(param.numel() for param in model.parameters()),
        "embedding_weights_tied": tied,
        "logits_shape": list(logits.shape),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }
    del model, input_embedding, output_embedding, logits
    gc.collect()
    torch.cuda.empty_cache()
    return report


def tiny_config(config, layers):
    text = copy.deepcopy(config.get_text_config())
    text.hidden_size = 128
    text.intermediate_size = 256
    text.num_hidden_layers = layers
    text.layer_types = text.layer_types[:layers]
    text.num_attention_heads = 4
    text.num_key_value_heads = 2
    text.vocab_size = 256
    text.bos_token_id = 1
    text.eos_token_id = 2
    text.pad_token_id = 0
    text.use_cache = False
    if text.model_type == "qwen3_5_text":
        text.linear_num_key_heads = 2
        text.linear_num_value_heads = 4
    else:
        text.vocab_size_per_layer_input = text.vocab_size
    return text


def build_tiny_model(config, layers, device):
    text = tiny_config(config, layers)
    kernels = nullcontext()
    if text.model_type == "qwen3_5_text":
        from transformers.models.qwen3_5 import modeling_qwen3_5

        # Use the FP32 reference operators for this arithmetic check on both devices.
        kernels = patch.multiple(
            modeling_qwen3_5, causal_conv1d_fn=None, causal_conv1d_update=None,
            chunk_gated_delta_rule=None, fused_recurrent_gated_delta_rule=None,
            FusedRMSNormGated=None,
        )
    with kernels:
        return AutoModelForCausalLM.from_config(
            text, dtype=torch.float32, attn_implementation="eager",
        ).to(device).train()


def check_update(config, layers, device):
    torch.manual_seed(1234)
    torch.set_float32_matmul_precision("highest")
    model = build_tiny_model(config, layers, device)
    text = model.config
    full_batch = copy.deepcopy(model)
    accumulated_optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, eps=1e-4, weight_decay=0.0, foreach=False,
    )
    reference_optimizer = torch.optim.AdamW(
        full_batch.parameters(), lr=1e-4, eps=1e-4, weight_decay=0.0, foreach=False,
    )
    batch = torch.randint(4, text.vocab_size, (2, 24), generator=torch.Generator().manual_seed(1234))
    batch = batch.to(device)
    reference_loss = full_batch(input_ids=batch, labels=batch, use_cache=False).loss
    reference_loss.backward()
    losses = []
    for micro_batch in batch.split(1):
        loss = model(input_ids=micro_batch, labels=micro_batch, use_cache=False).loss
        (loss / 2).backward()
        losses.append(loss.detach())
    accumulation_loss = torch.stack(losses).mean()
    torch.testing.assert_close(accumulation_loss, reference_loss.detach(), rtol=3e-4, atol=1e-5)

    checked = 0
    updated_parameter = None
    maximum_gradient_difference = 0.0
    for (name, parameter), (reference_name, reference) in zip(
        model.named_parameters(), full_batch.named_parameters(), strict=True
    ):
        if name != reference_name or (parameter.grad is None) != (reference.grad is None):
            raise ValueError(f"Gradient layout mismatch for {name}")
        if parameter.grad is None:
            continue
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=0.02, atol=1e-5)
        grad = parameter.grad
        if not torch.isfinite(grad).all().item():
            raise ValueError(f"Non-finite gradient for {name}")
        maximum_gradient_difference = max(
            maximum_gradient_difference, (grad - reference.grad).abs().max().item()
        )
        checked += 1
        if updated_parameter is None and grad.abs().max().item() > 0:
            updated_parameter = parameter
    if updated_parameter is None:
        raise ValueError("No parameter received a nonzero gradient")
    before = updated_parameter.detach().clone()
    accumulated_optimizer.step()
    reference_optimizer.step()
    max_update = (updated_parameter.detach() - before).abs().max().item()
    if max_update <= 0:
        raise ValueError("Optimizer step left the checked parameter unchanged")
    for parameter, reference in zip(model.parameters(), full_batch.parameters(), strict=True):
        torch.testing.assert_close(parameter, reference, rtol=5e-4, atol=3e-6)
    return {
        "model_class": type(model).__name__,
        "layers": text.layer_types,
        "parameters": sum(param.numel() for param in model.parameters()),
        "reference_loss": reference_loss.item(),
        "accumulation_loss": accumulation_loss.item(),
        "gradient_tensors_checked": checked,
        "maximum_gradient_difference": maximum_gradient_difference,
        "max_parameter_update": max_update,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tiny-cpu", action="store_true", help="Run the small correctness test on CPU only")
    args = parser.parse_args()
    torch.set_num_threads(1 if args.tiny_cpu else 8)
    repo, model_type, text_type, layers = MODELS[args.model]
    path = args.inputs / "models" / repo
    manifest = json.loads((args.inputs / "manifests" / f"{path.name}.json").read_text())
    if manifest["repo"] != repo:
        raise ValueError(f"Unexpected manifest for {repo}")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != model_type or config.get_text_config().model_type != text_type:
        raise ValueError(f"Unexpected model configuration for {repo}")
    device = torch.device("cpu" if args.tiny_cpu else "cuda:0")
    result = {
        "repo": repo,
        "revision": manifest["revision"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
    }
    print(json.dumps(result), flush=True)
    if not args.tiny_cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot see the GPU assigned to this job")
        torch.cuda.set_device(device)
        # Initialize the device allocator before resetting its counters.
        torch.empty(1, device=device)
        result["gpu"] = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
        result["checkpoint"] = check_checkpoint(path, config, device)
        print(json.dumps({"checkpoint_pass": result["checkpoint"]}), flush=True)
    result["small_update"] = check_update(config, layers, device)
    result["status"] = "PASS"
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
