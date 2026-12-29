#!/usr/bin/env python3
"""Pack pinned WikiText-103 train articles into fixed-size token blocks."""

import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import transformers


BLOCK_SIZE = 4096
SEED = 1234
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET = "datasets/salesforce--wikitext/wikitext-103-raw-v1"
MODELS = {"qwen9": "Qwen/Qwen3.5-9B", "gemma12": "google/gemma-4-12B"}
TITLE = re.compile(r"^=\s+[^=\s].*?\s+=$")


def articles(files):
    """Join WikiText rows from each article, retaining headings in the text."""
    previous = []
    for file in files:
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(batch_size=2048, columns=["text"]):
            for item in batch.column(0).to_pylist():
                for row in item.rstrip("\n").split("\n"):
                    if TITLE.fullmatch(row.strip()) and any(line.strip() for line in previous):
                        yield "\n".join(previous)
                        previous = []
                    previous.append(row)
    if any(row.strip() for row in previous):
        yield "\n".join(previous)


def pack(tokenizer, docs, order, output):
    tail = np.empty(0, dtype="<u4")
    blocks = 0
    file_hash = hashlib.sha256()
    eos = tokenizer.eos_token_id
    if eos is None or not 0 <= eos < len(tokenizer):
        raise ValueError("Tokenizer has no valid EOS token")
    with output.open("xb") as stream:
        for start in range(0, len(order), 32):
            batch = [docs[index] for index in order[start:start + 32]]
            ids = tokenizer(batch, add_special_tokens=False, return_attention_mask=False,
                            return_token_type_ids=False, truncation=False, verbose=False)["input_ids"]
            next_tokens = np.fromiter(chain.from_iterable(chain(seq, (eos,)) for seq in ids), dtype="<u4")
            if int(next_tokens.max()) >= len(tokenizer):
                raise ValueError("Tokenizer emitted a token outside its vocabulary")
            joined = np.concatenate((tail, next_tokens))
            block_count = len(joined) // BLOCK_SIZE
            edge = block_count * BLOCK_SIZE
            payload = joined[:edge].tobytes()
            stream.write(payload)
            file_hash.update(payload)
            blocks += block_count
            tail = joined[edge:].copy()
    if output.stat().st_size != 4 * blocks * BLOCK_SIZE:
        raise ValueError("Packed file size does not match the full blocks written")
    if blocks < 5120:
        raise ValueError(f"Only {blocks} blocks written, need at least 5120 for the planned 40 steps")
    return {
        "file": output.name, "dtype": "<u4", "shape": [blocks, BLOCK_SIZE],
        "input_tokens": blocks * BLOCK_SIZE, "discarded_tail_tokens": len(tail),
        "eos_token_id": eos, "sha256": file_hash.hexdigest(), "bytes": output.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    files = sorted((args.inputs / DATASET).glob("train-*.parquet"))
    if len(files) != 2:
        raise ValueError(f"Expected the two pinned WikiText train parts, got {files}")
    docs = list(articles(files))
    if len(docs) < 1000:
        raise ValueError(f"Article boundary parsing produced only {len(docs)} articles")
    order = np.random.default_rng(SEED).permutation(len(docs)).astype("<u4")
    order_hash = hashlib.sha256(order.tobytes()).hexdigest()
    (work / "article-order.u32").write_bytes(order.tobytes())
    manifest = {
        "dataset": "Salesforce/wikitext",
        "revision": DATASET_REVISION,
        "config": "wikitext-103-raw-v1", "split": "train",
        "parquet_files": [str(file.relative_to(args.inputs)) for file in files],
        "articles": len(docs), "seed": SEED, "article_order_sha256": order_hash,
        "boundary": "top-level WikiText title rows; append EOS per article; concatenate into full blocks",
        "transformers_version": transformers.__version__, "numpy_version": np.__version__,
        "models": {},
    }
    print(f"Read {len(docs)} articles", flush=True)
    for label, repo in MODELS.items():
        path = args.inputs / "models" / repo
        source = json.loads((args.inputs / "manifests" / f"{path.name}.json").read_text())
        if source["repo"] != repo:
            raise ValueError(f"Wrong tokenizer manifest for {repo}")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError(f"Expected the fast tokenizer for {repo}")
        spec = pack(tokenizer, docs, order, work / f"{label}.train.u32")
        manifest["models"][label] = {
            "repo": repo, "revision": source["revision"], "tokenizer_class": type(tokenizer).__name__, **spec,
        }
        print(json.dumps(manifest["models"][label]), flush=True)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    work.rename(args.out)


if __name__ == "__main__":
    main()
