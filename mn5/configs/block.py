"""Print one selected timing block as JSON without importing PyTorch."""
import argparse
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent


def get_block(series, length, block):
    if block not in range(1, 5):
        raise ValueError("Select block 1 through 4")
    if series in ("m16", "v16"):
        matrix = json.loads((HERE / "m16-design.json").read_text())
        return matrix["lengths"][str(length)][block - 1]
    if length != 4096:
        raise ValueError("Only m16 and v16 used both lengths")
    if series in ("m8", "g8"):
        build = run_path(str(HERE.parent / "src/m8/mn5_extra_design.py"))["design"]
        return build("qwen9" if series == "m8" else "gemma12", 8, block)
    if series == "wiki":
        wiki = json.loads((HERE / "wiki.json").read_text())
        return dict(block=block, gpus=16, sequence_length=length, warmup=10, measured=30,
                    source_rows=wiki["windows"][block-1], order=wiki["block_orders"][block-1])
    if series in ("b16", "b32"):
        qwen = json.loads((HERE / "qwen27.json").read_text())
        return dict(block=block, gpus=int(series[1:]), sequence_length=length,
                    order=qwen["orders"][block-1], strategies=qwen["strategies"],
                    steps=qwen["steps"], kept_zero_based_inclusive=qwen["kept_zero_based_inclusive"])
    raise ValueError("Unknown series")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=["m16", "v16", "m8", "g8", "wiki", "b16", "b32"])
    parser.add_argument("length", type=int, choices=(2048, 4096))
    parser.add_argument("block", type=int, choices=range(1, 5))
    args = parser.parse_args()
    try:
        print(json.dumps(get_block(args.series, args.length, args.block), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
