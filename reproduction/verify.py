"""Check the public data, training inputs and offline reports. Standard Python 3.10+."""
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

if not __debug__:
    raise RuntimeError("Verification requires assertions")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONFIG = ROOT / "mn5/configs"
S1 = ROOT / "shard-placement/shard-evidence.zip"
S1_SHA = "f1e56351137479df4021ee7126a2e8a0a38ca0cd4026f415526e564f82f36205"
S2 = ROOT / "shard-placement/mn5-audit.zip"
S2_SHA = "c9d93cda1efdb6fa5056b5a5bc7113d336147a5a20a482639ff82c186a812f84"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(script):
    return subprocess.check_output([sys.executable, "-I", str(script)], cwd=script.parent)


def check_configs():
    truba = json.loads((ROOT / "truba/configs/provenance.json").read_text())
    assert sha(ROOT / "truba/src/train.py") == truba["public_train_sha256"]
    assert sha(ROOT / "truba/configs/common.yaml") == truba["public_common_yaml_sha256"]
    model = json.loads((CONFIG / "manifests/Qwen3.6-27B.json").read_text())
    assert model["config_sha256"] == truba["config_sha256"]
    assert model["revision"] == truba["matched_revision"]
    assert model["config_sha256"] == json.loads((DATA / "versions.json").read_text())["qwen27_input_sha256"]["config.json"]
    settings = []
    for platform in ("truba", "mn5"):
        base = ROOT / platform / "configs"
        # Both YAML files contain a flat mapping with single-line values.
        fields = {}
        for line in (base / "common.yaml").read_text().splitlines():
            raw = line.split("#", 1)[0].strip()
            if raw:
                name, value = raw.split(":", 1)
                fields[name] = value.strip()
        fields.pop("model_name")
        settings.append(fields)
        for name, toggle in (("s1_zero3", True), ("s2_zero3_nooverlap", False)):
            zero = json.loads((base / ("ds_" + name + ".json")).read_text())["zero_optimization"]
            assert zero["stage"] == 3 and zero["overlap_comm"] is toggle
    assert settings[0] == settings[1]
    for key, value in dict(seq_len=4096, micro_batch=1, grad_accum=8, iters=80,
                           warmup_iters=10, profile_start=40, profile_end=50).items():
        assert int(settings[0][key]) == value
    print("Verified TRUBA training source and shared Qwen 27B settings.")


def check_designs():
    get_block = run_path(str(CONFIG / "block.py"))["get_block"]
    manifest = json.loads((CONFIG / "provenance.json").read_text())
    for spec in manifest.values():
        assert spec["measurement_sha256"].keys() == spec["source_sha256"].keys()
        for name, digest in spec["source_sha256"].items():
            if name.startswith(("mn5/src/m16/", "mn5/src/v16/", "mn5/src/pilot/", "mn5/src/m8/", "mn5/src/wiki/")):
                assert spec["measurement_sha256"][name] == digest
            assert sha(ROOT / name) == digest, name
    inputs = json.loads((DATA / "versions.json").read_text())
    assert sha(ROOT / "mn5/src/pilot/qwen9_mesh.py") == inputs["qwen_mesh_pilot_sha256"]
    for key, source in (("qwen", "Qwen3.5-9B"), ("gemma", "gemma-4-12B")):
        model = json.loads((CONFIG / "manifests" / (source + ".json")).read_text())
        assert model == {k: inputs["preflight"][key][k] for k in ("repo", "revision")}
    protocol = json.loads((DATA / "protocol.json").read_text())
    blocks = defaultdict(list)
    for row in rows(DATA / "mn5/conditions.csv"):
        blocks[row["allocation"]].append(row)
    assert len(blocks) == 36
    for label, batch in blocks.items():
        series, count, length, index = label.split("-")
        block = get_block(series, int(length), int(index))
        assert int(count) == block.get("gpus", 16) and int(length) == block["sequence_length"]
        if series in ("m8", "g8"):
            raw = (json.dumps(block, indent=2) + "\n").encode()
            assert hashlib.sha256(raw).hexdigest() == manifest[series]["block_design_sha256"][int(index)-1]
            assert block["hsdp4"]["L"] == protocol[series + "_local"]
        if series in ("m16", "v16"):
            assert block == protocol["design"][length][int(index)-1]
        if series == "wiki":
            assert block["source_rows"] == protocol["wiki_windows"][int(index)-1]
        incomplete = label == "v16-16-4096-3"
        observed = {int(r["order"]): r["condition"] for r in batch}
        planned = dict(enumerate(block["order"], 1))
        missing = {"X-D", "L-D"} if incomplete else set()
        assert len(observed) == len(batch)
        assert observed == {i: c for i, c in planned.items() if c not in missing}, label
        assert all(r["included"] == ("0" if incomplete else "1") for r in batch)
    spec = json.loads((ROOT / "truba/configs/experiments.json").read_text())
    counts = Counter((r["condition"], int(r["gpus"])) for r in rows(DATA / "truba/conditions.csv"))
    assert counts == {(c, n): spec["timing_launches_per_cell"]
                      for c, sizes in spec["gpus_by_strategy"].items() for n in sizes}
    profiles = Counter((r["condition"], int(r["gpus"])) for r in rows(DATA / "truba/truba-ranks.csv"))
    assert profiles == {key: key[1] for key in counts}
    print("Verified MN5 source digests and 36 planned timing blocks (one incomplete).")
    print("Verified 51 TRUBA timings, 17 profiles and 328 rank records.")


def check_profiles():
    archive = ROOT / "shard-placement/nsight-mn5.zip"
    assert sha(archive) == "9e5d7b24f9ff21e937ac0296f391d1c079e13fbf1b730856d970b4a580484ddb"
    manifest = json.loads((CONFIG / "provenance.json").read_text())
    layouts = run_path(str(ROOT / "mn5/src/plan.py"))["pilot"]()["blocks"]
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        z.extractall(tmp)
        assert z.read("exposure.csv") == (DATA / "mn5/nsight-exposure.csv").read_bytes()
        assert json.loads(z.read("qwen2048.json")) == json.loads((DATA / "mn5/diagnostics.json").read_text())["qwen"]
        digests = json.loads(z.read("launch_digests.json"))
        for name, spec in json.loads(z.read("designs.json")).items():
            assert spec["mesh"] == layouts[spec["layout"] - 1]["hsdp4"]
            group = manifest["profile4096-" + name.split("-")[0]]
            inputs = {Path(k).name: v for k, v in group["measurement_sha256"].items()}
            assert inputs | group["other_inputs"] == digests[name]
        script = ROOT / "reproduction/replay_nsight.py"
        assert z.read(script.name) == script.read_bytes()
        assert run(script) == run(Path(tmp) / script.name)
    print("Verified S3, 192 rank summaries and four exposure contrasts.")


def check_archive():
    assert sha(S1) == S1_SHA
    with ZipFile(S1) as archive, tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        archive.extractall(work)
        for file in ("conditions.csv", "rank0_steps.csv"):
            combined = []
            for cluster in ("mn5", "truba"):
                combined.extend((DATA / cluster / file).read_bytes().splitlines()[1:])
            assert Counter(combined) == Counter(archive.read(file).splitlines()[1:]), file
        for file in ["mn5/diagnostics.json", "truba/truba-ranks.csv", "truba/truba-match.csv",
                     "truba/truba-volume.csv", "truba/truba-counts.csv"]:
            assert (DATA / file).read_bytes() == archive.read(Path(file).name)
        s1_report = run(work / "replay.py")
    assert run(ROOT / "reproduction/replay.py") == s1_report
    assert run(ROOT / "shard-placement/evidence/replay.py") == s1_report
    truba_report = run(ROOT / "truba/analysis/analyze.py")
    assert run(ROOT / "analyze.py") == truba_report
    assert sha(S2) == S2_SHA
    with ZipFile(S2) as archive, tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        archive.extractall(work)
        fields = ("allocation", "condition", "included", "seconds", "peak_gib")
        expected = [{k: r[k] for k in fields} for r in rows(DATA / "mn5/conditions.csv")]
        assert json.loads(archive.read("reference.json")) == expected
        designs = json.loads((DATA / "protocol.json").read_text())["design"]
        slots = json.loads(archive.read("slots.json"))
        checked = 0
        for label, ranks in slots.items():
            series, _, length, block = label.split("-")
            if series not in ("m16", "v16"):
                continue
            layouts = designs[length][int(block) - 1]["hsdp4"]
            assert sorted(ranks) == list(range(16))
            replicas = {}
            for arm in ("L", "X"):
                groups = [[ranks[slot] for slot in row] for row in layouts[arm]]
                assert sorted(rank for row in groups for rank in row) == list(range(16))
                replicas[arm] = [set(col) for col in zip(*groups, strict=True)]
            assert replicas["L"] == replicas["X"]
            checked += 1
        assert checked == 16
        print("Verified replica sets from the physical slots of all 16 placement allocations.")
        qwen = json.loads(archive.read("qwen27.json"))
        for row in rows(DATA / "mn5/rank0_steps.csv"):
            case = qwen[row["allocation"]][row["condition"]]
            assert case["rank0_s"][int(row["step"])] == float(row["seconds"])
        run(work / "step_audit.py")
    print("The combined report matches S1 byte for byte. S2 verifies 182 MN5 summaries.")


if __name__ == "__main__":
    for folder in ("truba", "mn5", "reproduction"):
        for file in (ROOT / folder).rglob("*.py"):
            compile(file.read_bytes(), str(file), "exec")
    for md in ROOT.rglob("README.md"):
        for link in re.findall(r"\]\(([^)]+)\)", md.read_text()):
            if "://" not in link:
                assert (md.parent / link.split("#")[0]).exists(), (md, link)
    check_configs()
    check_designs()
    check_archive()
    check_profiles()
