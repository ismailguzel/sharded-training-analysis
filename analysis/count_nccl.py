"""Read original per-rank NCCL logs. Emit type-resolved counts without modifying any input."""
import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

# ncclDataType_t, NVIDIA nccl.h
WIDTH = (1, 1, 4, 4, 8, 8, 2, 4, 8, 2, 1, 1)
CALL = re.compile(rb'NCCL INFO (AllReduce|AllGather|ReduceScatter|Broadcast|Reduce|SendRecv|AllToAll|Send|Recv|Gather|Scatter): opCount .*? count (\d+) datatype (\d+).*?\[nranks=(\d+)\]')

def audit(folder, ranks):
    if ranks < 1:
        raise ValueError("expected a positive rank count")
    logs = sorted(p for p in folder.glob('nccl.*') if p.name.endswith(('.log', '.log.gz')))
    if len(logs) != ranks or len({p.name.removesuffix('.gz') for p in logs}) != ranks:
        raise ValueError(f'{folder}: expected {ranks} distinct rank logs, found {len(logs)}')
    counts = collections.defaultdict(lambda: [0, 0])
    digests = {}
    for path in logs:
        digest = hashlib.sha256()
        hits = 0
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rb') as lines:
            for line in lines:
                digest.update(line)
                if b'opCount' not in line:
                    continue
                m = CALL.search(line)
                if m:
                    name, count, dtype, nranks = m.groups()
                    dtype = int(dtype)
                    if dtype >= len(WIDTH):
                        raise ValueError(f'{path.name}: unknown type {dtype}')
                    bucket = counts[name.decode(), dtype, int(nranks)]
                    bucket[0] += 1
                    bucket[1] += int(count)
                    hits += 1
                elif b'opCount' in line and b' INFO ' in line:
                    raise ValueError(f'{path.name}: unclassified collective record')
        if not hits:
            raise ValueError(f'{path.name}: no collective records')
        digests[path.name] = digest.hexdigest()
    return {'sha256_uncompressed': digests, 'groups': [
        dict(collective=name, dtype=dtype, nranks=nranks, calls=n, elements=e,
             bytes=e*WIDTH[dtype])
        for (name, dtype, nranks), (n,e) in sorted(counts.items())]}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_directory', type=Path)
    ap.add_argument('--ranks', required=True, type=int)
    args = ap.parse_args()
    out = audit(args.run_directory, args.ranks)
    print(json.dumps(out, indent=2))
