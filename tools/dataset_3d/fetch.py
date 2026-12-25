#!/usr/bin/env python3
"""Fetch a fixed sample of an external 3D dataset, outside git (docs/model-sources.md, issue #10).

    uv run --with huggingface_hub --with pyarrow tools/dataset_3d/fetch.py --n 50 --seed 0
    python3 tools/dataset_3d/fetch.py --n 50 --seed 0 --offline      # re-check what is on disk, no download

scenario-labs/3d-collection: data/train-00000-of-00001.parquet, then N of its GLB outputs drawn with `seed`
(huggingface_hub.snapshot_download with allow_patterns), each SHA-256 checked against the parquet.
A missing file, a file without the glTF magic or a wrong hash exits 1; so does an index with no GLB.
Destination $CF_PAPER/datasets/scenario-3d/ (--dest overrides); the drawn list goes to sample.json there.
"""
import argparse
import hashlib
import json
import os
import pathlib
import random
import sys

SOURCES = {"scenario": ("scenario-labs/3d-collection", "scenario-3d")}
PARQUET = "data/train-00000-of-00001.parquet"


def scenario_glbs(rows):
    """[(path, sha256)] of every GLB output of the parquet rows, sorted by path."""
    return sorted({(o["path"], o["sha256"]) for r in rows for o in (r.get("outputs") or [])
                   if str(o.get("path", "")).lower().endswith(".glb")})


def sample(items, n, seed):
    """The fixed draw: the same items for the same (items, n, seed)."""
    return sorted(random.Random(seed).sample(items, min(n, len(items))))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def problem(path, digest):
    """Why the downloaded file is not the one the index lists, or None."""
    if not path.is_file():
        return "missing"
    with open(path, "rb") as f:
        if f.read(4) != b"glTF":
            return "not a GLB"
    if digest and sha256(path) != digest:
        return "sha256 mismatch"
    return None


def bad_files(dest, picked):
    """{relative path: problem} of the picked [(path, sha256 | None)] under `dest`."""
    found = {rel: problem(dest / rel, digest) for rel, digest in picked}
    return {rel: why for rel, why in found.items() if why}


def download(repo, dest, patterns):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest, allow_patterns=patterns)


def read_rows(dest):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("the parquet needs pyarrow: uv run --with huggingface_hub --with pyarrow tools/dataset_3d/fetch.py")
    return pq.read_table(dest / PARQUET).to_pylist()


def dest_of(dest, folder):
    if dest:
        return dest
    paper = os.environ.get("CF_PAPER")
    if not paper:
        sys.exit("set CF_PAPER (the folder outside git) or pass --dest")
    return pathlib.Path(paper) / "datasets" / folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="scenario", choices=sorted(SOURCES))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dest", type=pathlib.Path, help="default $CF_PAPER/datasets/<source folder>/")
    ap.add_argument("--offline", action="store_true", help="no download: check the files already under the destination")
    a = ap.parse_args(argv)
    repo, folder = SOURCES[a.source]
    dest = dest_of(a.dest, folder)
    if not a.offline:
        download(repo, dest, [PARQUET])
    items = scenario_glbs(read_rows(dest))
    if not items:
        sys.exit(f"{repo}: no GLB in the index")
    picked = sample(items, a.n, a.seed)
    if not a.offline:
        download(repo, dest, [rel for rel, _ in picked])
    (dest / "sample.json").write_text(json.dumps({"repo": repo, "seed": a.seed, "n": a.n,
                                                  "files": [rel for rel, _ in picked]}, indent=1))
    bad = bad_files(dest, picked)
    for rel, why in sorted(bad.items()):
        print(f"FAIL {rel}: {why}", file=sys.stderr)
    print(f"{len(picked) - len(bad)}/{len(picked)} GLB ok under {dest}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
