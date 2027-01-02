"""Check extracted Widar3 gesture files against the published ZIP directories."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zlib


def checksum(path):
    value = 0
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            value = zlib.crc32(chunk, value)
    return value


def signature(entries):
    # Hash the sorted ZIP metadata triples, independent of archive layout.
    h = hashlib.sha256()
    for name, size, crc in entries:
        h.update(f"{name}\t{size}\t{crc:08x}\n".encode("utf-8"))
    return h.hexdigest()


def check(root, workers, *, verbose=False):
    groups = json.loads(Path(__file__).with_name("sources.json").read_text())
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in groups:
            folder = root / group["date"] / group["user"]
            with os.scandir(folder) as entries:
                files = sorted((f.name, f.stat().st_size) for f in entries if f.name.endswith(".dat"))
            if len(files) != group["raw_count"]:
                raise ValueError(f"Unexpected file count in {folder}")
            crcs = pool.map(checksum, (folder / name for name, _ in files))
            value = signature((name, size, crc) for (name, size), crc in zip(files, crcs, strict=True))
            if value != group["zip_entries_sha256"]:
                raise ValueError(f"File names, sizes or CRCs differ in {folder}")
            total += len(files)
            if verbose:
                print(group["date"], group["user"], len(files), "matched", flush=True)
    print(f"Matched {total} captures in {len(groups)} groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the date folders")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verbose", action="store_true", help="Report each verified group")
    args = parser.parse_args()
    check(args.root, args.workers, verbose=args.verbose)
