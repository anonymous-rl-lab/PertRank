"""Restore retained numerical inputs into an external publication work tree."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

HERE = Path(__file__).resolve().parent
PREFIX = Path("Data_S1/source_data/v35/native_baselines")


def restore(work_tree):
    target = work_tree.resolve() / PREFIX
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(HERE / "native_data.tar.xz", "r:xz") as archive:
        manifest = json.load(archive.extractfile("index.json"))
        blobs = {}
        for member in archive:
            if member.name == "index.json":
                continue
            raw = archive.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != member.name:
                raise ValueError(f"Retained input checksum mismatch: {member.name}")
            blobs[member.name] = raw
    def read_array(record):
        dtype = np.dtype(record["dtype"])
        shape = record["shape"]
        block = np.frombuffer(blobs[record["blob"]], dtype=np.uint8)
        raw = block.reshape(dtype.itemsize, -1).T.copy().tobytes()
        array = np.frombuffer(raw, dtype=dtype).reshape(shape)
        return array

    def decode(record):
        encoding = record.get("encoding", "raw")
        if encoding == "block_counts":
            counts = read_array(record["counts"])
            totals = read_array(record["total"])
            reverse = read_array(record["reverse"])
            array = (counts.astype(np.float64) / totals[:, None])[:, reverse]
        elif encoding == "dictionary":
            array = read_array(record["levels"])[read_array(record["indices"])]
        elif encoding == "raw":
            array = read_array(record)
        else:
            raise ValueError(f"Unknown array encoding: {encoding}")
        if hashlib.sha256(array.tobytes()).hexdigest() != record["array_sha256"]:
            raise ValueError("Array restoration failed")
        return array

    for rel, record in manifest.items():
        path = target / rel
        if not path.resolve().is_relative_to(target):
            raise ValueError(f"Unexpected input path: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".npz"):
            np.savez(path, **{name: decode(meta) for name, meta in record.items()})
        else:
            path.write_bytes(blobs[record])
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work_tree", type=Path)
    restore(cli.parse_args().work_tree)
