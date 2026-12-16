"""Restore the article's checked numerical source files into a PRW runtime tree."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent


def decode_array(meta, blob):
    dtype = np.dtype(meta["dtype"])
    shape = tuple(meta["shape"])
    count = int(np.prod(shape, dtype=np.int64))
    item_size = dtype.itemsize
    encoded = np.frombuffer(blob, dtype=np.uint8)
    if meta["codec"] == "bitplanes":
        width = (count + 7) // 8
        bits = np.unpackbits(encoded.reshape(item_size * 8, width), axis=1)[:, :count]
        plain = np.packbits(bits.T, axis=1).tobytes()
    else:
        plain = encoded.reshape(item_size, count).T.copy().tobytes()
    if hashlib.sha256(plain).hexdigest() != meta["sha256"]:
        raise ValueError("Array checksum mismatch")
    array = np.frombuffer(plain, dtype=dtype).reshape(shape)
    return np.asfortranarray(array) if meta.get("fortran") else array


def stored_npz(arrays):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            content = io.BytesIO()
            np.lib.format.write_array(content, array, version=(1, 0), allow_pickle=False)
            header = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            header.create_system = 3
            header.external_attr = 0o600 << 16
            archive.writestr(header, content.getvalue())
    return output.getvalue()


def unpack(record, blobs):
    if record["format"] == "npz":
        arrays = {name: decode_array(meta, blobs[meta["blob"]])
                  for name, meta in record["arrays"].items()}
        return stored_npz(arrays)
    data = blobs[record["blob"]]
    if record["format"] == "columns":
        rows = record["rows"]
        columns = np.array(data.split(b"\x00"), dtype=object).reshape(-1, rows)
        return b"".join(b",".join(row) for row in columns.T)
    return data


def restore(work_tree):
    target = work_tree.resolve() / "Data_S1"
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(HERE / "journal_data.tar.xz", "r:xz") as archive:
        manifest = json.load(archive.extractfile("index.json"))
        blobs = {}
        for member in archive:
            if member.name == "index.json":
                continue
            raw = archive.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != member.name:
                raise ValueError(f"Invalid source-data payload: {member.name}")
            blobs[member.name] = raw
    for name, record in manifest.items():
        path = target / name
        if not path.resolve().is_relative_to(target):
            raise ValueError(f"Invalid source-data path: {name}")
        raw = unpack(record, blobs)
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Source-data file mismatch: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_tree", type=Path)
    restore(parser.parse_args().work_tree)
