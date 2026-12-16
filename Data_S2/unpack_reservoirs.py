"""Restore the paired fixed-panel NPZ reservoirs and check the v45 SHA-256 identities."""
import argparse
import hashlib
import io
import json
import lzma
from pathlib import Path
import tempfile
import tarfile
import zipfile

import numpy as np


def mantissa_log_prediction(depth, count):
    """A portable binary64 predictor; stored integer corrections preserve every input bit."""
    scaled = count * (10000.0 / depth)
    mantissa, exponent = np.frexp(1.0 + scaled)
    below = mantissa < 0.7071067811865476
    mantissa = np.where(below, 2.0 * mantissa, mantissa)
    exponent = exponent - below
    t = (mantissa - 1.0) / (mantissa + 1.0)
    square = t * t
    series = np.full_like(t, 1.0 / 25)
    for denominator in range(23, 0, -2):
        series = series * square + 1.0 / denominator
    return (2 * t) * series + exponent * 0.6931471805599453


def readouts(data):
    depth = data['depth'].astype('uint64')
    counts = data['counts'].astype('uint64')
    keys = (depth[:, :, None] << 32) + counts
    unique, index = np.unique(keys, return_inverse=True)
    denominator = (unique >> 32).astype('float64')
    numerator = (unique & 0xffffffff).astype('float64')
    template = mantissa_log_prediction(denominator, numerator)
    template.view('int64')[:] += data['template_residual']
    values = template[index.reshape(-1)].reshape(counts.shape) + data['center']
    positions = np.cumsum(data['gap'], dtype='int64')
    values.view('int64').reshape(-1)[positions] += data['value_residual']
    return values


def file_bytes(data, common_effects, panel):
    index = json.loads(data['index_json'].tobytes())
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as archive:
        for field in index[str(panel)]:
            name = field['name']
            if name == 'eff_q.npy':
                values = common_effects[:, :, panel * 50:(panel + 1) * 50]
                content = bytes.fromhex(field['header']) + values.astype('<f8', copy=False).tobytes()
            elif 'shape' in field:
                striped = data[field['key']]
                content = bytes.fromhex(field['header']) + striped.T.copy().tobytes()
            else:
                content = data[field['key']].tobytes()
            if hashlib.sha256(content).hexdigest() != field['sha256']:
                raise ValueError('Restored array differs from v45: ' + name)
            member = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.create_version = 45
            member.extract_version = 45
            member.external_attr = 0o600 << 16
            member.compress_type = zipfile.ZIP_DEFLATED
            # The two original writers used distinct ZIP64 local-header settings.
            with archive.open(member, 'w', force_zip64=bool(panel)) as handle:
                handle.write(content)
    return out.getvalue()


def delta_bytes(original, base, row):
    data = bytearray()
    offset = 0
    for pos, start, count in row['blocks']:
        gap = pos - len(data)
        data.extend(original[offset:offset + gap])
        offset += gap
        if original[offset:offset + count] != base[start:start + count]:
            raise ValueError('Online panels disagree on a shared block')
        offset += count
    data.extend(original[offset:])
    return bytes(data)


def install_file(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as fh:
        temp = Path(fh.name)
        try:
            fh.write(content)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def unpack_reference_tables(packed, destination):
    checks = json.loads((packed / 'reference_table_sha256.json').read_text())
    groups = {'baseline_confirmation', 'new_target_validation', 'independent_results_audit', 'results'}
    contents = {}
    with tarfile.open(packed / 'reference_tables.tar.xz', 'r:xz') as archive:
        for member in archive:
            name = member.name
            path = Path(name)
            if (name not in checks or name in contents or not member.isfile() or
                    path.is_absolute() or '..' in path.parts or path.parts[0] not in groups):
                raise ValueError('Unexpected archived reference table: ' + name)
            raw = archive.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != checks[name]:
                raise ValueError('Incorrect reference table: ' + name)
            contents[name] = raw
    if contents.keys() != checks.keys():
        raise ValueError('Missing reference tables')
    for name, raw in contents.items():
        install_file(destination / name, raw)


def unpack(destination):
    destination = Path(destination)
    root = Path(__file__).resolve().parent
    rows = json.loads((root / 'original_files.json').read_text())
    unpack_reference_tables(root / 'packed', destination)
    for source in ('RPE1', 'K562_essential', 'Jurkat', 'HepG2'):
        base_key = f'caches/{source}/genes_online.npz'
        panel_key = f'validation_caches/{source}/genes_online.npz'
        panel_row = rows[panel_key]
        packed = root / 'packed' / (source + '.xz')
        with lzma.open(packed, 'rb') as reader:
            with np.load(io.BytesIO(reader.read()), allow_pickle=False) as data:
                effects = readouts(data)
                base = file_bytes(data, effects, 0)
                second = file_bytes(data, effects, 1)
        for name, content, expected in [
                (base_key, base, rows[base_key]['sha256']),
                (panel_key, second, panel_row['sha256'])]:
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError('Array members passed, but reconstructed ZIP bytes differ: ' + name)
        delta = delta_bytes(second, base, panel_row)
        if hashlib.sha256(delta).hexdigest() != panel_row['delta_sha256']:
            raise ValueError('Incorrect panel delta: ' + source)
        for name, content in [(base_key, base), (panel_key + '.delta', delta)]:
            install_file(destination / name, content)
        print('Restored v45 reservoirs:', source, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='Data_S2 in the extracted work directory')
    unpack(parser.parse_args().destination)
