"""Atomically committed, Zstandard-compressed NumPy shards."""

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import zstandard


@contextmanager
def atomic_writer(path):
    """Publish a file atomically in its destination directory."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


def write_text(path, contents):
    with atomic_writer(path) as stream:
        stream.write(contents.encode())


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_shard(path, columns, metadata, level):
    """Bit-pack bool columns row-wise. Preserve numeric dtypes losslessly."""
    arrays, packed = {}, {}
    for name, values in columns.items():
        if name.startswith("__") or len(values) != metadata["stop"] - metadata["start"]:
            raise ValueError(f"invalid shard column {name}")
        if values.dtype == bool:
            packed[name] = list(values.shape[1:])
            arrays[name] = np.packbits(values.reshape(len(values), -1), axis=1, bitorder="little")
        elif values.dtype.kind in "iu" or values.dtype in (np.dtype("float32"), np.dtype("float64")):
            arrays[name] = values
        else:
            raise ValueError(f"unsupported storage dtype for {name}: {values.dtype}")
    meta = dict(metadata, packed=packed)
    arrays["__metadata"] = np.frombuffer(json.dumps(meta, allow_nan=False).encode(), dtype=np.uint8)
    # The inner ZIP uses uncompressed NPY members. One outer frame compresses all columns.
    with tempfile.SpooledTemporaryFile(max_size=8 * 2**20) as archive:
        np.savez(archive, **arrays)
        archive.seek(0)
        with atomic_writer(path) as stream:
            codec = zstandard.ZstdCompressor(level=level, write_checksum=True)
            codec.copy_stream(archive, stream)


def read_shard(path, select=None):
    """Read one shard and optionally unpack just the named columns."""
    with Path(path).open("rb") as stream, zstandard.ZstdDecompressor().stream_reader(stream) as decompressed:
        archive = io.BytesIO(decompressed.read())
    with np.load(archive, allow_pickle=False) as data:
        metadata = json.loads(data["__metadata"].tobytes())
        names = set(data.files) - {"__metadata"}
        if select is not None:
            if missing := set(select) - names:
                raise ValueError(f"{path} is missing columns: {sorted(missing)}")
            names = set(select)
        result = {}
        for name in sorted(names):
            values = data[name]
            if name in metadata["packed"]:
                shape = metadata["packed"][name]
                width = int(np.prod(shape, dtype=int))
                values = np.unpackbits(values, axis=1, count=width, bitorder="little").view(bool)
                values = values.reshape(len(values), *shape)
            if len(values) != metadata["stop"] - metadata["start"]:
                raise ValueError(f"{path} has an incorrect row count for {name}")
            result[name] = values
    return result, metadata
