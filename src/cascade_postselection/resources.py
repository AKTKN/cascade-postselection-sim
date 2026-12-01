"""Explicit pre-job preparation of official checkpoints and the Relay circuit."""

import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.parse import quote
from urllib.request import urlopen

from cascade_decoder.references import RELAY_BB72_FILE, RELAY_BB72_SHA256, RELAY_REVISION, UPSTREAM_REVISION

from .storage import atomic_writer

CHECKPOINTS = {
    "cascade_d13/CS13/final_ema.pt": "d43ac47e8fc35e82326483a01b93ef57b460122e7ba8f1ba7976b85b7d8dcaf4",
    "cascade_bb72/C14.pt": "d5aaadf3ba70ed58a14e889f8d14d56f6e44a2c97aa5b4c4446d4f4472f4af90",
    "cascade_bb72/C14p.pt": "ca8039104ccc4011a489b716333b1b26611c8e328f193dff30900079eb642645",
    "cascade_bb72/C6.pt": "5bc30d4c87e0d974ea7f2a553e689a9b083e73f0a5449251b8f87f957c41ea4f",
    "cascade_bb72/C6p.pt": "d7e7ebc0b1a898068ae8650284ecb62bc9e11c68e6c51da4096d5dcc22cd6bf4",
}


def _checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_file(destination, checksum, url, source=None):
    if destination.exists():
        if _checksum(destination) != checksum:
            raise ValueError(f"existing resource fails its published checksum: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_writer(destination) as output:
        if source and source.is_file():
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, output)
        else:
            with urlopen(url, timeout=60) as stream:
                shutil.copyfileobj(stream, output)
        output.flush()
        if _checksum(Path(output.name)) != checksum:
            raise ValueError(f"downloaded or copied resource fails its published checksum: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--decoder", type=Path)
    args = parser.parse_args()
    relay = f"https://raw.githubusercontent.com/trmue/relay/{RELAY_REVISION}/tests/testdata/bicycle_bivariate/"
    upstream = f"https://raw.githubusercontent.com/a85tract/CoDecoder/{UPSTREAM_REVISION}/weights/"
    prepare_file(args.directory / "bb72_relay_p003.stim", RELAY_BB72_SHA256, relay + quote(RELAY_BB72_FILE))
    for name, checksum in CHECKPOINTS.items():
        prepare_file(args.directory / "checkpoints" / name, checksum, upstream + quote(name),
                     args.decoder / "weights" / name if args.decoder else None)
    print(args.directory.resolve())


if __name__ == "__main__":
    main()
