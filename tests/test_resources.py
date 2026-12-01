import hashlib

import pytest

from cascade_postselection.resources import prepare_file


def test_prepare_validates_before_publishing_and_can_be_repeated(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"checkpoint")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "nested/file"
    with pytest.raises(ValueError, match="checksum"):
        prepare_file(destination, "invalid", "unused", source)
    assert not destination.exists()
    prepare_file(destination, checksum, "unused", source)
    source.unlink()
    prepare_file(destination, checksum, "must not download", source)
    assert destination.read_bytes() == b"checkpoint"
    destination.write_bytes(b"changed")
    with pytest.raises(ValueError, match="existing resource"):
        prepare_file(destination, checksum, "unused", source)
