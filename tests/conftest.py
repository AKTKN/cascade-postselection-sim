from pathlib import Path

import pytest

from cascade_postselection.config import resolve_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def make_config(tmp_path):
    def factory(name="run", workers=1, baselines=(), retain=True, **sections):
        source = {
            "name": "paired-test",
            "profile": "stim-small",
            "circuit": {"p": 0.03},
            "decoder": {"baselines": list(baselines)},
            "execution": dict(shots=23, seed=819, chunk_size=5, workers=workers, batch_size=3, max_inflight=2),
            "output": dict(directory=name, retain_samples=retain, shard_chunks=2, compression=5),
        }
        for section, overrides in sections.items():
            source.setdefault(section, {}).update(overrides)
        return resolve_config(source, tmp_path)
    return factory
