"""Deterministic, bounded Stim sampling in persistent process workers."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import stim


@dataclass(frozen=True)
class Chunk:
    id: int
    start: int
    count: int
    seed: int


def chunk_plan(circuit_text, execution):
    """A fixed partition seeded by master seed, physical circuit, and chunk ID."""
    point = int.from_bytes(blake2b(circuit_text.encode(), digest_size=8).digest(), "little")
    size = execution["chunk_size"]
    for cid, offset in enumerate(range(0, execution["shots"], size)):
        seed = np.random.SeedSequence([execution["seed"], point, cid]).generate_state(1, dtype=np.uint64)
        yield Chunk(cid, offset, min(size, execution["shots"] - offset), int(seed[0]))


def draw(circuit, task):
    start = perf_counter()
    sampler = circuit.compile_detector_sampler(seed=task.seed)
    detectors, labels = sampler.sample(task.count, separate_observables=True)
    return task, detectors, labels, perf_counter() - start


_worker_circuit = None


def _init_worker(circuit_text):
    global _worker_circuit
    _worker_circuit = stim.Circuit(circuit_text)


def _sample_worker(task):
    return draw(_worker_circuit, task)


def sample_chunks(circuit, tasks, *, workers, max_inflight):
    """Yield declared chunk order regardless of worker completion order."""
    if workers == 1:
        for task in tasks:
            yield draw(circuit, task)
        return
    tasks = iter(tasks)
    pool = ProcessPoolExecutor(max_workers=min(workers, max_inflight), mp_context=get_context("spawn"),
                               initializer=_init_worker, initargs=(str(circuit),))
    pending = deque()
    try:
        for _ in range(max_inflight):
            task = next(tasks, None)
            if task is None:
                break
            pending.append(pool.submit(_sample_worker, task))
        while pending:
            yield pending.popleft().result()
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(_sample_worker, task))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
