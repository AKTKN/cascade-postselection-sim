"""Check every committed smoke row, summary count, and publication artifact."""

import argparse
import json
from pathlib import Path

import numpy as np
import stim

from cascade_postselection.circuits import build_circuit, decoder_geometry
from cascade_postselection.config import CLOSED, OPEN, load_config, require
from cascade_postselection.sampling import chunk_plan
from cascade_postselection.storage import read_shard


def verify(root):
    config = load_config(root / "config.yaml")
    state = json.loads((root / "run.json").read_text())
    report = json.loads((root / "analysis.json").read_text())
    sweep = json.loads((root / "physical_error.json").read_text())
    shots = config["execution"]["shots"]
    views = (CLOSED, OPEN)
    require(shots == state["completed_shots"] == report["completed_shots"] == 50_000,
            "expected 50,000 committed attempts")
    require(tuple(state["views"]) == views and tuple(report["views"]) == views, "both paired views are required")
    require(state["checkpoint"] == "C6p.pt" and config["circuit"]["noise"] == "depspam_fm",
            "the smoke run requires the released C6p checkpoint and fitted BB72 noise")
    circuit_text = (root / "circuit.stim").read_text()
    circuit = stim.Circuit(circuit_text)
    tasks = iter(chunk_plan(circuit_text, config["execution"]))
    shards = sorted((root / "shards").glob("*.npz.zst"))
    require(len(shards) == state["completed_shards"], "shard count differs from the commit record")

    offset, chunk_id = 0, 0
    scores = {view: [] for view in views}
    failures = {view: [] for view in views}
    spot_checks = []
    for index, shard in enumerate(shards):
        columns, meta = read_shard(shard)
        require((meta["start"], meta["first_chunk"]) == (offset, chunk_id) and
                meta["last_chunk"] >= chunk_id, "empty shard, missing chunk, or repeated chunk")
        for task_id in range(chunk_id, meta["last_chunk"] + 1):
            task = next(tasks)
            require(task.id == task_id, "unexpected chunk ID")
            start = task.start - offset
            rows = slice(start, start + task.count)
            replay_det, replay_labels = circuit.compile_detector_sampler(seed=task.seed).sample(
                task.count, separate_observables=True)
            np.testing.assert_array_equal(columns["detectors"][rows], replay_det)
            np.testing.assert_array_equal(columns["labels"][rows], replay_labels)
        labels = columns["labels"]
        require(task.start + task.count == meta["stop"] and len(labels) == meta["stop"] - offset,
                "committed extent differs from the chunk partition")
        for view in views:
            logits = columns[f"{view}.logical_logits"]
            require(logits.shape == labels.shape and np.isfinite(logits).all(), "invalid paired logits")
            np.testing.assert_array_equal(columns[f"{view}.logical_predictions"], logits > 0)
            mask = (logits > 0) != labels
            np.testing.assert_array_equal(columns[f"{view}.observable_failures"], mask)
            failed = mask.any(axis=1)
            np.testing.assert_array_equal(columns[f"{view}.block_failure"], failed)
            np.testing.assert_array_equal(columns[f"{view}.abs_logit"], np.abs(logits))
            score = columns[f"{view}.min_abs_logit"]
            require(np.isfinite(score).all(), "invalid ranking score")
            np.testing.assert_array_equal(score, np.abs(logits).min(1))
            scores[view].append(score)
            failures[view].append(failed)
        if index in {0, len(shards) // 2, len(shards) - 1}:
            batch = slice(0, config["execution"]["batch_size"])
            spot_checks.append((
                columns["detectors"][batch].copy(),
                {view: columns[f"{view}.logical_logits"][batch].copy() for view in views},
            ))
        offset, chunk_id = meta["stop"], meta["last_chunk"] + 1
    require(offset == shots and chunk_id == state["completed_chunks"] and next(tasks, None) is None,
            "the committed ranges do not cover the complete shot plan")

    _check_frozen_predictions(config, state, spot_checks)
    for view in views:
        score, failed = np.concatenate(scores[view]), np.concatenate(failures[view])
        block = report["raw"][f"{view}.block_failure"]
        require(block["shots"] == shots and block["errors"] == int(failed.sum()), "block error count differs")
        for rows in report["curves"][f"{view}.min_abs_logit"].values():
            for row in rows:
                accepted = score >= row["threshold"]
                n, errors = int(accepted.sum()), int((accepted & failed).sum())
                require((row["shots"], row["errors"], row["acceptance"]) == (n, errors, n / shots),
                        "accepted counts differ from the saved thresholds")
                require(row["ler"] == (errors / n if n else None), "incorrect accepted-shot denominator")
        series, = [s for s in sweep["series"] if s["identity"]["view"] == view]
        point, = series["points"]
        require(point["physical_error_rate"] == config["circuit"]["p"] and
                point["block"]["shots"] == shots and point["block"]["errors"] == block["errors"],
                "physical-error point differs from the simulation")
        print(f"{view}: {block['errors']} block errors / {shots} attempts")
    for stem in ("postselection", "reliability", "physical_error"):
        for ext, header in (("pdf", b"%PDF"), ("png", b"\x89PNG\r\n\x1a\n")):
            with (root / f"{stem}.{ext}").open("rb") as stream:
                require(stream.read(len(header)) == header, f"invalid {stem}.{ext}")
    print(f"Verified {shots} unique attempts in {len(shards)} aligned paired shards and six figure exports")


def _check_frozen_predictions(config, state, batches):
    import torch
    from cascade_decoder import ObservationSpec, load_decoder

    torch.set_num_threads(config["execution"]["threads"])
    profile = build_circuit(config)
    visible = profile.visible_detectors
    require(list(visible) == state["circuit"]["observed_detectors"], "saved visibility differs from the native circuit")
    observation = ObservationSpec(visible)
    d = config["decoder"]
    decoder = load_decoder(d["checkpoint"], geometry=decoder_geometry(config, profile),
                           device=d["device"], backend=d["backend"], precision=d["precision"], weights=d["weights"])
    for detectors, expected in batches:
        bs = len(detectors)
        closed = decoder.predict(detectors, batch_size=bs)
        opened = decoder.predict(detectors[:, visible], observation=observation, batch_size=bs)
        np.testing.assert_array_equal(closed.logical_logits, expected[CLOSED])
        np.testing.assert_array_equal(opened.logical_logits, expected[OPEN])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
