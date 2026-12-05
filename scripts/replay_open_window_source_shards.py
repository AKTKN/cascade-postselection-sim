"""Replay bounded historical physical chunks and verify retained selection membership."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from pymatching import Matching

from cascade_postselection.catalog_source import load_prepared
from cascade_postselection.storage import write_json, write_shard
from cascade_postselection.surface_gap import SurfaceGap


def replay(archive, work):
    records = json.loads((archive / "provenance/physical_dataset_manifests.json").read_text())
    manifests = {record["path"]: record["contents"] for record in records}
    results = []
    for rounds in (1, 2, 4, 6, 8, 11):
        selected = archive / "results/d11_casecontrol_test_final" / f"L{rounds:02}"
        selection_metadata = json.loads((selected / "selection_metadata.json").read_text())
        point = load_prepared(work / "points" / f"d11-L{rounds:02}")
        assert point.receipt["circuit_sha256"] == selection_metadata["circuit_sha256"]
        dem = point.circuit.detector_error_model(decompose_errors=True)
        matching = Matching.from_detector_error_model(dem)
        class_gap = SurfaceGap(dem, point.visible, point.hidden)
        with np.load(selected / "selection.npz", allow_pickle=False) as file:
            selection = dict(file)
        shards = {}
        for shard in selection_metadata["source_shards"]:
            relative = Path(shard["file"])
            if relative.is_absolute():
                source = Path(shard["file"].split("/open_window_learning/", 1)[1])
            else:
                dataset = selection_metadata["source_dataset"].split("/open_window_learning/", 1)[1]
                source = Path(dataset) / relative
            key = (source.parent.parent / "metadata.json").as_posix()
            shards.setdefault(key, (shard, source.name))
        for source_key, (shard, filename) in shards.items():
            metadata = manifests[source_key]
            assert metadata["circuit_sha256"] == point.receipt["circuit_sha256"]
            record = next(row for row in metadata["shards"] if Path(row["file"]).name == filename)
            detectors, observables = point.circuit.compile_detector_sampler(seed=record["seed"]).sample(
                record["shots"], separate_observables=True)
            failure = (matching.decode_batch(detectors) != observables).any(axis=1)
            assert int(failure.sum()) == record["failures"]
            mask = selection["source_shard_id"] == shard["task_id"]
            rows = selection["source_shard_row_id"][mask]
            assert np.array_equal(selection["source_global_row_id"][mask], rows + shard["global_row_offset"])
            packed = np.packbits(detectors[rows][:, point.visible], axis=1, bitorder="little")
            np.testing.assert_array_equal(packed, selection["visible_packed"][mask])
            np.testing.assert_array_equal(failure[rows], selection["failure"][mask])
            closed = class_gap.closed(detectors[rows])
            folder = work / "historical-source-replay"
            folder.mkdir(exist_ok=True)
            data_path = folder / f"L{rounds:02}-shard{shard['task_id']:04}.npz.zst"
            write_shard(data_path, {"detector": detectors[rows], "observable": observables[rows],
                                   "failure": failure[rows], "closed_gap": closed,
                                   "archive_shot_id": selection["source_global_row_id"][mask]},
                        dict(start=0, stop=len(rows), rounds=rounds, source=source_key,
                             seed=record["seed"], physical_shots=record["shots"]), 3)
            summary = dict(rounds=rounds, physical_shots=record["shots"], physical_failures=record["failures"],
                           selected_rows=len(rows), selected_failures=int(failure[rows].sum()),
                           source=source_key, path=data_path.name)
            print(summary, flush=True)
            results.append(summary)
    write_json(work / "historical-source-replay" / "validation.json", results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    replay(args.archive, args.work)
