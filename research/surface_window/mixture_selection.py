"""Choose one rule on selection shots and freeze before scoring independent cohorts."""

import hashlib
import json
from pathlib import Path

import numpy as np

from boost import CatBoostClassifier
from data import ARCHIVE, OUT, POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays, metrics, predict
from select_model import scores


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies(method):
    base = [
        OUT / "freeze.json",
        OUT / "expanded_wall.cbm",
        OUT / "expanded_multi.cbm",
        ARCHIVE / "d11_joint32/model.pt",
        OUT / "transfer_d13.pt",
        OUT / "transfer_d15.pt",
    ]
    if method == "combined":
        return list(
            dict.fromkeys(
                dependencies("all_joint_hard") + dependencies("negative_sampling")
            )
        )
    if method == "negative_sampling":
        base.append(Path("runs/surface-rare-controls/all_controls_ensemble.cbm"))
    elif method == "lambda_rank":
        from rare_objective import DEST, STAGES

        base += [WORK / "scale_500_0.cbm"] + [
            DEST / f"scale_500_0_rank_{j}.cbm" for j in range(STAGES)
        ]
    elif method != "baseline":
        base.append(WORK / (method + ".cbm"))
    return base


class Rule:
    """Inputs are the previous visible-only logit and the visible matching features."""

    def __init__(self, method):
        self.method = method
        if method == "combined":
            self.members = (Rule("all_joint_hard"), Rule("negative_sampling"))
        elif method == "lambda_rank":
            from rare_objective import load_continuation

            self.ranker = load_continuation()
        elif method != "baseline":
            self.model = CatBoostClassifier()
            self.model.load_model(str(dependencies(method)[-1]))

    def __call__(self, baseline, features):
        if self.method == "baseline":
            return baseline
        if self.method == "combined":
            return np.mean(
                [member(baseline, features) for member in self.members], axis=0
            )
        if self.method == "lambda_rank":
            from rare_objective import make_candidate

            pilot, stages = self.ranker
            return make_candidate(
                pilot, stages, features[:, : len(pilot.feature_names_)], baseline
            )
        width = len(self.model.feature_names_)
        return 0.3 * baseline + 0.7 * predict(self.model, features[:, :width])


def select():
    candidates = ["baseline"] + [
        tag + "_" + target
        for tag in ("all", "all_joint")
        for target in ("hard", "soft", "tail")
    ]
    physics_candidates = candidates.copy()
    candidates += ["negative_sampling", "lambda_rank", "combined"]
    rules = {key: Rule(key) for key in candidates}
    board = {key: [] for key in rules}
    for d, length in POINTS:
        x = arrays(d, length, "select", True)
        base = scores(d, length, "select", "expanded", with_ref=False)["wall_multi"]
        with np.load(point_dir(d, length) / "select.npz") as data:
            for key, rule in rules.items():
                board[key].append(
                    metrics(rule(base, x), data["weight"], data["y"])["normalized_area"]
                )
    means = {key: float(np.mean(val)) for key, val in board.items()}
    chosen = min(means, key=means.get)
    physics = min(physics_candidates, key=means.get)
    registered = ["baseline", physics, "negative_sampling", "lambda_rank", "combined"]
    paths = sorted({p for k in [chosen, *registered] for p in dependencies(k)})
    record = dict(
        method=chosen,
        physics=physics,
        registered=registered,
        selection=means,
        seed_base=81349000,
        shots_per_point=1000000,
        score="mean normalized risk-coverage area at 70-95% acceptance",
        sha256={p.name: digest(p) for p in paths},
    )
    path = WORK / "mixture_freeze.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(
                "existing freeze has a different model or selection result"
            )
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def frozen_rule(method=None):
    record = json.loads((WORK / "mixture_freeze.json").read_text())
    method = method or record["method"]
    if method not in [record["method"], *record["registered"]]:
        raise ValueError(f"unregistered method {method}")
    for path in dependencies(method):
        if digest(path) != record["sha256"][path.name]:
            raise ValueError(f"checkpoint hash mismatch for {path}")
    return Rule(method)


if __name__ == "__main__":
    select()
