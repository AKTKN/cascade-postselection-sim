"""Add the fixed positive-augmentation tranches to the 1.42M-shot archived classifier."""

import json
import numpy as np
from boost import CatBoostClassifier
from rare_training_augment import archive
from rare_positive import DOC, WORK, TEST_SEED, TRAIN_SEEDS
from rare_positive_eval import stats
from evaluate import resample
from metrics import Policy
from select_model import write_csv


def supplement(seed, mode):
    with np.load(WORK / f"start_{seed}.npz") as f:
        x, y, n = f["x"], f["y"], int(f["n"])
    pos, neg = x[y], x[~y]
    npos = len(pos)
    rec = json.loads((DOC / f"train_{seed}.json").read_text())
    if mode == "duplicate":
        pos = np.repeat(pos, rec["chain"]["states_per_chain"], axis=0)
    elif mode == "chain":
        with np.load(WORK / f"{seed}_chain_features.npz") as f:
            pos = f["x"].reshape(-1, x.shape[1])
    elif mode == "iid_cost" and rec["iid_selected"] > 0:
        with np.load(WORK / f"{seed}_iid_{rec['iid_selected']}_features.npz") as f:
            pos = np.concatenate([pos, f["x"]])
    yy = np.arange(len(pos) + len(neg)) < len(pos)
    return (
        np.concatenate([pos, neg]),
        yy,
        np.where(yy, npos / len(pos), (n - npos) / len(neg)),
    )


def main():
    with np.load(WORK / f"test_{TEST_SEED}.npz") as f:
        xt, y, n = f["x"], f["y"], int(f["n"])
    w = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    base, shots = archive(11, 4)
    base = (base[0].astype(np.float32), base[1], base[2])
    policies = {}
    rows = []
    for mode in ("archive", "initial", "duplicate", "chain", "iid_cost"):
        pieces = [base]
        if mode != "archive":
            pieces.extend(supplement(s, mode) for s in TRAIN_SEEDS)
        x, labels, ws = map(np.concatenate, zip(*pieces))
        ws *= np.where(labels, 100.0, 1.0)
        model = CatBoostClassifier(
            iterations=440,
            depth=5,
            learning_rate=0.06,
            l2_leaf_reg=9,
            random_seed=793721,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(x, labels.astype(bool), sample_weight=ws / ws.mean())
        z = model.predict(xt, prediction_type="RawFormulaVal", thread_count=1)
        p = Policy(z)
        policies[mode] = p
        a, r, k = stats(p, w, y)
        rows.append(
            dict(
                mode=mode,
                archive_shots=shots,
                total_rows=len(labels),
                nAURC=a,
                LER80=r,
                failures80=k,
            )
        )
    reps = 1500
    rng = np.random.default_rng(966193)
    strata = [(np.flatnonzero(y), np.flatnonzero(~y), n)]
    bw = np.empty_like(w)
    allvalues = {k: np.empty((reps, 2)) for k in policies}
    for i in range(reps):
        resample(strata, rng, bw)
        for k, p in policies.items():
            allvalues[k][i] = stats(p, bw, y)[:2]
    deltas = []
    for k in policies:
        if k == "chain":
            continue
        lo, hi = np.quantile(allvalues["chain"] - allvalues[k], [0.025, 0.975], axis=0)
        for j, m in enumerate(("nAURC", "LER80")):
            deltas.append(dict(reference=k, metric=m, low95=lo[j], high95=hi[j]))
    write_csv(DOC / "augmented_archive.csv", rows)
    write_csv(DOC / "augmented_intervals.csv", deltas)
    print(rows, flush=True)


if __name__ == "__main__":
    main()
