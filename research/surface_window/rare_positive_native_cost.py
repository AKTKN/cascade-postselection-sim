"""End-to-end time control allowing IID training to avoid storing raw error flags."""

import json
import numpy as np
from rare_positive import WORK, DOC, TRAIN_SEEDS, TEST_SEED
from rare_positive_chain import train
from rare_positive_eval import stats
from rare_training import WORK as OTHER, TRAIN_SEEDS as IID_SEEDS, SHOT_BUDGET
from boost import CatBoostClassifier
from metrics import Policy
from evaluate import resample
from select_model import write_csv


def main():
    models = [[], []]
    rows = []
    with np.load(WORK / f"test_{TEST_SEED}.npz") as f:
        xt, y, n = f["x"], f["y"], int(f["n"])
    w = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    for chain_seed, iid_seed in zip(TRAIN_SEEDS, IID_SEEDS):
        receipt = json.loads((DOC / f"train_{chain_seed}.json").read_text())
        allowed = receipt["initialization_s"] + receipt["chain_budget_s"]
        with np.load(OTHER / f"d11_L4_uniform_{iid_seed}_{SHOT_BUDGET}.npz") as f:
            natural = f["x"]
            yy = f["y"]
            base_s = float(f["elapsed_s"])
        pos, neg = natural[yy], natural[~yy]
        trials = [dict(n=0, generation_features_s=0.0)] + receipt["iid"]
        candidates = [
            r for r in trials if base_s + r["generation_features_s"] < allowed
        ]
        # Search only by actual generation and fit time, before computing
        # predictions on the held-out circuit cohort.
        for step in reversed(candidates or trials[:1]):
            pp = pos
            if step["n"]:
                with np.load(WORK / f"{chain_seed}_iid_{step['n']}_features.npz") as f:
                    pp = np.concatenate([pos, f["x"]])
            m, fit_s = train(pp, neg, SHOT_BUDGET, len(pos))
            cost = base_s + step["generation_features_s"] + fit_s
            if cost <= allowed or not step["n"]:
                break
        iid = Policy(m.predict(xt, prediction_type="RawFormulaVal", thread_count=1))
        cm = CatBoostClassifier()
        cm.load_model(str(WORK / f"{chain_seed}_chain.cbm"))
        cp = Policy(cm.predict(xt, prediction_type="RawFormulaVal", thread_count=1))
        models[0].append(iid)
        models[1].append(cp)
        aa, rr, kk = stats(iid, w, y)
        rows.append(
            dict(
                chain_seed=chain_seed,
                iid_start_seed=iid_seed,
                chain_total_s=allowed,
                native_start_s=base_s,
                native_initial_failures=len(pos),
                native_total_s=cost,
                native_under_budget=cost <= allowed,
                iid_start_shots=SHOT_BUDGET,
                iid_added_shots=step["n"],
                positive_rows=len(pp),
                nAURC=aa,
                LER80=rr,
                failures80=kk,
            )
        )
    bw = np.empty_like(w)
    strata = [(np.flatnonzero(y), np.flatnonzero(~y), n)]
    rng = np.random.default_rng(971292)
    diff = []
    for _ in range(1500):
        resample(strata, rng, bw)
        val = [
            np.mean([stats(p, bw, y)[:2] for p in group], axis=0) for group in models
        ]
        diff.append(val[1] - val[0])
    ci = np.quantile(diff, [0.025, 0.975], axis=0)
    write_csv(DOC / "native_cost.csv", rows)
    (DOC / "native_cost_intervals.json").write_text(
        json.dumps(
            dict(
                comparison="conditional chain minus IID from native startup; paired test bootstrap conditional on fits",
                metric_order=["nAURC", "LER80"],
                lower95=ci[0].tolist(),
                upper95=ci[1].tolist(),
            ),
            indent=2,
        )
        + "\n"
    )
    print(rows, flush=True)


if __name__ == "__main__":
    main()
