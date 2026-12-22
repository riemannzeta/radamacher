"""Does forcing every daughter to help, or none, change how related sisters are?"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from model import nestmate_relatedness, season, start


def trial(k, force, seed):
    rng = np.random.default_rng(seed)
    q, S = start(1500, k, 0.5, rng, L=80)
    values = []
    for _ in range(20):
        q, S, daughters, where, _ = season(q, S, 1.0, 1.0, 0.0, "WORKER", rng, force=force)
        values.append(nestmate_relatedness(daughters, where))
    return dict(mates=k, all_help=bool(force), first_season=values[0], last_season=values[-1])


if __name__ == "__main__":
    rows = Parallel(-1)(delayed(trial)(k, force, seed)
                        for k in (1, 2, 20) for force in (0, 1) for seed in range(6))
    table = pd.DataFrame(rows).groupby(["mates", "all_help"]).mean().round(3).reset_index()
    table.to_csv("results/reverse.csv", index=False)
    print(table.to_string())
