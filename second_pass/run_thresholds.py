"""How much must a helper add, per offspring she gives up, before helping spreads?"""
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from model import run


def predicted(world, k, m):
    """Thresholds derived by hand. See PREREGISTRATION.md."""
    if world == "SYNERGY":
        return np.nan
    if world == "HOST":
        return (1 - m) / 2
    if m == 1:
        return np.inf
    return 1 / (2 * (1 - m)) if world == "QUEEN" else 2 / ((1 - m) * (1 + 1 / k))


def direction(world, k, m, p0, b, key):
    """+1 if helping spread, -1 if it declined."""
    freq = run(world, b, 1, k, m, p0, seed=zlib.crc32(repr(key).encode()))
    return np.sign(freq[-1] - freq[0])


def threshold(world, k, m, p0):
    if world == "HOST":  # its thresholds are low, so it gets a finer grid
        grid, reps = np.round(np.arange(0.02, 1.0, 0.04), 2), 12
        keys = [[(world, k, m, b, r) for r in range(reps)] for b in grid]
    else:
        grid, reps = np.round(np.arange(0.2, 3.01, 0.1), 2), 6
        keys = [[(world, k, round(m * 10), round(p0 * 100), round(b * 10), r)
                 for r in range(reps)] for b in grid]
    net = np.array([np.mean([direction(world, k, m, p0, b, key) for key in row])
                    for b, row in zip(grid, keys)])
    if net.max() <= 0:
        return np.inf
    step = grid[1] - grid[0]
    share_spreading = (net + 1) / 2
    return grid[0] - step / 2 + step * (1 - share_spreading).sum()


JOBS = (
    [(w, k, 0.0, 0.2) for w in ("WORKER", "QUEEN") for k in (1, 2, 5, 20)]
    + [(w, 1, m, 0.2) for w in ("WORKER", "QUEEN") for m in (0.5, 1.0)]
    + [("HOST", k, m, 0.2) for k, m in ((1, 0.0), (20, 0.0), (1, 0.5), (20, 0.5), (1, 1.0))]
    + [("SYNERGY", k, 0.0, p0) for k in (1, 20) for p0 in (0.05, 0.5)]
    + [("SYNERGY", 1, 1.0, 0.5)]
)

if __name__ == "__main__":
    found = Parallel(-1)(delayed(threshold)(*job) for job in JOBS)
    df = pd.DataFrame(JOBS, columns=["world", "mates", "share_moved", "start_frequency"])
    df["threshold"] = np.round(found, 3)
    df["predicted"] = [round(predicted(w, k, m), 3) for w, k, m, _ in JOBS]
    df = df.sort_values(["world", "share_moved", "mates", "start_frequency"], ignore_index=True)
    df.to_csv("results/thresholds.csv", index=False)
    print(df.to_string())
