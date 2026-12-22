"""Can causal discovery recover a known answer from data like these?

Runs the first pass's PC implementation and a standard one (causal-learn) on
data sets where relatedness causes helping (WORKER) and where it does not
(QUEEN with no daughters moved).
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc
from joblib import Parallel, delayed

from model import nestmate_relatedness, run, season, start

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from causal_discovery import CausalDiscovery  # noqa: E402

SETS, SITES = 40, 250


def site(world, seed):
    """One population: benefit, relatedness before any helping, helping reached."""
    rng = np.random.default_rng(seed)
    k = int(rng.choice([1, 2, 5, 20]))
    m = rng.random() if world == "WORKER" else 0.0
    b = rng.uniform(0, 3) if world == "WORKER" else rng.uniform(0, 1)
    helping = run(world, b, 1, k, m, 0.2, N=600, gens=20, seed=seed)[-1]
    q, S = start(300, k, 0.5, rng, L=41)
    _, _, daughters, where, _ = season(q, S, b, 1, m, world, rng, force=0)
    return b, nestmate_relatedness(daughters, where), helping


def label(forward, backward):
    return {(True, True): "undirected", (True, False): "relatedness -> helping",
            (False, True): "helping -> relatedness", (False, False): "no link"}[forward, backward]


def first_pass_pc(X):
    with contextlib.redirect_stdout(io.StringIO()):
        g = CausalDiscovery(pd.DataFrame(X, columns=["b", "R", "H"])).run_pc_algorithm()
    return label(g.has_edge("R", "H"), g.has_edge("H", "R"))


def standard_pc(X):
    with contextlib.redirect_stderr(io.StringIO()):
        G = pc(X, 0.05, "fisherz", show_progress=False).G.graph
    at_r, at_h = G[1, 2], G[2, 1]  # -1 is a tail, 1 an arrowhead, 0 no link
    if at_r == 0 and at_h == 0:
        return "no link"
    if (at_r, at_h) == (-1, 1):
        return label(True, False)
    return label(False, True) if (at_r, at_h) == (1, -1) else "undirected"


if __name__ == "__main__":
    rows = []
    for world, base in (("WORKER", 10**6), ("QUEEN", 2 * 10**6)):
        data = np.array(Parallel(-1, batch_size=50)(
            delayed(site)(world, base + i) for i in range(SETS * SITES))).reshape(SETS, SITES, 3)
        for name, method in (("first pass", first_pass_pc), ("causal-learn", standard_pc)):
            for verdict, n in pd.Series([method(X) for X in data]).value_counts().items():
                rows.append(dict(world=world, method=name, verdict=verdict, data_sets=n))
    df = pd.DataFrame(rows)
    df.to_csv("results/discovery.csv", index=False)
    print(df.to_string())
