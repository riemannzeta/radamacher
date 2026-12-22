"""What did the simulation behind "The Causal Arrow of Altruism" measure?"""
import contextlib
import io
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = str(Path(__file__).resolve().parent.parent)


def simulate(pressure, resources, seed, identical=False):
    """Every recorded generation of one run, with the number still alive.

    identical=True makes all agents genetically alike in every generation.
    """
    sys.path.insert(0, ROOT)
    from abm_simulation import EusocialityABM
    np.random.seed(seed)
    model = EusocialityABM(100, 30, pressure, resources)
    history = []
    for generation in range(1, 31):
        if identical:
            for agent in model.agents.values():
                agent.genes = np.full(3, 0.5)
        model.step()
        alive = sum(a.is_alive for a in model.agents.values())
        if not alive:
            break
        history.append(dict(model.history[-1], alive=alive, generation=generation))
    return history


def published_data():
    """The 500 rows that robust_pearl.py analysed."""
    sys.path.insert(0, ROOT)
    import abm_simulation
    np.random.seed(42)
    random.seed(42)
    with contextlib.redirect_stdout(io.StringIO()):
        return abm_simulation.generate_abm_data(500)


if __name__ == "__main__":
    d = published_data()
    lone = d.relatedness == 0
    print("Published data, 500 runs")
    print(f"  correlation of relatedness with eusociality: {d.relatedness.corr(d.eusociality):.2f}")
    print(f"  the same without zero-relatedness rows: {d[~lone].relatedness.corr(d[~lone].eusociality):.2f}")
    print(f"  rows with zero relatedness: {lone.mean():.1%}, mean eusociality {d[lone].eusociality.mean():.2f}")

    settings = np.random.default_rng(0).random((6000, 2))
    runs = Parallel(-1, batch_size=50)(delayed(simulate)(p, r, i) for i, (p, r) in enumerate(settings))
    last = pd.DataFrame([h[-1] for h in runs])
    print("\n6,000 fresh runs, last recorded generation")
    print(f"  runs lasting all 30 generations: {(last.generation == 30).mean():.1%}")
    print(f"  survivors: median {last.alive.median():.0f}, one {(last.alive == 1).mean():.0%}, "
          f"three or fewer {(last.alive <= 3).mean():.0%}")

    settings = np.random.default_rng(99).random((800, 2))
    helped = [
        [h[4]["eusociality"] if len(h) >= 5 else np.nan for h in Parallel(-1, batch_size=20)(
            delayed(simulate)(p, r, i, identical) for i, (p, r) in enumerate(settings))]
        for identical in (False, True)]
    change = pd.Series(helped[1]) - pd.Series(helped[0])
    print("\nMaking every agent genetically identical, generation 5")
    print(f"  change in eusociality: {change.mean():+.3f}, standard error {change.sem():.3f}, "
          f"{change.count()} paired runs")
