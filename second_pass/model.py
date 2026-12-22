"""Heritable helping in seasonal nests. PREREGISTRATION.md describes the model.

Each nest has a queen, k mates and ND daughters. A daughter stays and adds b
offspring to the nest, or leaves and has w offspring of her own. The allele
that makes a daughter stay is inherited. The worlds differ in whose copy of
that allele decides:

    WORKER   the daughter's own copy
    QUEEN    her birth mother's copy
    HOST     the copy of the queen in whose nest she ends up
    SYNERGY  the daughter's own copy, but help pays only if 3 of 4 stay
"""
import numpy as np

ND = 4    # first-brood daughters per nest
F0 = 4.0  # offspring a queen raises without help


def start(N, k, p0, rng, L=1):
    """N queens and their k mates, each allele present with probability p0."""
    queens = (rng.random((N, L)) < p0).astype(np.int8)
    mates = (rng.random((N, k, L)) < p0).astype(np.int8)
    return queens, mates


def season(q, S, b, w, m, world, rng, force=None):
    """Run one season.

    q: (N, L) queen alleles. S: (N, k, L) mate alleles. Locus 0 controls
    helping and the rest are neutral. m is the share of daughters moved to a
    random nest. force makes every daughter stay (1) or leave (0).

    Returns next season's (q, S), then this season's daughters, the nest each
    now lives in, and the number of helpers in each nest.
    """
    N, k = S.shape[:2]
    L = q.shape[1]
    nest = np.repeat(np.arange(N), ND)
    dad = rng.integers(0, k, N * ND)
    from_mother = rng.random((N * ND, L)) < 0.5
    daughters = np.where(from_mother, q[nest], S[nest, dad])

    where = nest.copy()
    if m > 0:
        moved = np.flatnonzero(rng.random(N * ND) < m)
        where[moved] = where[rng.permutation(moved)]

    decider = {"QUEEN": nest, "HOST": where}.get(world)
    stay = (daughters[:, 0] if decider is None else q[decider, 0]).astype(bool)
    if force is not None:
        stay = np.full(N * ND, bool(force))

    helpers = np.bincount(where[stay], minlength=N)
    gain = ND * b * (helpers >= 3) if world == "SYNERGY" else b * helpers
    n_leavers = (~stay).sum()
    output = np.concatenate([F0 + gain, np.full(n_leavers, w)])
    mothers = np.concatenate([q, daughters[~stay]])

    # Next season's queens and mates are drawn at random from all offspring.
    # Resident queens use their own mates; leavers mate at random.
    males = S.reshape(N * k, L)
    total = N * (1 + k)
    parent = rng.choice(len(output), total, p=output / output.sum())
    resident = parent < N
    fathers = np.empty((total, L), dtype=q.dtype)
    fathers[resident] = S[parent[resident], rng.integers(0, k, resident.sum())]
    fathers[~resident] = males[rng.integers(0, len(males), (~resident).sum())]
    kids = np.where(rng.random((total, L)) < 0.5, mothers[parent], fathers)
    return kids[:N], kids[N:].reshape(N, k, L), daughters, where, helpers


def frequency(q, S):
    """Share of queens and mates that carry the helping allele."""
    return np.concatenate([q.ravel(), S.ravel()]).mean()


def run(world="WORKER", b=1.0, w=1.0, k=1, m=0.0, p0=0.2, N=3000, gens=30, seed=0):
    """Helping-allele frequency in each season, stopping if it is lost or fixed."""
    rng = np.random.default_rng(seed)
    q, S = start(N, k, p0, rng)
    freq = [frequency(q, S)]
    for _ in range(gens):
        q, S, *_ = season(q, S, b, w, m, world, rng)
        freq.append(frequency(q, S))
        if freq[-1] in (0, 1):
            break
    return freq


def nestmate_relatedness(daughters, where):
    """Regression relatedness of daughters sharing a nest, from neutral loci.

    Scaled so that full sisters score 0.5 in this haploid model.
    """
    G = daughters[:, 1:].astype(float)
    G -= G.mean(0)
    n = where.max() + 1
    totals = np.zeros((n, G.shape[1]))
    np.add.at(totals, where, G)
    size = np.bincount(where, minlength=n)
    pair_products = (totals ** 2).sum() - (G ** 2).sum()
    return pair_products / (size * (size - 1)).sum() / G.var(0).sum()
