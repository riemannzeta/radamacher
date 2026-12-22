"""When does a model that ignores relatedness lose accuracy?

Predicts one season's change in the helping allele's frequency on held-out
settings, with relatedness the same everywhere or varied.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from model import frequency, season, start


def setting(world, varied, seed):
    """b, 1/k, m, relatedness and the change in frequency over one season."""
    rng = np.random.default_rng(seed)
    b = rng.uniform(0, 3)
    k, m = (int(rng.choice([1, 2, 5, 20])), rng.random()) if varied else (1, 0.0)
    q, S = start(12000, k, 0.5, rng)
    before = frequency(q, S)
    q, S, *_ = season(q, S, b, 1.0, m, world, rng)
    return b, 1 / k, m, (1 - m) * (1 + 1 / k) / 2, frequency(q, S) - before


def rademacher(X, coef, rng):
    """Rademacher complexity of linear models no larger in norm than this one."""
    signs = rng.choice([-1, 1], (400, len(X)))
    return np.linalg.norm(coef) * np.linalg.norm(signs @ X, axis=1).mean() / len(X)


FEATURES = {
    "ignores relatedness": lambda z: z[:, :1],
    "includes relatedness": lambda z: np.c_[z[:, 0], z[:, 0] * z[:, 3]],
    "flexible (cubic)": lambda z: PolynomialFeatures(3, include_bias=False).fit_transform(z[:, :3]),
}

if __name__ == "__main__":
    rows = []
    for world in ("WORKER", "QUEEN"):
        for varied in (False, True):
            offset = (world == "QUEEN") * 10**6 + varied * 10**5
            Z = np.array(Parallel(-1, batch_size=10)(
                delayed(setting)(world, varied, offset + i) for i in range(500)))
            train, test = Z[:250], Z[250:]
            guess_error = ((test[:, 4] - train[:, 4].mean()) ** 2).mean()
            for name, features in FEATURES.items():
                scale = StandardScaler().fit(features(train))
                A, B = scale.transform(features(train)), scale.transform(features(test))
                fit = RidgeCV(np.logspace(-6, 2, 17)).fit(A, train[:, 4])
                error = ((fit.predict(B) - test[:, 4]) ** 2).mean()
                rows.append(dict(
                    world=world, relatedness="varied" if varied else "constant", model=name,
                    parameters=A.shape[1], error_vs_guessing=round(error / guess_error, 4),
                    rademacher=round(rademacher(A, fit.coef_, np.random.default_rng(0)), 4)))
    df = pd.DataFrame(rows)
    df.to_csv("results/models.csv", index=False)
    print(df.to_string())
