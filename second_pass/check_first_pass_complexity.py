"""Did the models behind "Rademacher Complexity and Models of Group Competition" learn anything?"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as first  # noqa: E402


def noise_fit(F, rng):
    """The first pass's complexity measure: how well the model fits random signs."""
    signs = rng.choice([-1.0, 1.0], size=(len(F), 100))
    return np.abs((signs * Ridge(alpha=0.01).fit(F, signs).predict(F)).mean(0)).mean()


def model_comparison():
    experiment = first.TemporalCausalityExperiment(n_individuals=50, n_timepoints=300, n_groups=5)
    split, rows = 210, []
    for data in ("group", "kin"):
        X, y = experiment.generate_synthetic_data(true_model=data)
        for lag in (3, 5, 10):
            target = y[split:][lag:]
            guess = ((target - y[lag:split].mean()) ** 2).mean()
            for name, model in (("kin", first.KinSelectionModel(lag, 50)),
                                ("group", first.GroupSelectionModel(lag, 5))):
                model.fit(X[:split], y[:split])
                if name == "kin":
                    F = model.create_relatedness_features(X[:split], model._generate_relatedness_matrix())
                else:
                    F = model.create_group_features(X[:split])
                rng = np.random.default_rng(0)
                rows.append(dict(
                    data=data, model=name, error=((model.predict(X[split:]) - target) ** 2).mean(),
                    error_guessing_mean=guess, complexity=noise_fit(F, rng),
                    complexity_scaled=noise_fit(StandardScaler().fit_transform(F), rng)))
    return pd.DataFrame(rows).groupby(["data", "model"]).mean().round(4).reset_index()


def causality_test():
    """Rerun the published test, recording the error of guessing the training mean."""
    pairs, real_mse, real_fit = [], first.mean_squared_error, first.Ridge.fit
    train_mean = [0.0]

    def fit(self, X, y, *args, **kwargs):
        train_mean[0] = y.mean()
        return real_fit(self, X, y, *args, **kwargs)

    def mse(y, prediction):
        pairs.append((real_mse(y, prediction), ((y - train_mean[0]) ** 2).mean()))
        return pairs[-1][0]

    first.mean_squared_error, first.Ridge.fit = mse, fit
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            first.TemporalCausalityExperiment(50, 300, 5).test_temporal_causality_enhanced()
    finally:
        first.mean_squared_error, first.Ridge.fit = real_mse, real_fit
    return pd.DataFrame(
        [("causes -> effect", *pairs[4]), ("consequence -> effect", *pairs[9])],
        columns=["direction", "error", "error_guessing_mean"]).round(5)


if __name__ == "__main__":
    print("Model comparison, averaged over lags 3, 5 and 10")
    print(model_comparison().to_string(index=False))
    print("\nCausality test, at the published regularization (alpha = 10)")
    print(causality_test().to_string(index=False))
