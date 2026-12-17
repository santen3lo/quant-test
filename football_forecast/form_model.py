from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS
from .features import RESULT_DELAY, outcome_availability

if TYPE_CHECKING:
    from catboost import CatBoostRegressor


FORM_POISSON_PARAMS = {"alpha": 0.01, "max_iter": 300}
CATBOOST_PARAMS = {
    "loss_function": "Poisson",
    "depth": 4,
    "learning_rate": 0.08,
    "iterations": 250,
    "random_seed": 42,
    "thread_count": 4,
    "verbose": False,
    "allow_writing_files": False,
}
INNER_VALIDATION_DAYS = 28
EARLY_STOPPING_ROUNDS = 25


@dataclass
class TargetModel:
    estimator: Pipeline | CatBoostRegressor
    iterations: int | None = None

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.iterations is None:
            return self.estimator.predict(features)
        return self.estimator.predict(features, prediction_type="Exponent")


def fit_form_models(
    features: pd.DataFrame,
    matches: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    family: str = "poisson",
    target_columns: tuple[str, ...] = TARGET_COLUMNS,
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> dict[str, TargetModel]:
    """Fit on available labels, selecting CatBoost iterations inside the training window."""
    if family not in {"poisson", "catboost"}:
        raise ValueError(f"Unknown form model family: {family}")
    matches = matches.loc[features.index]
    available_at = outcome_availability(matches, result_delay)
    eligible = available_at < cutoff
    inner_cutoff = cutoff - pd.Timedelta(days=INNER_VALIDATION_DAYS)
    inner_train = available_at < inner_cutoff
    inner_validation = matches["kickoff_utc"].ge(inner_cutoff)

    models = {}
    for target in target_columns:
        observed = eligible & matches[target].notna()
        if not observed.any():
            raise ValueError(f"No training values for {target}")
        inputs = features.loc[observed]
        values = matches.loc[observed, target]
        if family == "poisson":
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                PoissonRegressor(**FORM_POISSON_PARAMS),
            )
            model.fit(inputs, values)
            models[target] = TargetModel(model)
            continue

        from catboost import CatBoostRegressor

        train = observed & inner_train
        tune = observed & inner_validation
        if not tune.any():
            # A gap before the cutoff can leave the standard validation window empty.
            last_available = available_at.loc[observed].max()
            fallback_cutoff = last_available - pd.Timedelta(days=INNER_VALIDATION_DAYS)
            train = observed & available_at.lt(fallback_cutoff)
            tune = observed & matches["kickoff_utc"].ge(fallback_cutoff)
        if not train.any() or not tune.any():
            raise ValueError(f"Insufficient chronological data to select iterations for {target}")
        probe = CatBoostRegressor(**CATBOOST_PARAMS)
        probe.fit(
            features.loc[train], matches.loc[train, target],
            eval_set=(features.loc[tune], matches.loc[tune, target]),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS, use_best_model=True,
        )
        iterations = probe.tree_count_
        model = CatBoostRegressor(**{**CATBOOST_PARAMS, "iterations": iterations})
        model.fit(inputs, values)
        models[target] = TargetModel(model, iterations)
    return models


def predict_form(
    models: dict[str, TargetModel], features: pd.DataFrame
) -> pd.DataFrame:
    columns = {target: output for target, output in zip(TARGET_COLUMNS, PREDICTION_COLUMNS) if target in models}
    if features.empty:
        return pd.DataFrame(index=features.index, columns=list(columns.values()), dtype=float)
    predictions = {
        output: models[target].predict(features).clip(min=1e-8)
        for target, output in columns.items()
    }
    return pd.DataFrame(predictions, index=features.index)
