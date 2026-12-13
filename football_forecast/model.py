import pandas as pd
from sklearn.linear_model import PoissonRegressor

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS


BASELINE_MODEL_PARAMS = {"alpha": 1e-4, "max_iter": 300}


def feature_columns(target: str) -> list[str]:
    stat = "goals" if "goals" in target else "corners"
    return [
        f"{side}_{stat}_{direction}"
        for side in ("home", "away")
        for direction in ("for", "against")
    ]


def fit_baseline(
    features: pd.DataFrame, targets: pd.DataFrame
) -> dict[str, tuple[PoissonRegressor, pd.Series]]:
    models = {}
    targets = targets.loc[features.index]
    for target in TARGET_COLUMNS:
        observed = targets[target].notna()
        if not observed.any():
            raise ValueError(f"No training values for {target}")
        inputs = features.loc[observed, feature_columns(target)]
        fill = inputs.mean().fillna(0.0)
        model = PoissonRegressor(**BASELINE_MODEL_PARAMS)
        model.fit(inputs.fillna(fill), targets.loc[observed, target])
        models[target] = (model, fill)
    return models


def predict_baseline(
    models: dict[str, tuple[PoissonRegressor, pd.Series]], features: pd.DataFrame
) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame(index=features.index, columns=PREDICTION_COLUMNS, dtype=float)
    predictions = {}
    for target, output in zip(TARGET_COLUMNS, PREDICTION_COLUMNS):
        model, fill = models[target]
        inputs = features[feature_columns(target)].fillna(fill)
        predictions[output] = model.predict(inputs).clip(min=1e-8)
    return pd.DataFrame(predictions, index=features.index)
