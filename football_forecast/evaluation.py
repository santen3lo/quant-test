import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS


def score_predictions(fixtures: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    actuals = fixtures.set_index("match_id")[list(TARGET_COLUMNS)]
    if (
        not actuals.index.is_unique
        or not predictions.index.is_unique
        or len(predictions) != len(actuals)
        or not actuals.index.isin(predictions.index).all()
    ):
        raise ValueError("Evaluation requires a prediction for each fixture")
    predictions = predictions.reindex(actuals.index)
    scores = {}
    for target, output in zip(TARGET_COLUMNS, PREDICTION_COLUMNS):
        observed = actuals[target].notna()
        actual = actuals.loc[observed, target]
        predicted = predictions.loc[observed, output]
        scores[output] = {
            "matches": len(actual),
            "mae": mean_absolute_error(actual, predicted) if len(actual) else float("nan"),
            "poisson_deviance": (
                mean_poisson_deviance(actual, predicted) if len(actual) else float("nan")
            ),
        }

    for name, start in (("total_goals", 0), ("total_corners", 2)):
        targets = list(TARGET_COLUMNS[start:start + 2])
        outputs = list(PREDICTION_COLUMNS[start:start + 2])
        observed = actuals[targets].notna().all(axis=1)
        actual = actuals.loc[observed, targets].sum(axis=1)
        predicted = predictions.loc[observed, outputs].sum(axis=1)
        scores[name] = {
            "matches": len(actual),
            "mae": mean_absolute_error(actual, predicted) if len(actual) else float("nan"),
        }
    return pd.DataFrame.from_dict(scores, orient="index")
