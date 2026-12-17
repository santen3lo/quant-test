import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS, aligned_predictions


def metrics(fixtures: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    return json.loads(score_predictions(fixtures, predictions).to_json(orient="index", double_precision=12))


def calibration_deciles(fixtures: pd.DataFrame, prediction: pd.DataFrame) -> dict:
    observed = fixtures.set_index("match_id")[list(TARGET_COLUMNS)]
    observed.columns = PREDICTION_COLUMNS
    report = {}
    for output in prediction:
        rows = pd.DataFrame({"actual": observed[output], "expected": prediction[output]}).dropna()
        if rows.empty:
            report[output] = []
            continue
        rows = rows.sort_values("expected", kind="stable")
        rows["decile"] = np.arange(len(rows)) * 10 // len(rows) + 1
        report[output] = rows.groupby("decile").agg(
            matches=("actual", "size"), actual=("actual", "mean"), expected=("expected", "mean"),
        ).reset_index().to_dict("records")
    return report


def score_predictions(fixtures: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    actuals = fixtures.set_index("match_id")[list(TARGET_COLUMNS)]
    predictions = aligned_predictions(fixtures, predictions)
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


def forecast_diagnostics(
    fixtures: pd.DataFrame, predictions: pd.DataFrame, features: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize calibration and absolute errors by competition and available history."""
    predictions = aligned_predictions(fixtures, predictions)
    fixtures = fixtures.set_index("match_id")
    features = features.loc[fixtures.index]
    means = {}
    groups = []
    for target, output in zip(TARGET_COLUMNS, PREDICTION_COLUMNS):
        actual = fixtures[target]
        prediction = predictions[output]
        observed = actual.notna()
        means[output] = {
            "matches": int(observed.sum()),
            "actual_mean": actual[observed].mean(),
            "prediction_mean": prediction[observed].mean(),
        }
        errors = (actual - prediction).abs()
        breakdowns = {"competition": fixtures["league_type"].fillna("unknown")}
        side, stat = output.split("_")
        opponent = "away" if side == "home" else "home"
        columns = [f"{side}_{stat}_for_n_15", f"{opponent}_{stat}_against_n_15"]
        if set(columns).issubset(features.columns):
            counts = features[columns].min(axis=1)
            breakdowns["observed_history"] = pd.cut(
                counts, bins=[-1, 0, 4, 14, 15], labels=["0", "1-4", "5-14", "15"]
            )
        for dimension, labels in breakdowns.items():
            summary = errors.groupby(labels, observed=True).agg(matches="count", mae="mean")
            groups.append(summary.reset_index(drop=False, names="group").assign(
                target=output, dimension=dimension
            ))
    return pd.DataFrame.from_dict(means, orient="index"), pd.concat(groups, ignore_index=True)


def relative_metric_changes(reference: dict, candidate: dict) -> dict:
    """Relative percentage change on the same fixtures, for errors with nonzero references."""
    return {
        target: {
            metric: 100 * (value / reference[target][metric] - 1)
            for metric, value in values.items()
            if metric != "matches" and value is not None and reference[target][metric]
        }
        for target, values in candidate.items()
    }
