"""Compare finalists on development data and quantify paired weekly uncertainty."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .compare_statistics import metrics
from .data import PREDICTION_COLUMNS, TARGET_COLUMNS, historical_directory, read_matches
from .evaluation import relative_metric_changes
from .features import previous_match_features
from .form_model import fit_form_models, predict_form
from .match_statistics import SHOT_STATS, XG_STATS, historical_stat_features
from .model import fit_baseline, predict_baseline
from .team_form import team_form_features
from .validation import WINDOWS, training_ids, validation_fixtures


def match_losses(fixtures, predictions):
    truth = fixtures.set_index("match_id")[list(TARGET_COLUMNS)]
    observed = truth.to_numpy(dtype=float)
    expected = predictions.loc[truth.index, list(PREDICTION_COLUMNS)].to_numpy()
    losses = {}
    for i, output in enumerate(PREDICTION_COLUMNS):
        actual, forecast = observed[:, i], expected[:, i]
        deviance = forecast - actual
        positive = actual > 0
        deviance[positive] += actual[positive] * np.log(actual[positive] / forecast[positive])
        losses[f"{output}_mae"] = np.abs(actual - forecast)
        losses[f"{output}_deviance"] = 2 * deviance
    for name, start in (("goals", 0), ("corners", 2)):
        cols = slice(start, start + 2)
        losses[f"total_{name}_mae"] = np.abs(observed[:, cols].sum(axis=1) - expected[:, cols].sum(axis=1))
    return pd.DataFrame(losses, index=truth.index)


def paired_weeks(fixtures, reference, candidate):
    dates = fixtures.set_index("match_id")["kickoff_utc"].dt.normalize()
    weeks = dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")
    difference = match_losses(fixtures, candidate) - match_losses(fixtures, reference)
    grouped = difference.groupby(weeks)
    totals, counts = grouped.sum().to_numpy(), grouped.count().to_numpy()
    samples = np.random.default_rng(42).integers(len(totals), size=(2000, len(totals)))
    denominators = counts[samples].sum(axis=1)
    draws = np.divide(totals[samples].sum(axis=1), denominators,
                      out=np.full(denominators.shape, np.nan), where=denominators > 0)
    intervals = np.nanquantile(draws, [0.025, 0.975], axis=0)
    return {
        "weeks": len(totals),
        "metrics": {
            name: {"delta": float(difference[name].mean()), "interval95": intervals[:, i].tolist()}
            for i, name in enumerate(difference.columns)
        },
    }


def main():
    directory = historical_directory(Path("data"))
    end = WINDOWS["autumn_2025"].end
    core = read_matches(directory / "core_matches.parquet").query("kickoff_utc < @end")
    history = read_matches(directory / "open_matches.parquet").query("kickoff_utc < @end")
    targets = history.set_index("match_id")
    form = team_form_features(history, history, include_venue=False)
    extra = historical_stat_features(core, history, (*SHOT_STATS, *XG_STATS))
    shots = form.loc[extra.index].join(extra.loc[:, extra.columns.str.contains(r"_(?:shots|sot)_")])
    xg = form.loc[extra.index].join(extra.loc[:, extra.columns.str.contains(r"_xg_")])
    baseline = previous_match_features(history, history)
    report = {}

    for name in ("spring_2025", "autumn_2025"):
        window = WINDOWS[name]
        fixtures = validation_fixtures(core, window)
        ids = training_ids(history, window.start)
        core_ids = ids[ids.isin(core["match_id"])]
        fixture_ids = fixtures["match_id"]
        predictions, seconds = {}, {}
        for label, inputs, selected, family in (
            ("form", form, core_ids, "poisson"),
            ("catboost", form, ids, "catboost"),
            ("shots", shots, core_ids, "poisson"),
            ("xg", xg, core_ids, "poisson"),
        ):
            started = perf_counter()
            models = fit_form_models(inputs.loc[selected], targets, window.start, family=family)
            predictions[label] = predict_form(models, inputs.loc[fixture_ids])
            seconds[label] = round(perf_counter() - started, 3)
        predictions["blend"] = (predictions["form"] + predictions["catboost"]) / 2
        models = fit_baseline(baseline.loc[ids], targets)
        predictions["baseline"] = predict_baseline(models, baseline.loc[fixture_ids])
        scores = {label: metrics(fixtures, pred) for label, pred in predictions.items()}
        top_leagues = fixtures["league_id"].value_counts().head(5).index
        league_metrics = {}
        for league_id in top_leagues:
            group = fixtures.loc[fixtures["league_id"].eq(league_id)]
            league_metrics[str(league_id)] = {
                "name": group["league_name"].iloc[0],
                "metrics": {label: metrics(group, pred.loc[group["match_id"]])
                            for label, pred in predictions.items()},
            }
        fact = fixtures.set_index("match_id")[list(TARGET_COLUMNS)]
        fact.columns = PREDICTION_COLUMNS
        report[name] = {
            "fit_predict_seconds": seconds, "metrics": scores,
            "relative_to_baseline_percent": {
                label: relative_metric_changes(scores["baseline"], result)
                for label, result in scores.items() if label != "baseline"
            },
            "calibration": {
                "actual": fact.mean().to_dict(),
                **{label: pred.where(fact.notna()).mean().to_dict() for label, pred in predictions.items()},
            },
            "largest_leagues": league_metrics,
            "paired_vs_form": {
                label: paired_weeks(fixtures, predictions["form"], pred)
                for label, pred in predictions.items() if label not in ("form", "baseline")
            },
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
