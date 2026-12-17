"""Run the frozen notebook configuration once over January and February 2026."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from .data import TARGET_COLUMNS, historical_directory, read_matches, validate_historical_matches
from .evaluation import calibration_deciles, forecast_diagnostics, metrics, relative_metric_changes
from .form_variants import sot_coverage
from .match_statistics import XG_STATS, historical_stat_features
from .pipeline import forecast_matches
from .validation import WINDOWS, training_ids, validation_fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("selected", "improved"), default="selected")
    parser.add_argument("--delay-hours", type=int, choices=(24, 48), default=24)
    args = parser.parse_args()
    result_delay = pd.Timedelta(hours=args.delay_hours)
    directory = historical_directory(Path("data"))
    core = read_matches(directory / "core_matches.parquet")
    history = read_matches(directory / "open_matches.parquet")
    validate_historical_matches(core, history)
    window = WINDOWS["holdout_2026"]
    fixtures = validation_fixtures(core, window)
    window_history = validation_fixtures(history, window)
    keep = history["kickoff_utc"].lt(window.start)
    historical = history.loc[keep]
    core_ids = pd.Index(core.loc[core["kickoff_utc"].lt(window.start), "match_id"])
    seconds = {}
    started = perf_counter()
    selected, selected_features = forecast_matches(
        historical, fixtures, window_history, window.start, family="selected", core_ids=core_ids,
        result_delay=result_delay,
    )
    seconds["selected"] = round(perf_counter() - started, 3)
    started = perf_counter()
    baseline, _ = forecast_matches(
        historical, fixtures, window_history, window.start, family="baseline", result_delay=result_delay,
    )
    seconds["baseline"] = round(perf_counter() - started, 3)

    ids = training_ids(historical, window.start, result_delay)
    played = historical.loc[historical["match_id"].isin(ids)]
    played = played.loc[played[list(TARGET_COLUMNS)].notna().any(axis=1)]
    teams = pd.Index(pd.concat([played["home_team_id"], played["away_team_id"]]).unique())
    new_team = ~fixtures["home_team_id"].isin(teams) | ~fixtures["away_team_id"].isin(teams)
    combined_history = pd.concat([historical, window_history], ignore_index=True)
    coverage = historical_stat_features(
        fixtures, combined_history, XG_STATS, result_delay,
    )[["home_xg_for_n_15", "away_xg_for_n_15"]].min(axis=1)
    sparse_xg = fixtures["match_id"].map(coverage).lt(5)
    groups = {
        "all": fixtures,
        "january": fixtures.loc[fixtures["kickoff_utc"].dt.month.eq(1)],
        "february": fixtures.loc[fixtures["kickoff_utc"].dt.month.eq(2)],
        "at_least_one_team_unseen_at_cutoff": fixtures.loc[new_team],
        "sparse_xg_before_match": fixtures.loc[sparse_xg],
        "rich_xg_before_match": fixtures.loc[~sparse_xg],
    }
    for league_id in fixtures["league_id"].value_counts().head(5).index:
        group = fixtures.loc[fixtures["league_id"].eq(league_id)]
        groups[f"league_{league_id}_{group['league_name'].iloc[0]}"] = group

    forecasts = {"baseline": baseline, "selected": selected}
    extra_diagnostics = {}
    if args.family == "improved":
        started = perf_counter()
        improved, features = forecast_matches(
            historical, fixtures, window_history, window.start, family="improved", core_ids=core_ids,
            result_delay=result_delay,
        )
        seconds["improved"] = round(perf_counter() - started, 3)
        forecasts["improved"] = improved
        covered = fixtures["match_id"].map(sot_coverage(
            historical_stat_features(fixtures, combined_history, ("sot",), result_delay)
        ))
        groups["shots_on_target_covered"] = fixtures.loc[covered]
        groups["shots_on_target_sparse"] = fixtures.loc[~covered]
        improved_means, _ = forecast_diagnostics(fixtures, improved, features)
        extra_diagnostics = {
            "result_delay_hours": args.delay_hours, "shots_on_target_coverage": float(covered.mean()),
            "improved_calibration": json.loads(improved_means.to_json(orient="index")),
            "improved_deciles": calibration_deciles(fixtures, improved),
            "selected_deciles": calibration_deciles(fixtures, selected),
        }
    comparisons = {}
    for name, group in groups.items():
        scores = {
            label: metrics(group, prediction.loc[group["match_id"]])
            for label, prediction in forecasts.items()
        }
        scores["relative_change_percent"] = relative_metric_changes(scores["baseline"], scores["selected"])
        if "improved" in forecasts:
            scores["improved_vs_selected_percent"] = relative_metric_changes(scores["selected"], scores["improved"])
        comparisons[name] = {"fixtures": len(group), **scores}
    means, _ = forecast_diagnostics(fixtures, selected, selected_features)
    print(json.dumps({
        "training_cutoff_utc": window.start.isoformat(),
        "period_end_exclusive_utc": window.end.isoformat(),
        "training_matches": {
            "baseline_open": len(ids),
            "selected_poisson_core": int(ids.isin(core_ids).sum()),
            "selected_catboost_open": len(ids),
        },
        "seconds": seconds,
        "selected_calibration": json.loads(means.to_json(orient="index")),
        "groups": comparisons,
        **extra_diagnostics,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
