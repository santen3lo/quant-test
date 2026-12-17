"""Reproduce the feature and team strength comparisons on the three 2025 windows."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS, historical_directory, read_matches, validate_historical_matches
from .evaluation import calibration_deciles, metrics
from .features import previous_match_features
from .form_model import CATBOOST_PARAMS, FORM_POISSON_PARAMS, fit_form_models, predict_form
from .form_variants import SOT_MIN_HISTORY, apply_sot_model, select_form, sot_coverage
from .match_statistics import historical_stat_features
from .model import BASELINE_MODEL_PARAMS, fit_baseline, predict_baseline
from .pipeline import CORNERS_WEIGHT
from .select_models import paired_weeks
from .team_form import FORM_WINDOWS, PRIOR_WEIGHT, team_form_features
from .team_strength import STRENGTH_ALPHA, fit_team_strength, predict_team_strength
from .validation import IMPROVEMENT_WINDOWS, WINDOWS, training_ids, validation_fixtures

GOALS = list(PREDICTION_COLUMNS[:2])
CORNERS = list(PREDICTION_COLUMNS[2:])
PREDICTIONS_PATH = Path("dist/improvement-predictions.parquet")


def duplicates(features):
    # Hash columns first, then confirm candidates by exact equality (including NaNs).
    groups = {}
    for name in features:
        column = features[name]
        signature = tuple(pd.util.hash_pandas_object(column, index=False).to_numpy()[::max(1, len(column) // 128)])
        groups.setdefault(signature, []).append(name)
    return {
        name: group[0]
        for group in groups.values()
        for name in group[1:]
        if features[name].equals(features[group[0]])
    }


def strength_segments(fixtures, predictions, teams_at_cutoff, form):
    candidates = ("selected", "strength", "strength_blend")
    groups = {
        f"competition:{name}": frame
        for name, frame in fixtures.groupby(fixtures["league_type"].fillna("unknown"))
    }
    new = ~fixtures["home_team_id"].isin(teams_at_cutoff) | ~fixtures["away_team_id"].isin(teams_at_cutoff)
    groups["new_team_at_cutoff"] = fixtures.loc[new]
    count_columns = ["home_goals_for_n_15", "away_goals_for_n_15"]
    short = fixtures["match_id"].map(form[count_columns].min(axis=1)).lt(5)
    groups["team_goal_history_under_5"] = fixtures.loc[short]
    groups["team_goal_history_at_least_5"] = fixtures.loc[~short]
    leagues = {
        league: frame for league, frame in fixtures.groupby("league_id") if len(frame) >= 50
    }
    for league, frame in leagues.items():
        groups[f"league:{league}:{frame['league_name'].iloc[0]}"] = frame

    def segment_scores(frame):
        return {
            name: {key: value for key, value in metrics(frame, predictions[name].loc[frame.match_id]).items()
                   if key.endswith("goals")}
            for name in candidates
        }

    output = {label: segment_scores(group) for label, group in groups.items() if not group.empty}
    # Check whether a single league explains the largest positive contribution to the blend.
    def contribution(frame):
        scores = segment_scores(frame)
        base = scores["selected"]["total_goals"]
        blend = scores["strength_blend"]["total_goals"]
        return (base["mae"] - blend["mae"]) * base["matches"] if base["matches"] else 0.0

    if leagues:
        league = max(leagues, key=lambda key: contribution(leagues[key]))
        output[f"without_largest_blend_contributor:{league}"] = segment_scores(
            fixtures.loc[~fixtures["league_id"].eq(league)]
        )
    return output


def compare_window(fixtures, history, core_ids, full_form, sot, last_match, cutoff, result_delay):
    ids = training_ids(history, cutoff, result_delay)
    train = ids[ids.isin(core_ids)]
    targets = history.set_index("match_id")
    feature_ids = fixtures["match_id"]
    times = {}

    def poisson(name, form, targets_to_fit=TARGET_COLUMNS):
        started = perf_counter()
        models = fit_form_models(
            form.loc[train], targets, cutoff, target_columns=targets_to_fit, result_delay=result_delay,
        )
        result = predict_form(models, form.loc[feature_ids])
        times[name] = round(perf_counter() - started, 3)
        return result

    base_form = select_form(full_form, "form")
    reference = poisson("poisson_core", base_form)
    started = perf_counter()
    cat = fit_form_models(
        base_form.loc[ids], targets, cutoff, family="catboost",
        target_columns=TARGET_COLUMNS[2:], result_delay=result_delay,
    )
    cat_corners = predict_form(cat, base_form.loc[feature_ids])
    times["catboost_open_corners"] = round(perf_counter() - started, 3)

    def blended_corners(poisson_forecast):
        return (1 - CORNERS_WEIGHT) * poisson_forecast[CORNERS] + CORNERS_WEIGHT * cat_corners

    selected = reference.assign(**blended_corners(reference))
    small = poisson("smoothed15", select_form(full_form, "smoothed15"))
    venue = poisson("venue_goals", full_form, TARGET_COLUMNS[:2])
    venue_corners = poisson("venue_corners", full_form, TARGET_COLUMNS[2:])
    combined = {
        "selected": selected,
        "poisson_core": reference,
        "smoothed15_poisson": small,
        "smoothed15": small.assign(**blended_corners(small)),
        "venue_goals": selected.assign(**venue),
        "venue_corners": selected.assign(**blended_corners(venue_corners)),
    }
    for name, form, fallback in (("sot", base_form, reference[GOALS]), ("venue_sot", full_form, venue)):
        started = perf_counter()
        goals = apply_sot_model(form.loc[train], targets, form.loc[feature_ids], fallback,
                                sot.loc[train], sot.loc[feature_ids], cutoff, result_delay)
        times[name] = round(perf_counter() - started, 3)
        combined[name] = selected.assign(**goals)

    started = perf_counter()
    strength = predict_team_strength(fit_team_strength(targets.loc[train], cutoff, result_delay), fixtures)
    combined["strength"] = selected.assign(**strength)
    combined["strength_blend"] = selected.assign(**((strength + selected[GOALS]) / 2))
    times["strength"] = round(perf_counter() - started, 3)
    started = perf_counter()
    combined["baseline"] = predict_baseline(fit_baseline(last_match.loc[ids], targets), last_match.loc[feature_ids])
    times["baseline"] = round(perf_counter() - started, 3)

    regular = sot_coverage(sot.loc[feature_ids])
    with_fact = targets.loc[train, list(TARGET_COLUMNS[:2])].notna().any(axis=1)
    played = targets.loc[train[with_fact]]
    seen = pd.Index(pd.concat([played["home_team_id"], played["away_team_id"]]).unique())
    new_team = ~fixtures["home_team_id"].isin(seen) | ~fixtures["away_team_id"].isin(seen)
    segments = {}
    for label, group in (
        ("sot_covered", fixtures.loc[fixtures["match_id"].map(regular)]),
        ("sot_sparse", fixtures.loc[~fixtures["match_id"].map(regular)]),
        ("new_team_core", fixtures.loc[new_team]),
    ):
        segments[label] = {name: metrics(group, prediction.loc[group["match_id"]])
                           for name, prediction in combined.items()}
    detail = {
        "cutoff": cutoff.isoformat(),
        "train_open": len(ids), "train_core": len(train), "forecast_matches": len(fixtures),
        "train_observed_open": targets.loc[ids, list(TARGET_COLUMNS)].count().to_dict(),
        "train_observed_core": targets.loc[train, list(TARGET_COLUMNS)].count().to_dict(),
        "identical_columns_60": duplicates(base_form.loc[train]),
        "identical_columns_108": duplicates(full_form.loc[train]),
        "sot_covered_matches": int(regular.sum()), "sot_covered_fraction": float(regular.mean()),
        "catboost_iterations": {target: model.iterations for target, model in cat.items()},
        "seconds": times,
        "metrics": {name: metrics(fixtures, prediction) for name, prediction in combined.items()},
        "weekly_vs_selected": {name: paired_weeks(fixtures, selected, prediction)
                               for name, prediction in combined.items() if name != "selected"},
        "strength_by_segment": strength_segments(fixtures, combined, seen, base_form.loc[feature_ids]),
        "coverage_segments": segments,
    }
    return combined, detail


def run_comparison(predictions_path=PREDICTIONS_PATH, delay_hours=24):
    directory = historical_directory(Path("data"))
    core = read_matches(directory / "core_matches.parquet")
    history = read_matches(directory / "open_matches.parquet")
    validate_historical_matches(core, history)
    end = WINDOWS[IMPROVEMENT_WINDOWS[-1]].end
    core = core.loc[core["kickoff_utc"].lt(end)]
    history = history.loc[history["kickoff_utc"].lt(end)]
    delay = pd.Timedelta(hours=delay_hours)
    started = perf_counter()
    full_form = team_form_features(history, history, result_delay=delay)
    sot = historical_stat_features(core, history, ("sot",), result_delay=delay)
    last_match = previous_match_features(history, history, result_delay=delay)
    report = {
        "settings": {
            "windows": list(IMPROVEMENT_WINDOWS), "delay_hours": delay_hours, "prior_weight": PRIOR_WEIGHT,
            "form_windows": FORM_WINDOWS, "features": {"selected": 60, "smoothed15": 8, "venue": 108, "sot_extra": 16},
            "sot_min_history_both_sides": SOT_MIN_HISTORY, "sot_model_fit": "all eligible Core, use only if covered",
            "strength_alpha": STRENGTH_ALPHA, "strength_training": "Core", "strength_blend_weight": 0.5,
            "catboost_corners_weight": CORNERS_WEIGHT, "legacy_baseline": BASELINE_MODEL_PARAMS,
            "poisson": FORM_POISSON_PARAMS, "catboost": CATBOOST_PARAMS,
            "bootstrap_seed": 42, "bootstrap_draws": 2000,
        },
        "prepare_seconds": round(perf_counter() - started, 3), "windows": {},
    }
    all_fixtures = []
    predictions_by_variant = {}
    for name in IMPROVEMENT_WINDOWS:
        print(f"Comparing {name}", file=sys.stderr, flush=True)
        window = WINDOWS[name]
        fixtures = validation_fixtures(core, window)
        forecasts, report["windows"][name] = compare_window(
            fixtures, history, pd.Index(core["match_id"]), full_form, sot, last_match, window.start, delay,
        )
        all_fixtures.append(fixtures.assign(window=name))
        for variant, prediction in forecasts.items():
            predictions_by_variant.setdefault(variant, []).append(prediction)
    fixtures = pd.concat(all_fixtures)
    combined = {name: pd.concat(parts) for name, parts in predictions_by_variant.items()}
    report["pooled"] = {
        "matches": len(fixtures),
        "metrics": {name: metrics(fixtures, prediction) for name, prediction in combined.items()},
        "weekly_vs_selected": {name: paired_weeks(fixtures, combined["selected"], prediction)
                               for name, prediction in combined.items() if name != "selected"},
        "calibration_deciles": {name: calibration_deciles(fixtures, prediction) for name, prediction in combined.items()
                                if name not in ("baseline", "poisson_core", "smoothed15_poisson")},
    }
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    windows = fixtures.set_index("match_id")["window"]
    output = pd.concat([pred.assign(variant=name, window=windows).reset_index()
                        for name, pred in combined.items()], ignore_index=True)
    output.to_parquet(predictions_path, index=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay-hours", type=int, choices=(24, 48), default=24)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    path = args.predictions or (
        PREDICTIONS_PATH if args.delay_hours == 24 else PREDICTIONS_PATH.with_stem("improvement-predictions-48h")
    )
    print(json.dumps(run_comparison(path, args.delay_hours), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
