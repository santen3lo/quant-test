from pathlib import Path

import pandas as pd

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS, read_matches
from .features import RESULT_DELAY, previous_match_features
from .form_model import fit_form_models, predict_form
from .form_variants import apply_sot_model, select_form
from .match_statistics import historical_stat_features
from .model import fit_baseline, predict_baseline
from .team_form import team_form_features
from .validation import training_ids


DEFAULT_FAMILY = "improved"
CORNERS_WEIGHT = 0.5
GOAL_VARIANT = "venue_sot"
CORNER_VARIANT = "venue"


def forecast_matches(
    history: pd.DataFrame,
    fixtures: pd.DataFrame,
    window_history: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    family: str = DEFAULT_FAMILY,
    core_ids: pd.Index | None = None,
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit once at cutoff, then predict fixtures with rolling result availability."""
    ensemble = family in {"selected", "improved"}
    if ensemble and core_ids is None:
        raise ValueError("Ensemble configurations require historical Core match IDs")
    history = history.loc[history["kickoff_utc"].lt(cutoff)].sort_values(["kickoff_utc", "match_id"])
    window_history = window_history.loc[window_history["kickoff_utc"].ge(cutoff)]
    if fixtures["kickoff_utc"].lt(cutoff).any():
        raise ValueError("Forecast fixtures must start at or after the training cutoff")
    training = history.loc[history["match_id"].isin(training_ids(history, cutoff, result_delay))]
    all_training = training
    if core_ids is not None:
        training = training.loc[training["match_id"].isin(core_ids)]
    training_targets = training.set_index("match_id")
    feature_history = pd.concat([history, window_history], ignore_index=True)

    if family == "baseline":
        train_features = previous_match_features(training, history, result_delay)
        models = fit_baseline(train_features, training_targets)
        fixture_features = previous_match_features(fixtures, feature_history, result_delay)
        return predict_baseline(models, fixture_features), fixture_features

    goals, corners = (GOAL_VARIANT, CORNER_VARIANT) if family == "improved" else ("form", "form")
    venue = goals in {"venue", "venue_sot"} or corners == "venue"
    feature_requests = all_training if ensemble else training
    train_features = team_form_features(feature_requests, history, result_delay, include_venue=venue)
    fixture_features = team_form_features(fixtures, feature_history, result_delay, include_venue=venue)
    training_core = train_features.loc[training_targets.index]

    def poisson_variant(variant, target_columns):
        models = fit_form_models(
            select_form(training_core, variant), training_targets, cutoff,
            target_columns=target_columns, result_delay=result_delay,
        )
        return predict_form(models, select_form(fixture_features, variant))

    if not ensemble:
        models = fit_form_models(
            training_core, training_targets, cutoff, family=family, result_delay=result_delay,
        )
        return predict_form(models, fixture_features), fixture_features

    if goals == corners and goals in {"form", "smoothed15", "venue"}:
        predictions = poisson_variant(goals, TARGET_COLUMNS)
    else:
        goal_forecast = poisson_variant(goals, TARGET_COLUMNS[:2])
        if goals in {"sot", "venue_sot"}:
            train_sot = historical_stat_features(training, history, ("sot",), result_delay)
            fixture_sot = historical_stat_features(fixtures, feature_history, ("sot",), result_delay)
            goal_forecast = apply_sot_model(
                select_form(training_core, goals), training_targets, select_form(fixture_features, goals),
                goal_forecast, train_sot, fixture_sot, cutoff, result_delay,
            )
        predictions = pd.concat([goal_forecast, poisson_variant(corners, TARGET_COLUMNS[2:])], axis=1)

    corner_columns = list(PREDICTION_COLUMNS[2:])
    corner_models = fit_form_models(
        select_form(train_features, "form"), all_training.set_index("match_id"), cutoff,
        family="catboost", target_columns=TARGET_COLUMNS[2:], result_delay=result_delay,
    )
    catboost_corners = predict_form(corner_models, select_form(fixture_features, "form"))
    predictions[corner_columns] = (
        (1 - CORNERS_WEIGHT) * predictions[corner_columns] + CORNERS_WEIGHT * catboost_corners
    )
    return predictions, fixture_features


def forecast_directory(
    directory: Path,
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    family: str = DEFAULT_FAMILY,
    core_ids: pd.Index | None = None,
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fixtures = read_matches(directory / "core_matches.parquet")
    window_history = read_matches(directory / "open_matches.parquet")
    predictions, _ = forecast_matches(
        history, fixtures, window_history, cutoff, family=family, core_ids=core_ids, result_delay=result_delay
    )
    return fixtures, predictions
