from pathlib import Path

import pandas as pd

from .data import PREDICTION_COLUMNS, TARGET_COLUMNS, read_matches
from .features import previous_match_features
from .form_model import fit_form_models, predict_form
from .model import fit_baseline, predict_baseline
from .team_form import team_form_features
from .validation import training_ids


DEFAULT_FAMILY = "selected"
CORNERS_WEIGHT = 0.5


def forecast_matches(
    history: pd.DataFrame,
    fixtures: pd.DataFrame,
    window_history: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    family: str = DEFAULT_FAMILY,
    core_ids: pd.Index | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit once at cutoff, then predict fixtures with rolling result availability."""
    if family == "selected" and core_ids is None:
        raise ValueError("Selected configuration requires historical core match IDs")
    history = history.loc[history["kickoff_utc"].lt(cutoff)]
    window_history = window_history.loc[window_history["kickoff_utc"].ge(cutoff)]
    if fixtures["kickoff_utc"].lt(cutoff).any():
        raise ValueError("Forecast fixtures must start at or after the training cutoff")
    training = history.loc[history["match_id"].isin(training_ids(history, cutoff))]
    all_training = training
    if core_ids is not None:
        training = training.loc[training["match_id"].isin(core_ids)]
    training_targets = training.set_index("match_id")
    feature_history = pd.concat([history, window_history], ignore_index=True)

    if family == "baseline":
        train_features = previous_match_features(training, history)
        models = fit_baseline(train_features, training_targets)
        fixture_features = previous_match_features(fixtures, feature_history)
        return predict_baseline(models, fixture_features), fixture_features

    feature_requests = all_training if family == "selected" else training
    train_features = team_form_features(feature_requests, history, include_venue=False)
    models = fit_form_models(
        train_features.loc[training_targets.index], training_targets, cutoff,
        family="poisson" if family == "selected" else family,
    )
    fixture_features = team_form_features(fixtures, feature_history, include_venue=False)
    predictions = predict_form(models, fixture_features)
    if family == "selected":
        corner_columns = list(PREDICTION_COLUMNS[2:])
        corner_models = fit_form_models(
            train_features, all_training.set_index("match_id"), cutoff,
            family="catboost", target_columns=TARGET_COLUMNS[2:],
        )
        catboost_corners = predict_form(corner_models, fixture_features)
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fixtures = read_matches(directory / "core_matches.parquet")
    window_history = read_matches(directory / "open_matches.parquet")
    predictions, _ = forecast_matches(
        history, fixtures, window_history, cutoff, family=family, core_ids=core_ids
    )
    return fixtures, predictions
