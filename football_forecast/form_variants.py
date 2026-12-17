"""Feature selection and the optional shots-on-target branch."""

import pandas as pd

from .data import TARGET_COLUMNS
from .features import RESULT_DELAY
from .form_model import fit_form_models, predict_form


SOT_MIN_HISTORY = 5


def select_form(form: pd.DataFrame, variant: str) -> pd.DataFrame:
    if variant in {"venue", "venue_sot"}:
        return form
    columns = ~form.columns.str.contains("_venue_", regex=False)
    if variant == "smoothed15":
        columns &= form.columns.str.endswith("_smoothed_15")
    return form.loc[:, columns]


def sot_coverage(statistics: pd.DataFrame) -> pd.Series:
    counts = statistics[["home_sot_for_n_15", "away_sot_for_n_15"]]
    return counts.fillna(0).ge(SOT_MIN_HISTORY).all(axis=1)


def apply_sot_model(
    train_form: pd.DataFrame,
    targets: pd.DataFrame,
    fixture_form: pd.DataFrame,
    fallback: pd.DataFrame,
    train_statistics: pd.DataFrame,
    fixture_statistics: pd.DataFrame,
    cutoff: pd.Timestamp,
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> pd.DataFrame:
    """Replace the goal forecast only when both sides have sufficient past shots."""
    covered = sot_coverage(fixture_statistics)
    if not covered.any():
        return fallback
    models = fit_form_models(
        train_form.join(train_statistics), targets, cutoff,
        target_columns=TARGET_COLUMNS[:2], result_delay=result_delay,
    )
    inputs = fixture_form.loc[covered].join(fixture_statistics.loc[covered])
    prediction = fallback.copy()
    prediction.loc[inputs.index, :] = predict_form(models, inputs)
    return prediction
