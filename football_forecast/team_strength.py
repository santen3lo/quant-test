"""Regularized attack and defence effects estimated before each evaluation window."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import RESULT_DELAY, outcome_availability, team_rows


STRENGTH_ALPHA = 1e-4


def strength_rows(matches: pd.DataFrame) -> pd.DataFrame:
    rows = team_rows(matches)
    return rows.assign(is_home=rows["venue"].eq("home").astype(float))


def fit_team_strength(
    matches: pd.DataFrame, cutoff: pd.Timestamp, result_delay: pd.Timedelta = RESULT_DELAY,
) -> Pipeline:
    eligible = outcome_availability(matches, result_delay).lt(cutoff)
    rows = strength_rows(matches.loc[eligible])
    rows = rows.loc[rows["goals_for"].notna()]
    if rows.empty:
        raise ValueError("No available goals for the team strength model")
    # Unknown categories contribute zero to the linear predictor.
    design = ColumnTransformer(
        [
            ("effects", OneHotEncoder(handle_unknown="ignore"), ["league_id", "team_id", "opponent_id"]),
            ("home", "passthrough", ["is_home"]),
        ],
        sparse_threshold=1.0,
    )
    model = make_pipeline(design, PoissonRegressor(alpha=STRENGTH_ALPHA, max_iter=500, tol=1e-6))
    return model.fit(rows, rows["goals_for"])


def predict_team_strength(model: Pipeline, fixtures: pd.DataFrame) -> pd.DataFrame:
    if fixtures.empty:
        return pd.DataFrame(columns=["home_goals", "away_goals"], index=pd.Index(fixtures["match_id"]), dtype=float)
    rows = strength_rows(fixtures)
    rows["prediction"] = model.predict(rows).clip(min=1e-8)
    predictions = {
        f"{side}_goals": rows.loc[rows["venue"].eq(side), ["match_id", "prediction"]]
        .set_index("match_id")["prediction"]
        for side in ("home", "away")
    }
    return pd.DataFrame(predictions).reindex(fixtures["match_id"])
