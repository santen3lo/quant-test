"""Prematch features from post-match statistics of previously played games."""

import pandas as pd

from .data import MATCH_COLUMNS
from .features import RESULT_DELAY, TEAM_STATS, available_history, lookup_history, team_rows
from .team_form import rolling_snapshots


SHOT_STATS = ("shots", "sot")
XG_STATS = ("xg",)


def historical_stat_features(
    fixtures: pd.DataFrame,
    history: pd.DataFrame,
    metrics: tuple[str, ...],
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> pd.DataFrame:
    """Get means and observation counts from the last 5 and 15 available games."""
    if not fixtures["match_id"].is_unique:
        raise ValueError("Fixtures contain duplicate match IDs")
    teams = available_history(history, result_delay)
    teams = teams.loc[teams[list(TEAM_STATS)].notna().any(axis=1)].copy()
    # The published match statistics may include extra time, unlike the *_90 targets.
    by_id = history.set_index("match_id")
    regular_time = teams["match_id"].map(by_id.reindex(columns=["extra_time"])["extra_time"]).eq(False)
    columns = []
    for metric in metrics:
        home, away = (
            teams["match_id"].map(by_id.reindex(columns=[f"{metric}_{side}"])[f"{metric}_{side}"])
            .astype(float).where(regular_time)
            for side in ("h", "a")
        )
        is_home = teams["venue"].eq("home")
        for direction, values in (("for", home.where(is_home, away)), ("against", away.where(is_home, home))):
            column = f"{metric}_{direction}"
            teams[column] = values
            columns.append(column)

    snapshots = rolling_snapshots(teams, ["team_id"], tuple(columns))
    requests = team_rows(fixtures.loc[:, list(MATCH_COLUMNS)])[
        ["match_id", "kickoff_utc", "team_id", "venue"]
    ]
    form = lookup_history(requests, snapshots, "team_id")
    stat_columns = snapshots.columns.drop(["team_id", "available_at"])
    counts = [column for column in stat_columns if "_n_" in column]
    form[counts] = form[counts].fillna(0).astype(int)
    by_side = [
        form.loc[form["venue"].eq(side)].set_index("match_id")[stat_columns].add_prefix(f"{side}_")
        for side in ("home", "away")
    ]
    return pd.concat(by_side, axis=1).reindex(fixtures["match_id"])
