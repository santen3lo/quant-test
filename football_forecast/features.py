import pandas as pd

from .data import MATCH_COLUMNS, TARGET_COLUMNS


# The match tables supply kickoff times but no result publication times.
RESULT_DELAY = pd.Timedelta(hours=24)
TEAM_STATS = ("goals_for", "goals_against", "corners_for", "corners_against")


def outcome_availability(
    matches: pd.DataFrame, result_delay: pd.Timedelta = RESULT_DELAY
) -> pd.Series:
    return matches["kickoff_utc"] + result_delay


def previous_match_features(
    fixtures: pd.DataFrame,
    history: pd.DataFrame,
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> pd.DataFrame:
    """Look up each team's latest available result at each fixture's kickoff."""
    if not history["match_id"].is_unique:
        raise ValueError("History contains duplicate match IDs")
    home_goals, away_goals, home_corners, away_corners = TARGET_COLUMNS
    outcomes = history.reindex(columns=TARGET_COLUMNS).astype(float)
    times = outcome_availability(history, result_delay)
    home_history = pd.DataFrame({
        "match_id": history["match_id"],
        "team_id": history["home_team_id"],
        "available_at": times,
        "goals_for": outcomes[home_goals],
        "goals_against": outcomes[away_goals],
        "corners_for": outcomes[home_corners],
        "corners_against": outcomes[away_corners],
    })
    away_history = pd.DataFrame({
        "match_id": history["match_id"],
        "team_id": history["away_team_id"],
        "available_at": times,
        "goals_for": outcomes[away_goals],
        "goals_against": outcomes[home_goals],
        "corners_for": outcomes[away_corners],
        "corners_against": outcomes[home_corners],
    })
    team_history = (
        pd.concat([home_history, away_history], ignore_index=True)
        .sort_values(["available_at", "match_id"])
        .drop(columns="match_id")
    )

    ordered_fixtures = fixtures.loc[:, list(MATCH_COLUMNS)].sort_values("kickoff_utc")
    features_by_side = []
    for side in ("home", "away"):
        requests = ordered_fixtures[
            ["match_id", "kickoff_utc", f"{side}_team_id"]
        ].rename(columns={f"{side}_team_id": "team_id"})
        previous = pd.merge_asof(
            requests, team_history, left_on="kickoff_utc", right_on="available_at",
            by="team_id", direction="backward", allow_exact_matches=False,
        )
        features_by_side.append(
            previous.set_index("match_id")[list(TEAM_STATS)].add_prefix(f"{side}_")
        )
    return pd.concat(features_by_side, axis=1).reindex(fixtures["match_id"])
