import pandas as pd

# The match tables supply kickoff times but no result publication times.
RESULT_DELAY = pd.Timedelta(hours=24)
TEAM_STATS = ("goals_for", "goals_against", "corners_for", "corners_against")


def outcome_availability(
    matches: pd.DataFrame, result_delay: pd.Timedelta = RESULT_DELAY
) -> pd.Series:
    """Возвращаем колнку, когда закончится задержка, для каждого матча"""
    if pd.isna(result_delay) or result_delay < pd.Timedelta(0):
        raise ValueError("Result delay must be nonnegative and defined")
    return matches["kickoff_utc"] + result_delay


def team_rows(matches: pd.DataFrame) -> pd.DataFrame:
    """Represent each fixture from the perspective of each of its teams."""
    metadata = matches.reindex(columns=["match_id", "kickoff_utc", "league_id"])
    sides = []
    for venue, opponent in (("home", "away"), ("away", "home")):
        rows = metadata.assign(
            team_id=matches[f"{venue}_team_id"],
            opponent_id=matches[f"{opponent}_team_id"],
            venue=venue,
        )
        for stat in TEAM_STATS:
            metric, direction = stat.rsplit("_", 1)
            side = venue if direction == "for" else opponent
            column = f"{side}_{metric}_90"
            rows[stat] = matches[column].astype(float) if column in matches else float("nan")
        sides.append(rows)
    return pd.concat(sides, ignore_index=True)


def available_history(history: pd.DataFrame, result_delay: pd.Timedelta) -> pd.DataFrame:
    """Проверяем уникальность match_id, преобразуем записи в 2 строки с помощью
        team_rows(), сортируем"""
    if not history["match_id"].is_unique:
        raise ValueError("History contains duplicate match IDs")
    teams = team_rows(history)
    teams["available_at"] = outcome_availability(teams, result_delay)
    return teams.sort_values(["available_at", "match_id", "venue"], ignore_index=True)


def lookup_history(
    requests: pd.DataFrame, snapshots: pd.DataFrame,
    keys: str | list[str], time: str = "kickoff_utc",
) -> pd.DataFrame:
    """Соединение таблиц по времени"""
    return pd.merge_asof(
        requests.sort_values(time, kind="stable"), snapshots,
        left_on=time, right_on="available_at", by=keys,
        direction="backward", allow_exact_matches=False,
    )


def previous_match_features(
    fixtures: pd.DataFrame,
    history: pd.DataFrame,
    result_delay: pd.Timedelta = RESULT_DELAY,
) -> pd.DataFrame:
    """Look up each team's latest available result at each fixture's kickoff."""
    team_history = available_history(history, result_delay)[
        ["team_id", "available_at", *TEAM_STATS]
    ]
    features_by_side = []
    for side in ("home", "away"):
        requests = fixtures[
            ["match_id", "kickoff_utc", f"{side}_team_id"]
        ].rename(columns={f"{side}_team_id": "team_id"})
        previous = lookup_history(requests, team_history, "team_id")
        features_by_side.append(
            previous.set_index("match_id")[list(TEAM_STATS)].add_prefix(f"{side}_")
        )
    return pd.concat(features_by_side, axis=1).reindex(fixtures["match_id"])
