import numpy as np
import pandas as pd

from .data import MATCH_COLUMNS
from .features import (
    RESULT_DELAY,
    TEAM_STATS,
    available_history,
    lookup_history,
    team_rows,
)


FORM_WINDOWS = (5, 15)
PRIOR_WEIGHT = 5.0
STATS = list(TEAM_STATS)


def rolling_snapshots(
    history: pd.DataFrame, keys: list[str], stats: tuple[str, ...] = TEAM_STATS,
) -> pd.DataFrame:
    snapshots = history[["available_at", *keys]].copy()
    grouped = history.groupby(keys, sort=False, observed=True)[list(stats)]
    for size in FORM_WINDOWS:
        rolling = grouped.rolling(size, min_periods=1)
        means = rolling.mean().droplevel(list(range(len(keys)))).reindex(history.index)
        counts = rolling.count().droplevel(list(range(len(keys)))).reindex(history.index)
        snapshots = pd.concat(
            [snapshots, means.add_suffix(f"_mean_{size}"), counts.add_suffix(f"_n_{size}")],
            axis=1,
        )
    return snapshots


def prior_snapshots(history: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    groups = [history[key] for key in keys]
    stats = history[STATS]
    sums = stats.fillna(0).groupby(groups, sort=False, observed=True).cumsum()
    counts = stats.notna().groupby(groups, sort=False, observed=True).cumsum()
    means = sums.div(counts.where(counts > 0))
    return pd.concat([history[["available_at", *keys]], means], axis=1)


def team_form_features(
    fixtures: pd.DataFrame,
    history: pd.DataFrame,
    result_delay: pd.Timedelta = RESULT_DELAY,
    prior_weight: float = PRIOR_WEIGHT,
    *,
    include_venue: bool = True,
) -> pd.DataFrame:
    """Compute one feature row per fixture from results available at kickoff."""
    if not fixtures["match_id"].is_unique:
        raise ValueError("Fixtures contain duplicate match IDs")
    if result_delay < pd.Timedelta(0) or not np.isfinite(prior_weight) or prior_weight <= 0:
        raise ValueError("Expected a nonnegative delay and a finite positive prior weight")

    teams = available_history(history, result_delay)
    teams = teams.loc[teams[STATS].notna().any(axis=1)].copy()
    # Float permits absent league IDs in a forecast schedule.
    teams["league_id"] = teams["league_id"].astype(float)
    requests = team_rows(fixtures.reindex(columns=[*MATCH_COLUMNS, "league_id"]))
    requests = requests[["match_id", "kickoff_utc", "team_id", "league_id", "venue"]]
    requests["league_id"] = requests["league_id"].astype(float)
    requests = requests.sort_values("kickoff_utc", kind="stable")

    recent = rolling_snapshots(teams, ["team_id"])
    recent["last_kickoff"] = teams["kickoff_utc"]
    recent["matches"] = teams.groupby("team_id", sort=False).cumcount() + 1
    form = lookup_history(requests, recent, "team_id")
    time_since_last = form["kickoff_utc"] - form.pop("last_kickoff")
    form["days_since_last_match"] = time_since_last / pd.Timedelta(days=1)
    lower_bound = requests.assign(
        boundary=requests["kickoff_utc"] - pd.Timedelta(days=14) + result_delay
    )
    older = lookup_history(
        lower_bound, recent[["available_at", "team_id", "matches"]], "team_id", "boundary"
    )
    count_14_days = form.pop("matches").fillna(0) - older["matches"].fillna(0)
    form["matches_last_14_days"] = count_14_days.clip(lower=0).astype(int)

    league_keys = ["league_id", "venue"]
    league_history = prior_snapshots(teams.dropna(subset=["league_id"]), league_keys)
    league = lookup_history(requests, league_history, league_keys)
    global_venue = lookup_history(requests, prior_snapshots(teams, ["venue"]), "venue")
    prior = league[STATS].combine_first(global_venue[STATS])

    form = form.drop(columns=["kickoff_utc", "team_id", "league_id", "available_at"])
    form = pd.concat([form, prior.add_prefix("prior_")], axis=1)
    if include_venue:
        venue_keys = ["team_id", "venue"]
        venue_snapshots = rolling_snapshots(teams, venue_keys)
        venue_form = lookup_history(requests, venue_snapshots, venue_keys)[
            venue_snapshots.columns.difference(["available_at", *venue_keys], sort=False)
        ]
        form = pd.concat([form, venue_form.add_prefix("venue_")], axis=1)

    smoothed = {}
    prefixes = ("", "venue_") if include_venue else ("",)
    for prefix in prefixes:
        for size in FORM_WINDOWS:
            for stat in STATS:
                mean = form[f"{prefix}{stat}_mean_{size}"]
                count_column = f"{prefix}{stat}_n_{size}"
                count = form[count_column].fillna(0).astype(int)
                form[count_column] = count
                estimate = (mean.fillna(0) * count + prior[stat] * prior_weight) / (count + prior_weight)
                smoothed[f"{prefix}{stat}_smoothed_{size}"] = estimate.combine_first(mean)

    form = pd.concat([form, pd.DataFrame(smoothed, index=form.index)], axis=1)
    by_side = [
        form.loc[form["venue"].eq(side)].drop(columns="venue").set_index("match_id").add_prefix(f"{side}_")
        for side in ("home", "away")
    ]
    return pd.concat(by_side, axis=1).reindex(fixtures["match_id"])
