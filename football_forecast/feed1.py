"""Research utilities for comparing Feed 1 counters with match statistics."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .features import outcome_availability


CLOCKS = ["event_time", "clock_time"]
EXPECTED = {
    "goals": ("home_goals_90", "away_goals_90"),
    "corners": ("home_corners_90", "away_corners_90"),
    "shots": ("shots_h", "shots_a"),
    "shots_on_target": ("sot_h", "sot_a"),
}
FEED1_CANDIDATES = {
    "feed1_goal": {"home": "event155", "away": "event21"},
    "feed1_corner": {"home": "event114", "away": "event64"},
}


def read_event_counts(
    file: Path, match_ids: pd.Index, codes: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Index]:
    """Aggregate a projection in bounded batches, including keys spanning batches."""
    columns = ["match_id", "side", "event", *CLOCKS]
    wanted = pa.array(match_ids, type=pa.int64())
    code_values = pa.array(codes, type=pa.large_string()) if codes else None
    parts = []
    covered = {"home": set(), "away": set()}
    for batch in pq.ParquetFile(file).iter_batches(batch_size=500_000, columns=columns):
        batch = batch.filter(pc.is_in(batch["match_id"], value_set=wanted))
        if not batch.num_rows:
            continue
        for side, seen in covered.items():
            side_ids = batch["match_id"].filter(pc.equal(batch["side"], side))
            seen.update(pc.unique(side_ids).to_pylist())
        if code_values is not None:
            batch = batch.filter(pc.is_in(batch["event"], value_set=code_values))
        if not batch.num_rows:
            continue
        rows = batch.to_pandas()
        rows = rows.loc[rows["side"].isin(["home", "away"])]
        grouped = rows.groupby(["match_id", "side", "event"], sort=False)
        parts.append(grouped.agg(
            count=("event", "size"),
            event_time_min=("event_time", "min"),
            event_time_max=("event_time", "max"),
            clock_time_min=("clock_time", "min"),
            clock_time_max=("clock_time", "max"),
            event_time_n=("event_time", "count"),
            clock_time_n=("clock_time", "count"),
        ))
    if not parts:
        raise ValueError("No sided events found in Feed 1 for the requested selection")
    combined = pd.concat(parts).groupby(level=[0, 1, 2], sort=False).agg({
        "count": "sum", "event_time_min": "min", "event_time_max": "max",
        "clock_time_min": "min", "clock_time_max": "max",
        "event_time_n": "sum", "clock_time_n": "sum",
    })
    both_sides = covered["home"].intersection(covered["away"])
    return combined, pd.Index(sorted(both_sides), name="match_id")


def discovery_samples(core: pd.DataFrame, history: pd.DataFrame) -> dict[str, pd.DataFrame]:
    history = history.loc[
        history["match_id"].isin(core["match_id"]) & history["extra_time"].eq(False)
        & outcome_availability(history).lt(pd.Timestamp("2025-03-01", tz="UTC"))
    ]
    boundary = pd.Timestamp("2024-12-01", tz="UTC")
    samples = {
        "discovery": history.loc[history["kickoff_utc"].lt(boundary)],
        "confirmation": history.loc[history["kickoff_utc"].ge(boundary)],
    }
    return {
        label: rows.sample(n=min(4000, len(rows)), random_state=42)
        for label, rows in samples.items()
    }


def rank_codes(
    counts: pd.DataFrame, covered: pd.Index, matches: pd.DataFrame,
) -> pd.DataFrame:
    """Compare code counts with nonmissing observed totals on both sides."""
    actuals = matches.set_index("match_id")
    report = []
    for side, columns in zip(("home", "away"), zip(*EXPECTED.values())):
        table = (
            counts.xs(side, level="side")["count"].unstack("event")
            .reindex(actuals.index.intersection(covered)).fillna(0)
        )
        for (metric, _), column in zip(EXPECTED.items(), columns):
            truth = actuals.loc[table.index, column]
            observed = truth.notna()
            positive = truth.gt(0)
            estimate = table.loc[observed]
            error = estimate.sub(truth[observed], axis=0).abs()
            statistics = pd.DataFrame({
                "mae": error.mean(),
                "mae_positive": error.loc[positive[observed]].mean(),
                "exact": error.eq(0).mean(),
                "nonzero_rate": estimate.gt(0).mean(),
                "correlation": estimate.loc[:, estimate.nunique().gt(1)].corrwith(truth[observed]),
            }).assign(metric=metric, side=side, matches=int(observed.sum()),
                      positive_matches=int(positive.sum()))
            report.append(statistics.rename_axis("code").reset_index())
    return pd.concat(report, ignore_index=True)


def clock_checked_counts(
    counts: pd.DataFrame, covered: pd.Index, matches: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Return research proxies for matches with sided coverage and plausible clocks."""
    starts = matches.loc[matches["extra_time"].eq(False)].set_index("match_id")["kickoff_utc"]
    starts = starts.loc[starts.index.isin(covered)]
    output = pd.DataFrame(index=starts.index)
    audit = {}
    sided = counts.reset_index()
    sided = sided.loc[sided["match_id"].isin(starts.index)]
    for metric, codes in FEED1_CANDIDATES.items():
        events = sided.loc[sided["side"].map(codes).eq(sided["event"])]
        kickoff = events["match_id"].map(starts)
        failed_clock = {}
        after_delay = {}
        invalid = pd.Series(False, index=events.index)
        for clock in CLOCKS:
            missing = events[f"{clock}_n"].ne(events["count"])
            too_early = events[f"{clock}_min"].lt(kickoff - pd.Timedelta(minutes=15))
            too_late = events[f"{clock}_max"].gt(kickoff + pd.Timedelta(hours=4))
            late_for_forecast = events[f"{clock}_max"].ge(kickoff + pd.Timedelta(days=1))
            rejected = missing | too_early | too_late | late_for_forecast
            failed_clock[clock] = int(events.loc[rejected, "match_id"].nunique())
            after_delay[clock] = int(events.loc[late_for_forecast, "match_id"].nunique())
            invalid |= rejected
        excluded = pd.Index(events.loc[invalid, "match_id"].unique())
        for side in ("home", "away"):
            side_counts = events.loc[events["side"].eq(side)].set_index("match_id")["count"]
            values = side_counts.reindex(starts.index, fill_value=0)
            output[f"{metric}_{side[0]}"] = values.where(~values.index.isin(excluded))
        audit[metric] = {
            "codes_by_side": codes,
            "with_both_sides_no_extra_time": len(starts),
            "invalid_by_clock": failed_clock,
            "clock_at_or_after_24_hours": after_delay,
            "excluded_matches": len(excluded),
            "retained_matches": len(starts) - len(excluded),
        }
    return output, audit
