"""Decode candidate counters and measure their retrospective incremental value."""

import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from .compare_statistics import metrics
from .data import historical_directory, read_matches, validate_historical_matches
from .feed1 import FEED1_CANDIDATES, clock_checked_counts, discovery_samples, rank_codes, read_event_counts
from .form_model import fit_form_models, predict_form
from .match_statistics import historical_stat_features
from .team_form import team_form_features
from .validation import WINDOWS, training_ids, validation_fixtures


def candidate_codes(discovery: pd.DataFrame) -> pd.DataFrame:
    """Keep up to three candidates per side for one metric, using discovery only."""
    return (
        discovery.sort_values(["mae_positive", "mae", "code"])
        .groupby("side").head(3)[["side", "code"]]
    )


def main() -> None:
    directory = historical_directory(Path("data"))
    file = directory / "feed1_events.parquet"
    core = read_matches(directory / "core_matches.parquet")
    history = read_matches(directory / "open_matches.parquet")
    validate_historical_matches(core, history)
    names = ("spring_2025", "autumn_2025")
    end = WINDOWS[names[-1]].end
    core = core.loc[core["kickoff_utc"].lt(end)]
    history = history.loc[history["kickoff_utc"].lt(end)]
    report = {"sample": {}, "candidates": {}, "runs": []}
    samples = discovery_samples(core, history)
    started = perf_counter()
    sample_counts, covered = read_event_counts(file, pd.Index(pd.concat(samples.values())["match_id"]))
    report["discovery_seconds"] = round(perf_counter() - started, 3)
    ranked = {split: rank_codes(sample_counts, covered, matches) for split, matches in samples.items()}
    for split, matches in samples.items():
        report["sample"][split] = {
            "matches": len(matches),
            "leagues": int(matches["league_id"].nunique()),
            "with_both_sides": int(matches["match_id"].isin(covered).sum()),
        }
    for metric, frame in ranked["discovery"].groupby("metric"):
        top = candidate_codes(frame)
        report["candidates"][metric] = {
            split: json.loads(
                top.merge(rows.loc[rows["metric"].eq(metric)], on=["side", "code"], validate="1:1")
                .to_json(orient="records")
            )
            for split, rows in ranked.items()
        }

    started = perf_counter()
    eligible = history.loc[history["extra_time"].eq(False)]
    codes = sorted({code for sides in FEED1_CANDIDATES.values() for code in sides.values()})
    counts, covered = read_event_counts(
        file, pd.Index(eligible["match_id"]), codes
    )
    feed, report["clock_checks"] = clock_checked_counts(counts, covered, eligible)
    report["clock_checked_scan_seconds"] = round(perf_counter() - started, 3)
    form = team_form_features(core, history, include_venue=False)
    started = perf_counter()
    feed_features = historical_stat_features(
        core, history.join(feed, on="match_id"), tuple(FEED1_CANDIDATES)
    )
    report["feed_feature_seconds"] = round(perf_counter() - started, 3)
    targets = history.set_index("match_id")

    for name in names:
        window = WINDOWS[name]
        fixtures = validation_fixtures(core, window)
        ids = training_ids(history, window.start)
        ids = ids[ids.isin(core["match_id"])]
        fixture_ids = fixtures["match_id"]
        coverage = {}
        for stat in FEED1_CANDIDATES:
            counts = feed_features.loc[fixture_ids, [
                f"{side}_{stat}_for_n_15" for side in ("home", "away")
            ]].min(axis=1)
            coverage[stat] = {
                "both_have_history": int(counts.gt(0).sum()),
                "both_have_5_observations": int(counts.ge(5).sum()),
            }
        for label, inputs in (("form", form), ("form_feed1", pd.concat([form, feed_features], axis=1))):
            started = perf_counter()
            models = fit_form_models(inputs.loc[ids], targets, window.start)
            predictions = predict_form(models, inputs.loc[fixture_ids])
            report["runs"].append({
                "window": name, "features": label, "feature_count": len(inputs.columns),
                "train_matches": len(ids), "forecast_matches": len(fixtures),
                "history_coverage": coverage, "seconds": round(perf_counter() - started, 3),
                "metrics": metrics(fixtures, predictions),
            })
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
