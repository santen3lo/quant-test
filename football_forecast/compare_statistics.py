"""Measure incremental match statistics on the two development windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from .data import historical_directory, read_matches, validate_historical_matches
from .evaluation import metrics
from .form_model import fit_form_models, predict_form
from .match_statistics import SHOT_STATS, XG_STATS, historical_stat_features
from .team_form import team_form_features
from .validation import WINDOWS, training_ids, validation_fixtures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--improvements", action="store_true", help="Run the three-window improvement plan")
    if parser.parse_args().improvements:
        from .improvements import main as compare_improvements

        compare_improvements([])
        return
    directory = historical_directory(Path("data"))
    core = read_matches(directory / "core_matches.parquet")
    history = read_matches(directory / "open_matches.parquet")
    validate_historical_matches(core, history)
    names = ("spring_2025", "autumn_2025")
    end = WINDOWS[names[-1]].end
    core = core.loc[core["kickoff_utc"].lt(end)]
    history = history.loc[history["kickoff_utc"].lt(end)]
    targets = history.set_index("match_id")
    started = perf_counter()
    form = team_form_features(core, history, include_venue=False)
    report = {"form_seconds": round(perf_counter() - started, 3), "runs": []}
    started = perf_counter()
    extra = historical_stat_features(core, history, (*SHOT_STATS, *XG_STATS))
    report["statistics_seconds"] = round(perf_counter() - started, 3)
    shots = extra.loc[:, extra.columns.str.contains(r"_(?:shots|sot)_")]
    xg = extra.loc[:, extra.columns.str.contains(r"_xg_")]
    coverage = pd.DataFrame({
        stat: extra[[f"{side}_{stat}_for_n_15" for side in ("home", "away")]].min(axis=1)
        for stat in (*SHOT_STATS, *XG_STATS)
    })

    for name in names:
        window = WINDOWS[name]
        fixtures = validation_fixtures(core, window)
        ids = training_ids(history, window.start)
        ids = ids[ids.isin(core["match_id"])]
        fixture_ids = fixtures["match_id"]
        coverage_window = coverage.loc[fixture_ids]
        for label, inputs in (
            ("form", form),
            ("form_shots_only", form.join(shots.filter(like="_shots_"))),
            ("form_sot_only", form.join(shots.filter(like="_sot_"))),
            ("form_shots", pd.concat([form, shots], axis=1)),
            ("form_xg", pd.concat([form, xg], axis=1)),
            ("form_shots_xg", pd.concat([form, extra], axis=1)),
        ):
            started = perf_counter()
            models = fit_form_models(inputs.loc[ids], targets, window.start)
            predictions = predict_form(models, inputs.loc[fixture_ids])
            by_coverage = {}
            for stat in coverage_window:
                rich = coverage_window[stat].ge(5)
                for group, mask in (("rich", rich), ("sparse", ~rich)):
                    group_ids = rich.index[mask]
                    group_fixtures = fixtures.loc[fixtures["match_id"].isin(group_ids)]
                    by_coverage[f"{stat}_{group}"] = metrics(group_fixtures, predictions.loc[group_ids])
            report["runs"].append({
                "window": name,
                "features": label,
                "feature_count": len(inputs.columns),
                "train_matches": len(ids),
                "forecast_matches": len(fixtures),
                "coverage": {
                    stat: {
                        "both_have_history": int(coverage_window[stat].gt(0).sum()),
                        "both_have_5_observations": int(coverage_window[stat].ge(5).sum()),
                    } for stat in coverage_window
                },
                "seconds": round(perf_counter() - started, 3),
                "metrics": metrics(fixtures, predictions),
                "by_coverage": by_coverage,
            })
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
