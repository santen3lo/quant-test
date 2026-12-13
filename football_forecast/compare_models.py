"""Compare the day-three candidates on the two three-month development windows."""

import json
import sys
from pathlib import Path
from time import perf_counter

from .data import historical_directory, read_matches, validate_historical_matches
from .evaluation import score_predictions
from .features import previous_match_features
from .form_model import CATBOOST_PARAMS, FORM_POISSON_PARAMS, fit_form_models, predict_form
from .model import fit_baseline, predict_baseline
from .team_form import team_form_features
from .validation import WINDOWS, training_ids, validation_fixtures


def main() -> None:
    directory = historical_directory(Path("data"))
    core = read_matches(directory / "core_matches.parquet")
    history = read_matches(directory / "open_matches.parquet")
    validate_historical_matches(core, history)
    names = ("spring_2025", "autumn_2025")
    history = history.loc[history["kickoff_utc"] < WINDOWS[names[-1]].end]
    targets = history.set_index("match_id")

    started = perf_counter()
    baseline_features = previous_match_features(history, history)
    form_features = team_form_features(history, history, include_venue=False)
    report = {
        "feature_seconds": round(perf_counter() - started, 3),
        "form_features": len(form_features.columns),
        "poisson_params": FORM_POISSON_PARAMS,
        "catboost_params": CATBOOST_PARAMS,
        "runs": [],
    }

    for name in names:
        window = WINDOWS[name]
        fixtures = validation_fixtures(core, window)
        ids = training_ids(history, window.start)
        core_ids = ids[ids.isin(core["match_id"])]
        fixture_ids = fixtures["match_id"]

        for family, scope in (
            ("baseline", "open"), ("poisson", "open"), ("poisson", "core"),
            ("catboost", "open"), ("catboost", "core"),
        ):
            started = perf_counter()
            train = ids if scope == "open" else core_ids
            print(f"{name} {family} {scope}", file=sys.stderr, flush=True)
            if family == "baseline":
                models = fit_baseline(baseline_features.loc[train], targets)
                prediction = predict_baseline(models, baseline_features.loc[fixture_ids])
                iterations = {}
            else:
                models = fit_form_models(form_features.loc[train], targets, window.start, family=family)
                prediction = predict_form(models, form_features.loc[fixture_ids])
                iterations = {
                    target: model.iterations for target, model in models.items()
                    if model.iterations is not None
                }
            scores = score_predictions(fixtures, prediction)
            report["runs"].append({
                "window": name,
                "family": family,
                "training_scope": scope,
                "train_matches": len(train),
                "forecast_matches": len(fixtures),
                "iterations": iterations,
                "seconds": round(perf_counter() - started, 3),
                "metrics": json.loads(scores.to_json(orient="index", double_precision=12)),
            })
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
