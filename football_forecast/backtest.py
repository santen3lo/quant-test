"""Run the historical baseline on the development windows and print a JSON log."""

import json
import os
import platform
import resource
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .data import TARGET_COLUMNS, historical_directory, read_matches, validate_historical_matches
from .evaluation import score_predictions
from .features import RESULT_DELAY, previous_match_features
from .model import BASELINE_MODEL_PARAMS, fit_baseline, predict_baseline
from .validation import DEVELOPMENT_WINDOWS, WINDOWS, training_ids, validation_fixtures


def main() -> None:
    started = perf_counter()
    directory = historical_directory(Path("data"))
    core = read_matches(directory / "core_matches.parquet")
    history = read_matches(directory / "open_matches.parquet")
    validate_historical_matches(core, history)
    targets = history.set_index("match_id")[list(TARGET_COLUMNS)]
    load_seconds = perf_counter() - started
    runs = []
    feature_timings = {}
    for delay in (RESULT_DELAY, 2 * RESULT_DELAY):
        delay_hours = int(delay / pd.Timedelta(hours=1))
        feature_started = perf_counter()
        historical_features = previous_match_features(history, history, delay)
        feature_timings[delay_hours] = round(perf_counter() - feature_started, 3)
        for name, window in WINDOWS.items():
            evaluation_started = perf_counter()
            ids = training_ids(history, window.start, delay)
            run = {
                "window": name,
                "start_inclusive": window.start.isoformat(),
                "end_exclusive": window.end.isoformat(),
                "delay_hours": delay_hours,
                "train_matches": len(ids),
                "train_observed_by_target": targets.loc[ids].count().to_dict(),
            }
            runs.append(run)
            if name == "spring_2026":
                run["status"] = "spring data required"
                continue
            fixtures = validation_fixtures(core, window)
            run["validation_matches"] = len(fixtures)
            if name not in DEVELOPMENT_WINDOWS:
                run["status"] = "reserved holdout"
                continue
            models = fit_baseline(historical_features.loc[ids], targets)
            fixture_features = previous_match_features(fixtures, history, delay)
            predictions = predict_baseline(models, fixture_features)
            scores = score_predictions(fixtures, predictions)
            run["metrics"] = json.loads(scores.to_json(orient="index", double_precision=15))
            run["seconds"] = round(perf_counter() - evaluation_started, 3)

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = max_rss if platform.system() == "Darwin" else max_rss * 1024
    report = {
        "model": "PoissonRegressor",
        "model_params": BASELINE_MODEL_PARAMS,
        "features": "Goals and corners for and against from each team's latest available match",
        "random_seed": None,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "versions": {
            "numpy": np.__version__,
            **{name: version(name) for name in ("pandas", "pyarrow", "scipy", "scikit-learn")},
        },
        "thread_env": {
            name: os.getenv(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "load_seconds": round(load_seconds, 3),
        "historical_feature_seconds": feature_timings,
        "total_seconds": round(perf_counter() - started, 3),
        "process_peak_rss_mib": round(rss_bytes / 2**20, 1),
        "runs": runs,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
