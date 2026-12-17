"""Rehearse submission from a clean working directory with archived, shifted fixtures."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from football_forecast.data import PREDICTION_COLUMNS, TARGET_COLUMNS, historical_directory, read_matches
from football_forecast.features import outcome_availability
from football_forecast.team_form import team_form_features


SOURCE_START = pd.Timestamp("2025-12-01", tz="UTC")
SPRING_START = pd.Timestamp("2026-03-01", tz="UTC")
PREFIX_END = pd.Timestamp("2026-05-01", tz="UTC")
SHIFT = SPRING_START - SOURCE_START
MATCH_TABLES = ("core_matches", "open_matches")
OUTPUT = "predictions_spring.parquet"


def save_match_tables(directory, frames):
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_parquet(directory / f"{name}.parquet", index=False)


def partition_feeds(source, destination, history_ids, spring_ids):
    started = time.perf_counter()
    partitions = {
        destination / "data": pa.array(history_ids, type=pa.int64()),
        destination / "data/spring": pa.array(spring_ids, type=pa.int64()),
    }
    counts = {}
    for path in sorted(source.glob("feed*_events.parquet")):
        file = pq.ParquetFile(path)
        schema = file.schema_arrow
        feed_counts = {str(folder.relative_to(destination)): 0 for folder in partitions}
        with ExitStack() as stack:
            writers = {
                folder: stack.enter_context(pq.ParquetWriter(folder / path.name, schema, compression="zstd"))
                for folder in partitions
            }
            for batch in file.iter_batches(batch_size=500_000):
                for folder, ids in partitions.items():
                    subset = batch.filter(pc.is_in(batch["match_id"], value_set=ids))
                    if not subset.num_rows:
                        continue
                    table = pa.Table.from_batches([subset], schema=schema)
                    for name in ("event_time", "clock_time"):
                        index = schema.get_field_index(name)
                        offset = pa.scalar(SHIFT.to_pytimedelta(), type=pa.duration(schema.field(index).type.unit))
                        table = table.set_column(index, schema.field(index), pc.add(table[name], offset))
                    writers[folder].write_table(table)
                    feed_counts[str(folder.relative_to(destination))] += table.num_rows
        expected = file.metadata.num_rows
        if sum(feed_counts.values()) != expected:
            raise AssertionError(f"Unmatched rows in {path.name}")
        counts[path.name] = feed_counts
    return {"partitions": counts, "seconds": round(time.perf_counter() - started, 2)}


def run_notebook(directory):
    source = directory / "take_home.ipynb"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    command = [
        str(Path(sys.executable).parent / "jupyter-execute"),
        source.name, "--timeout=3600", "--output=take_home.executed.ipynb",
    ]
    started = time.perf_counter()
    peak = 0
    environment = os.environ.copy()
    environment.pop("FORECAST_MODEL", None)
    with (directory / "notebook.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT
        )
        family = psutil.Process(process.pid)
        while process.poll() is None:
            rss = 0
            try:
                members = [family, *family.children(recursive=True)]
            except psutil.NoSuchProcess:
                members = []
            for member in members:
                try:
                    rss += member.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, rss)
            time.sleep(0.1)
    if process.returncode:
        raise RuntimeError((directory / "notebook.log").read_text())
    assert (directory / "take_home.executed.ipynb").is_file()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    return {
        "seconds": round(time.perf_counter() - started, 2),
        "peak_tree_rss_mib": round(peak / 2**20, 1),
        "notebook_source_sha256": source_hash,
    }


def checked_output(directory, expected_ids):
    path = directory / OUTPUT
    frame = pd.read_parquet(path)
    expected_columns = ["match_id", *PREDICTION_COLUMNS]
    assert list(frame.columns) == expected_columns == pq.ParquetFile(path).schema_arrow.names
    assert isinstance(frame.index, pd.RangeIndex)
    assert frame["match_id"].is_unique and frame["match_id"].tolist() == expected_ids.tolist()
    values = frame[list(PREDICTION_COLUMNS)].to_numpy()
    assert np.isfinite(values).all() and (values > 0).all()
    assert (values % 1 != 0).any(axis=0).all()
    return frame.set_index("match_id")


def check_sides(fixtures, combined, predictions):
    start_order = fixtures.sort_values("kickoff_utc")
    selected = start_order.iloc[[0, len(start_order) // 2, -1]]
    form = team_form_features(selected, combined, include_venue=False)
    played = combined.dropna(subset=list(TARGET_COLUMNS), how="all")
    available_at = outcome_availability(played)
    checks = []
    for row in selected.itertuples(index=False):
        result = {"match_id": int(row.match_id), "kickoff_utc": row.kickoff_utc.isoformat()}
        for side in ("home", "away"):
            team_id = getattr(row, f"{side}_team_id")
            belongs_to_team = played["home_team_id"].eq(team_id) | played["away_team_id"].eq(team_id)
            prior = played.loc[belongs_to_team & available_at.lt(row.kickoff_utc)]
            recent = prior.sort_values(["kickoff_utc", "match_id"]).tail(5)
            goals_mean = recent["home_goals_90"].where(
                recent["home_team_id"].eq(team_id), recent["away_goals_90"]
            ).mean()
            np.testing.assert_allclose(
                form.at[row.match_id, f"{side}_goals_for_mean_5"], goals_mean
            )
            result[side] = {
                "team_id": int(team_id),
                "recent_match_ids": recent["match_id"].tolist(),
                "goals_for_mean_5": None if pd.isna(goals_mean) else float(goals_mean),
                "predictions": predictions.loc[row.match_id, [f"{side}_goals", f"{side}_corners"]].to_dict(),
            }
        checks.append(result)
    return checks


def rehearse(work, source, submission=ROOT, *, repeat=False):
    original = {name: read_matches(source / f"{name}.parquet") for name in MATCH_TABLES}
    history = {name: frame.loc[frame["kickoff_utc"].lt(SOURCE_START)].assign(
        kickoff_utc=lambda rows: rows["kickoff_utc"] + SHIFT) for name, frame in original.items()}
    spring = {name: frame.loc[frame["kickoff_utc"].ge(SOURCE_START)].assign(
        kickoff_utc=lambda rows: rows["kickoff_utc"] + SHIFT) for name, frame in original.items()}
    unseen = spring["core_matches"].iloc[[-1]].copy()
    new_id = int(original["open_matches"]["match_id"].max()) + 1
    max_team_id = max(int(original["open_matches"][f"{side}_team_id"].max()) for side in ("home", "away"))
    unseen["match_id"] = new_id
    unseen["home_team_id"] = max_team_id + 1
    unseen["away_team_id"] = max_team_id + 2
    spring["core_matches"] = pd.concat([spring["core_matches"], unseen], ignore_index=True).drop(columns=list(TARGET_COLUMNS))
    prefix = {name: frame.loc[frame["kickoff_utc"].lt(PREFIX_END)] for name, frame in spring.items()}
    assert len(prefix["core_matches"]) < len(spring["core_matches"])
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpu": psutil.cpu_count(),
        "physical_cpu": psutil.cpu_count(logical=False),
        "physical_ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "thread_env": {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "runs": {},
    }
    scenarios = (("full", spring), ("repeat", spring)) if repeat else (
        ("full", spring), ("prefix", prefix), ("history_only", None)
    )
    for name, inputs in scenarios:
        directory = work / name
        directory.mkdir()
        shutil.copy2(submission / "take_home.ipynb", directory)
        shutil.copytree(submission / "football_forecast", directory / "football_forecast",
                        ignore=shutil.ignore_patterns("__pycache__"))
        if name == "repeat":
            shutil.copytree(work / "full" / "data", directory / "data", copy_function=os.link)
        else:
            save_match_tables(directory / "data", history)
            if inputs is not None:
                save_match_tables(directory / "data/spring", inputs)
        if name == "full" and not repeat:
            report["feed_preparation"] = partition_feeds(
                source, directory, history["open_matches"]["match_id"], spring["open_matches"]["match_id"]
            )
        print(f"Running {name}", file=sys.stderr, flush=True)
        report["runs"][name] = run_notebook(directory)
        if inputs is None:
            assert not (directory / OUTPUT).exists()
        else:
            checked = checked_output(directory, inputs["core_matches"]["match_id"])
            report["runs"][name]["rows"] = len(checked)
    full = checked_output(work / "full", spring["core_matches"]["match_id"])
    if repeat:
        repeated = checked_output(work / "repeat", spring["core_matches"]["match_id"])
        pd.testing.assert_frame_equal(full, repeated, check_exact=True)
        report["exact_forecast_match"] = True
        report["parquet_sha256"] = {
            name: hashlib.sha256((work / name / OUTPUT).read_bytes()).hexdigest()
            for name in ("full", "repeat")
        }
        assert report["parquet_sha256"]["full"] == report["parquet_sha256"]["repeat"]
        return report
    prefix_output = checked_output(work / "prefix", prefix["core_matches"]["match_id"])
    common = full.loc[prefix_output.index]
    np.testing.assert_allclose(common, prefix_output, rtol=0, atol=1e-12)
    report["prefix_max_abs_difference"] = float((common - prefix_output).abs().to_numpy().max())
    report["unseen_match_id"] = new_id
    combined = pd.concat([history["open_matches"], spring["open_matches"]])
    real_fixtures = spring["core_matches"].loc[spring["core_matches"]["match_id"].ne(new_id)]
    report["side_checks"] = check_sides(real_fixtures, combined, full)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--submission-dir", type=Path, default=ROOT)
    parser.add_argument("--repeat", action="store_true", help="Compare two clean runs with identical match tables")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="quant-rehearsal-") as directory:
        report = rehearse(
            Path(directory), historical_directory(args.data_dir), args.submission_dir, repeat=args.repeat,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
