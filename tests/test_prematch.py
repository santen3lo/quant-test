import tempfile
import unittest
from pathlib import Path

import pandas as pd

from football_forecast.data import (
    MATCH_COLUMNS, PREDICTION_COLUMNS, TARGET_COLUMNS, read_matches, write_predictions,
)
from football_forecast.evaluation import score_predictions
from football_forecast.features import previous_match_features
from football_forecast.validation import WINDOWS, training_ids, validation_fixtures


class PrematchTests(unittest.TestCase):
    def test_invalid_result_delay_rejected_for_training_and_features(self):
        cutoff = WINDOWS["december_2025"].start
        history = pd.DataFrame([(1, cutoff, 10, 20)], columns=MATCH_COLUMNS)
        for delay in (pd.Timedelta(seconds=-1), pd.NaT):
            with self.subTest(delay=delay):
                with self.assertRaisesRegex(ValueError, "delay"):
                    training_ids(history, cutoff, delay)
                with self.assertRaisesRegex(ValueError, "delay"):
                    previous_match_features(history, history, delay)

    def test_unparseable_kickoff_cannot_become_missing_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matches.parquet"
            pd.DataFrame([(1, "NaT", 10, 20)], columns=MATCH_COLUMNS).to_parquet(path)
            with self.assertRaisesRegex(ValueError, "kickoff"):
                read_matches(path)

    def test_scoring_and_export_validate_even_unobserved_fixtures(self):
        fixtures = pd.DataFrame([[1, 0, 1, None, None]], columns=["match_id", *TARGET_COLUMNS])
        forecasts = pd.DataFrame(1.0, index=[1], columns=PREDICTION_COLUMNS)
        scores = score_predictions(fixtures, forecasts)
        self.assertEqual(scores.loc["total_corners", "matches"], 0)
        self.assertEqual(scores.loc["total_goals", "mae"], 1.0)
        self.assertEqual(scores.loc["home_goals", "poisson_deviance"], 2.0)
        invalid = [forecasts.assign(home_corners=value)
                   for value in (float("nan"), float("inf"), -1.0, 0.0)]
        invalid.extend([forecasts.iloc[:, :3], pd.concat([forecasts, forecasts], axis=1)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.parquet"
            for frame in invalid:
                with self.assertRaises(ValueError):
                    score_predictions(fixtures, frame)
                with self.assertRaises(ValueError):
                    write_predictions(path, fixtures, frame)
            self.assertFalse(path.exists())

    def test_features_use_only_strictly_available_results(self):
        history = pd.DataFrame(
            [
                (1, "2025-01-01 10:00", 10, 20, 2),
                (2, "2025-01-02 10:00", 10, 30, 99),
                (3, "2025-01-05 10:00", 10, 40, 100),
            ],
            columns=(*MATCH_COLUMNS, "home_goals_90"),
        )
        history["kickoff_utc"] = pd.to_datetime(history["kickoff_utc"], utc=True)
        fixtures = pd.DataFrame(
            [
                (12, "2025-01-02 10:01", 50, 10),
                (11, "2025-01-02 10:00", 10, 60),
                (13, "2025-01-03 10:01", 10, 60),
            ],
            columns=MATCH_COLUMNS,
        )
        fixtures["kickoff_utc"] = pd.to_datetime(fixtures["kickoff_utc"], utc=True)
        result = previous_match_features(fixtures, history)

        self.assertEqual(list(result.index), [12, 11, 13])
        self.assertEqual(result.loc[12, "away_goals_for"], 2)
        self.assertTrue(pd.isna(result.loc[11, "home_goals_for"]))
        self.assertEqual(result.loc[13, "home_goals_for"], 99)
        pd.testing.assert_frame_equal(
            result, previous_match_features(fixtures, history.iloc[:-1])
        )
        delayed = previous_match_features(fixtures, history, pd.Timedelta(hours=48))
        self.assertEqual(delayed.loc[13, "home_goals_for"], 2)

    def test_validation_training_cutoff_and_fixture_boundaries(self):
        window = WINDOWS["december_2025"]
        matches = pd.DataFrame({
            "match_id": [1, 2, 3, 4, 5],
            "kickoff_utc": [
                window.start - pd.Timedelta(hours=48, minutes=1),
                window.start - pd.Timedelta(hours=24),
                window.start,
                window.end - pd.Timedelta(minutes=1),
                window.end,
            ],
        })
        self.assertEqual(training_ids(matches, window.start).tolist(), [1])
        self.assertEqual(validation_fixtures(matches, window)["match_id"].tolist(), [3, 4])

    def test_export_checks_coverage_and_preserves_fixture_order(self):
        fixtures = pd.DataFrame({"match_id": [20, 10]})
        predictions = pd.DataFrame(1.0, index=[10, 20], columns=PREDICTION_COLUMNS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.parquet"
            with self.assertRaises(ValueError):
                write_predictions(path, fixtures, predictions.iloc[:1])
            self.assertFalse(path.exists())
            write_predictions(path, fixtures, predictions)
            output = pd.read_parquet(path)

        self.assertEqual(list(output.columns), ["match_id", *PREDICTION_COLUMNS])
        self.assertEqual(output["match_id"].tolist(), [20, 10])
