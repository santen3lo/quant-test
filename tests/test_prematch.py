import tempfile
import unittest
from pathlib import Path

import pandas as pd

from football_forecast.data import MATCH_COLUMNS, PREDICTION_COLUMNS, write_predictions
from football_forecast.features import previous_match_features


class PrematchTests(unittest.TestCase):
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
