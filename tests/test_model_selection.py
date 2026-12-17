import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from football_forecast.data import PREDICTION_COLUMNS, TARGET_COLUMNS
from football_forecast.evaluation import score_predictions
from football_forecast.pipeline import forecast_matches
from football_forecast.select_models import match_losses, paired_weeks


class ModelSelectionTests(unittest.TestCase):
    def test_selected_pipeline_uses_open_only_for_the_corner_component(self):
        history = pd.DataFrame({
            "match_id": [20, 21, 22],
            "kickoff_utc": pd.date_range("2025-01-01", periods=3, freq="2D", tz="UTC"),
        })
        fixtures = history.iloc[[-1]]
        cutoff = fixtures["kickoff_utc"].iloc[0]

        def features(requests, *_args, **_kwargs):
            return pd.DataFrame({"form": 0.0}, index=pd.Index(requests["match_id"]))

        def fit(inputs, _matches, _cutoff, family="poisson", target_columns=TARGET_COLUMNS, **_kwargs):
            expected_ids = [20] if family == "poisson" else [20, 21]
            self.assertEqual(inputs.index.tolist(), expected_ids)
            self.assertEqual(target_columns, TARGET_COLUMNS if family == "poisson" else TARGET_COLUMNS[2:])
            return family

        def predict(family, inputs):
            if family == "poisson":
                return pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=inputs.index, columns=PREDICTION_COLUMNS)
            return pd.DataFrame([[7.0, 8.0]], index=inputs.index, columns=PREDICTION_COLUMNS[2:])

        with (
            patch("football_forecast.pipeline.team_form_features", side_effect=features),
            patch("football_forecast.pipeline.fit_form_models", side_effect=fit),
            patch("football_forecast.pipeline.predict_form", side_effect=predict),
        ):
            prediction, _ = forecast_matches(
                history, fixtures, fixtures, cutoff, family="selected", core_ids=pd.Index([20])
            )
        self.assertEqual(prediction.loc[22].tolist(), [1.0, 2.0, 5.0, 6.0])

    def test_match_losses_and_bootstrap_respect_missing_targets_and_pairing(self):
        fixtures = pd.DataFrame({
            "match_id": [10, 11, 12, 13],
            "kickoff_utc": pd.date_range("2025-01-01", periods=4, freq="7D", tz="UTC"),
            "home_goals_90": [0.0, 1.0, 1.0, np.nan],
            "away_goals_90": [1.0, 0.0, 1.0, 1.0],
            "home_corners_90": [1.0, 1.0, 1.0, 1.0],
            "away_corners_90": [1.0, 1.0, 1.0, 1.0],
        })
        predictions = fixtures.set_index("match_id")[list(TARGET_COLUMNS)].fillna(1) + 1
        predictions.columns = PREDICTION_COLUMNS
        losses = match_losses(fixtures, predictions)
        score = score_predictions(fixtures, predictions)
        self.assertAlmostEqual(losses["home_goals_deviance"].mean(), score.loc["home_goals", "poisson_deviance"])
        self.assertAlmostEqual(losses["total_goals_mae"].mean(), score.loc["total_goals", "mae"])
        shifted = predictions.assign(home_goals=predictions["home_goals"] + 1)
        result = paired_weeks(fixtures, predictions, shifted)
        self.assertEqual(result["weeks"], 4)
        self.assertEqual(result["metrics"]["total_goals_mae"], {"delta": 1.0, "interval95": [1.0, 1.0]})
