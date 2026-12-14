import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from football_forecast.data import TARGET_COLUMNS
from football_forecast.form_model import CATBOOST_PARAMS, fit_form_models, predict_form


class FormModelTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2025-01-01", periods=80, tz="UTC")
        self.matches = pd.DataFrame({"kickoff_utc": dates})
        for offset, target in enumerate(TARGET_COLUMNS):
            self.matches[target] = (np.arange(len(dates)) + offset) % 5
        self.features = pd.DataFrame({"form": np.arange(len(dates)), "missing": np.nan})
        self.cutoff = dates[-9]

    def test_training_excludes_results_unavailable_at_cutoff(self):
        models = fit_form_models(self.features, self.matches, self.cutoff)
        updated = self.matches.copy()
        updated.loc[
            updated["kickoff_utc"] >= self.cutoff - pd.Timedelta(days=1), list(TARGET_COLUMNS)
        ] = 100
        comparison = fit_form_models(self.features, updated, self.cutoff)
        pd.testing.assert_frame_equal(
            predict_form(models, self.features.tail()),
            predict_form(comparison, self.features.tail()),
        )

    def test_catboost_predictions_are_expected_counts(self):
        with patch.dict(CATBOOST_PARAMS, {"iterations": 4, "thread_count": 1}):
            models = fit_form_models(self.features, self.matches, self.cutoff, family="catboost")
        target = TARGET_COLUMNS[0]
        inputs = self.features.tail()
        raw = models[target].estimator.predict(inputs, prediction_type="RawFormulaVal")
        predicted = predict_form(models, inputs)["home_goals"]
        np.testing.assert_allclose(predicted, np.exp(raw))
        self.assertTrue(predicted.gt(0).all())

    def test_catboost_uses_the_last_available_window_when_history_has_a_gap(self):
        gap_cutoff = self.matches["kickoff_utc"].max() + pd.Timedelta(days=60)
        with patch.dict(CATBOOST_PARAMS, {"iterations": 4, "thread_count": 1}):
            models = fit_form_models(
                self.features, self.matches, gap_cutoff,
                family="catboost", target_columns=TARGET_COLUMNS[2:],
            )
        self.assertEqual(list(predict_form(models, self.features.tail())), [
            "home_corners", "away_corners"
        ])
