import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from football_forecast.data import TARGET_COLUMNS
from football_forecast.form_model import CATBOOST_PARAMS
from football_forecast.form_variants import apply_sot_model, sot_coverage
from football_forecast.match_statistics import historical_stat_features
from football_forecast.pipeline import forecast_matches
from football_forecast.team_strength import fit_team_strength, predict_team_strength, strength_rows


def matches(size=84):
    index = np.arange(size)
    return pd.DataFrame({
        "match_id": index,
        "kickoff_utc": pd.date_range("2025-01-01", periods=size, freq="D", tz="UTC"),
        "home_team_id": np.where(index % 2, 1, 2),
        "away_team_id": np.where(index % 2, 2, 1),
        "league_id": 10,
        "extra_time": False,
        "sot_h": 2 + index % 4,
        "sot_a": 1 + index % 3,
        "home_goals_90": 1 + index % 4,
        "away_goals_90": index % 3,
        "home_corners_90": 3 + index % 5,
        "away_corners_90": 2 + index % 6,
    })


class ImprovementTests(unittest.TestCase):
    def test_sot_gate_demands_five_on_both_sides_and_switches_only_covered_rows(self):
        statistics = pd.DataFrame({
            "home_sot_for_n_15": [4, 5, 5, 6, np.nan],
            "away_sot_for_n_15": [5, 4, 5, 6, 8],
        }, index=[11, 12, 13, 14, 15])
        self.assertEqual(sot_coverage(statistics).tolist(), [False, False, True, True, False])
        form = pd.DataFrame({"form": 1.0}, index=statistics.index)
        expected = pd.DataFrame(1.0, index=form.index, columns=["home_goals", "away_goals"])
        cutoff = pd.Timestamp("2025-04-01", tz="UTC")
        alternate = pd.DataFrame(2.0, index=[13, 14], columns=expected.columns)
        with patch("football_forecast.form_variants.fit_form_models") as train, patch(
            "football_forecast.form_variants.predict_form", return_value=alternate
        ) as predict:
            result = apply_sot_model(form, form, form, expected, statistics, statistics, cutoff)
            train.assert_called_once()
            self.assertEqual(predict.call_args.args[1].index.tolist(), [13, 14])
            self.assertEqual(result["home_goals"].tolist(), [1., 1., 2., 2., 1.])
        no_stats = statistics.iloc[[0, 1, 4]]
        with patch("football_forecast.form_variants.fit_form_models") as train:
            self.assertIs(apply_sot_model(form, form, form.loc[no_stats.index], expected,
                                          statistics, no_stats, cutoff), expected)
            train.assert_not_called()

    def test_sot_excludes_overtime_unknown_flags_and_unavailable_games(self):
        history = matches(10)
        fixture = history.tail(1)
        history["extra_time"] = history["extra_time"].astype("boolean")
        history.loc[0, "extra_time"] = True
        history.loc[1, "extra_time"] = pd.NA
        history.loc[[2, 4], "sot_a"] = np.nan
        calculated = historical_stat_features(fixture, history, ("sot",))
        self.assertEqual(calculated["home_sot_for_n_15"].iloc[0], 4)
        self.assertEqual(calculated["away_sot_for_n_15"].iloc[0], 6)
        self.assertFalse(sot_coverage(calculated).iloc[0])
        self.assertFalse(sot_coverage(historical_stat_features(fixture, history.iloc[:0], ("sot",))).iloc[0])
        absent = history.drop(columns=["sot_h", "sot_a", "extra_time"])
        self.assertFalse(sot_coverage(historical_stat_features(fixture, absent, ("sot",))).iloc[0])

    def test_team_strength_unknown_levels_side_swap_and_frozen_parameters(self):
        history = matches()
        cutoff = history.loc[76, "kickoff_utc"]
        model = fit_team_strength(history, cutoff)
        changed = history.copy()
        changed.loc[75:, list(TARGET_COLUMNS[:2])] = 100
        comparison = fit_team_strength(changed, cutoff)
        np.testing.assert_array_equal(model[-1].coef_, comparison[-1].coef_)
        self.assertEqual(model[-1].intercept_, comparison[-1].intercept_)

        fixture = history.loc[[76]].assign(home_team_id=1, away_team_id=2)
        swapped = fixture.assign(home_team_id=2, away_team_id=1)
        self.assertEqual(strength_rows(swapped)[["team_id", "opponent_id"]].values.tolist(), [[2, 1], [1, 2]])
        direct = predict_team_strength(model, fixture).iloc[0]
        reverse = predict_team_strength(model, swapped).iloc[0]
        self.assertAlmostEqual(direct["home_goals"] / reverse["away_goals"],
                               reverse["home_goals"] / direct["away_goals"])
        unseen = fixture.assign(home_team_id=100, away_team_id=200, league_id=999)
        unknown = predict_team_strength(model, unseen).iloc[0]
        self.assertAlmostEqual(unknown["away_goals"], np.exp(model[-1].intercept_))
        self.assertAlmostEqual(unknown["home_goals"], np.exp(model[-1].intercept_ + model[-1].coef_[-1]))

    def test_improved_prefix_invariant_to_future_goals_shots_and_input_order(self):
        data = matches()
        train, window = data.iloc[:74], data.iloc[74:]
        cutoff = window["kickoff_utc"].iloc[0]
        core_ids = pd.Index(train["match_id"])
        prefix = window.iloc[:4]
        changed = window.copy()
        changed.loc[77:, [*TARGET_COLUMNS, "sot_h", "sot_a"]] = 1000
        with (
            patch.dict(CATBOOST_PARAMS, {"iterations": 4, "thread_count": 1}),
            patch("football_forecast.pipeline.GOAL_VARIANT", "venue_sot"),
            patch("football_forecast.pipeline.CORNER_VARIANT", "venue"),
        ):
            expected, _ = forecast_matches(train, prefix, prefix, cutoff, family="improved", core_ids=core_ids)
            shuffled, _ = forecast_matches(
                train.sample(frac=1, random_state=1), window.sample(frac=1, random_state=2),
                changed.sample(frac=1, random_state=3), cutoff, family="improved", core_ids=core_ids,
            )
        np.testing.assert_allclose(expected, shuffled.loc[expected.index], rtol=0, atol=1e-10)
