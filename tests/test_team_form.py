import unittest

import pandas as pd

from football_forecast.data import MATCH_COLUMNS, TARGET_COLUMNS, validate_historical_matches
from football_forecast.team_form import team_form_features


class TeamFormTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            [
                (1, "2025-01-05", 10, 20, 7, 0, 1, None, None),
                (2, "2025-01-06", 10, 30, 7, 2, 0, 0, 3),
                (3, "2025-01-12", 40, 10, 7, 3, 4, 6, 8),
                (4, "2025-01-12", 10, 50, 7, 6, 0, None, None),
                (5, "2025-01-19", 10, 60, 7, 99, 99, 99, 99),
                (6, "2025-01-20", 10, 70, 8, 99, 99, 99, 99),
                (7, "2025-01-21", 10, 80, 8, 99, 99, 99, 99),
            ],
            columns=(*MATCH_COLUMNS, "league_id", *TARGET_COLUMNS),
        )
        self.history["kickoff_utc"] = pd.to_datetime(self.history["kickoff_utc"], utc=True)
        self.fixtures = self.history.loc[self.history["match_id"].isin([4, 6])].copy()
        self.fixtures["season_id"] = [1, 2]

    def test_feature_counts_venue_and_new_league_fallback(self):
        features = team_form_features(self.fixtures, self.history)
        current = features.loc[6]
        self.assertEqual(list(features.index), [4, 6])
        self.assertEqual(current["home_goals_for_n_5"], 4)
        self.assertEqual(current["home_goals_for_mean_5"], 3)
        self.assertEqual(current["home_corners_for_n_15"], 2)
        self.assertEqual(current["home_corners_for_mean_15"], 4)
        self.assertEqual(current["home_venue_corners_for_n_5"], 1)
        self.assertEqual(current["home_venue_corners_for_mean_5"], 0)
        self.assertEqual(current["home_days_since_last_match"], 8)
        self.assertEqual(current["home_matches_last_14_days"], 3)
        self.assertEqual(current["away_goals_for_n_5"], 0)
        self.assertEqual(current["away_goals_for_smoothed_5"], 1.25)
        self.assertAlmostEqual(current["home_goals_for_smoothed_5"], (12 + 5 * 2.75) / 9)

    def test_full_history_order_and_unavailable_outcomes_do_not_change_features(self):
        expected = team_form_features(self.fixtures, self.history)
        shuffled = self.history.iloc[[6, 5, 4, 3, 2, 1, 0]].copy()
        shuffled.loc[shuffled["match_id"].ge(5), list(TARGET_COLUMNS)] = 1000
        pd.testing.assert_frame_equal(
            expected, team_form_features(self.fixtures, shuffled)
        )
        pd.testing.assert_frame_equal(
            expected, team_form_features(self.fixtures, self.history.iloc[:4])
        )
        self.assertEqual(expected.loc[4, "home_goals_for_mean_5"], 1)

    def test_venue_features_are_optional_and_empty_history_stays_missing(self):
        full = team_form_features(self.fixtures, self.history)
        base = team_form_features(self.fixtures, self.history, include_venue=False)
        pd.testing.assert_frame_equal(base, full[base.columns])

        cold = team_form_features(self.fixtures, self.history.iloc[:0])
        self.assertEqual(cold.loc[6, "home_goals_for_n_15"], 0)
        self.assertTrue(pd.isna(cold.loc[6, "home_goals_for_smoothed_15"]))

    def test_windows_count_matches_and_keep_per_target_observation_counts(self):
        history = pd.DataFrame({
            "match_id": range(17),
            "kickoff_utc": pd.date_range("2025-01-01", periods=17, tz="UTC"),
            "home_team_id": 10,
            "away_team_id": 20,
            "league_id": 7,
            "home_goals_90": range(17),
            "home_corners_90": 0.0,
        })
        history.loc[16, "home_corners_90"] = float("nan")
        query = history.iloc[[-1]].assign(
            match_id=99, kickoff_utc=pd.Timestamp("2025-01-19", tz="UTC")
        )
        form = team_form_features(query, history).loc[99]
        self.assertEqual(form["home_goals_for_mean_5"], 14)
        self.assertEqual(form["home_goals_for_mean_15"], 9)
        self.assertEqual(form["home_corners_for_n_5"], 4)
        self.assertEqual(form["home_corners_for_n_15"], 14)

    def test_historical_core_must_match_history_by_id(self):
        core = self.history.iloc[[4, 1]].copy()
        validate_historical_matches(core, self.history)
        core.loc[core["match_id"].eq(2), "home_goals_90"] = 44
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_historical_matches(core, self.history)
