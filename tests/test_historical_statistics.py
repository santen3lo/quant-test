import tempfile
import unittest
from pathlib import Path

import pandas as pd

from football_forecast.compare_feed1 import candidate_codes
from football_forecast.feed1 import clock_checked_counts, read_event_counts
from football_forecast.match_statistics import historical_stat_features


class HistoricalStatisticsTests(unittest.TestCase):
    def test_feed_candidates_are_ranked_within_each_side(self):
        discovery = pd.DataFrame({
            "side": ["away"] * 4 + ["home"] * 4,
            "code": ["a", "b", "c", "d"] * 2,
            "mae_positive": [1, 2, 3, 4, 8, 7, 6, 5],
            "mae": [0.1] * 8,
        })
        top = candidate_codes(discovery).groupby("side")["code"].agg(list)
        self.assertEqual(top["away"], ["a", "b", "c"])
        self.assertEqual(top["home"], ["d", "c", "b"])

    def test_features_use_only_available_regular_time_statistics(self):
        history = pd.DataFrame({
            "match_id": [1, 2, 3, 4, 5],
            "kickoff_utc": pd.date_range("2025-01-01", periods=5, tz="UTC"),
            "home_team_id": [10, 10, 20, 10, 10],
            "away_team_id": [20, 20, 10, 20, 20],
            "home_goals_90": [0, 0, 0, 0, 0],
            "extra_time": [False, True, False, None, False],
            "shots_h": [0, 80, 5, 90, 99],
            "shots_a": [1, 80, 4, 90, 99],
        })
        fixtures = history.iloc[[-1]].assign(kickoff_utc=pd.Timestamp("2025-01-06", tz="UTC"))
        features = historical_stat_features(fixtures, history, ("shots",)).loc[5]
        self.assertEqual(features["home_shots_for_n_5"], 2)
        self.assertEqual(features["home_shots_for_mean_5"], 2)
        self.assertEqual(features["home_shots_against_mean_5"], 3)
        changed = history.copy()
        changed.loc[changed["match_id"].isin([4, 5]), "shots_h"] = 1000
        pd.testing.assert_series_equal(
            features, historical_stat_features(fixtures, changed, ("shots",)).loc[5]
        )

    def test_feed_aggregates_across_row_groups_and_rejects_late_clock(self):
        kickoff = pd.Timestamp("2025-01-01 10:00", tz="UTC")
        rows = pd.DataFrame({
            "match_id": [1, 2, 1, 1, 2],
            "side": ["home", "home", "home", "away", "away"],
            "event": ["event155", "event155", "event155", "event64", "event64"],
            "event_time": [kickoff + pd.Timedelta(minutes=40)] * 5,
            "clock_time": [kickoff + pd.Timedelta(minutes=40)] * 5,
        })
        rows.loc[1, "clock_time"] = kickoff + pd.Timedelta(days=1)
        matches = pd.DataFrame({
            "match_id": [1, 2], "kickoff_utc": kickoff, "extra_time": False,
        })
        with tempfile.TemporaryDirectory() as working_dir:
            feed = Path(working_dir) / "feed.parquet"
            rows.to_parquet(feed, row_group_size=1)
            counts, covered = read_event_counts(feed, pd.Index([1, 2]))
        self.assertEqual(counts.loc[(1, "home", "event155"), "count"], 2)
        features, audit = clock_checked_counts(counts, covered, matches)
        self.assertEqual(features.loc[1, "feed1_goal_h"], 2)
        self.assertEqual(features.loc[1, "feed1_goal_a"], 0)
        self.assertTrue(pd.isna(features.loc[2, "feed1_goal_h"]))
        self.assertTrue(pd.isna(features.loc[2, "feed1_goal_a"]))
        self.assertEqual(audit["feed1_goal"]["clock_at_or_after_24_hours"]["clock_time"], 1)
