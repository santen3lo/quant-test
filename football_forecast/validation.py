from dataclasses import dataclass

import pandas as pd

from .features import RESULT_DELAY, outcome_availability


@dataclass(frozen=True)
class ValidationWindow:
    start: pd.Timestamp
    end: pd.Timestamp


WINDOWS = {
    name: ValidationWindow(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))
    for name, start, end in (
        ("spring_2025", "2025-03-01", "2025-06-01"),
        ("summer_2025", "2025-06-01", "2025-09-01"),
        ("autumn_2025", "2025-09-01", "2025-12-01"),
        ("december_2025", "2025-12-01", "2026-01-01"),
        ("holdout_2026", "2026-01-01", "2026-03-01"),
        ("spring_2026", "2026-03-01", "2026-06-01"),
    )
}
DEVELOPMENT_WINDOWS = ("spring_2025", "autumn_2025", "december_2025")
IMPROVEMENT_WINDOWS = ("spring_2025", "summer_2025", "autumn_2025")


def training_ids(
    history: pd.DataFrame, cutoff: pd.Timestamp, result_delay: pd.Timedelta = RESULT_DELAY
) -> pd.Index:
    """Возвращаем индексы записей outcome_availability(history, result_delay) < cutoff"""
    available = outcome_availability(history, result_delay) < cutoff
    return pd.Index(history.loc[available, "match_id"])


def validation_fixtures(core: pd.DataFrame, window: ValidationWindow) -> pd.DataFrame:
    """Возвращаем индексы записей которые внутри окна"""
    kickoff = core["kickoff_utc"]
    return core.loc[(kickoff >= window.start) & (kickoff < window.end)]
