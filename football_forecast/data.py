from pathlib import Path

import numpy as np
import pandas as pd


MATCH_COLUMNS = ("match_id", "kickoff_utc", "home_team_id", "away_team_id")
TARGET_COLUMNS = (
    "home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"
)
PREDICTION_COLUMNS = tuple(column.removesuffix("_90") for column in TARGET_COLUMNS)


def historical_directory(data_dir: Path) -> Path:
    if (data_dir / "open_matches.parquet").exists() or (
        data_dir / "core_matches.parquet"
    ).exists():
        return data_dir
    return data_dir / "take_home_v7" / "data"


def read_matches(path: Path) -> pd.DataFrame:
    """Читаем parquet по указанному пути, проверяем уникальность id, проверяем,
        что есть все колнки, преобразуем формат времени и возврашаем pd с матчами"""
    matches = pd.read_parquet(path)
    missing = set(MATCH_COLUMNS) - set(matches.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if matches[list(MATCH_COLUMNS)].isna().any().any():
        raise ValueError(f"{path}: missing match ID, team ID or kickoff")
    if not matches["match_id"].is_unique:
        raise ValueError(f"{path}: duplicate match IDs")
    matches["kickoff_utc"] = pd.to_datetime(
        matches["kickoff_utc"], utc=True
    ).astype("datetime64[ns, UTC]")
    return matches


def validate_historical_matches(core: pd.DataFrame, history: pd.DataFrame) -> None:
    """Проверяем, что целевая таблица является подмножеством таблицы с историей матчей"""
    if not core["match_id"].is_unique or not history["match_id"].is_unique:
        raise ValueError("Historical match IDs must be unique")
    core_by_id = core.set_index("match_id")
    history_by_id = history.set_index("match_id")
    if not core_by_id.index.isin(history_by_id.index).all():
        raise ValueError("Historical core matches must be present in open matches")
    common = core_by_id.columns.intersection(history_by_id.columns)
    try:
        pd.testing.assert_frame_equal(
            core_by_id[common], history_by_id.loc[core_by_id.index, common],
            check_dtype=False, check_exact=True,
        )
    except AssertionError as error:
        raise ValueError("Core and open matches disagree on shared fields") from error


def write_predictions(
    path: Path, fixtures: pd.DataFrame, predictions: pd.DataFrame
) -> None:
    """Проверяем что прогнозы соответствуют формату"""
    match_ids = pd.Index(fixtures["match_id"], name="match_id")
    if (
        not match_ids.is_unique
        or not predictions.index.is_unique
        or len(predictions) != len(match_ids)
        or not match_ids.isin(predictions.index).all()
    ):
        raise ValueError("Predictions must contain exactly one row per requested match")
    output = predictions.reindex(match_ids).loc[:, list(PREDICTION_COLUMNS)]
    values = output.to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Predictions must be finite and strictly positive")
    output.reset_index().to_parquet(path, index=False)
