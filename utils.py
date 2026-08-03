"""
Utility functions: data loading, caching, checkpoint management,
date splitting, logging setup, and timing helpers.
"""

import hashlib
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging(name: str = "nifty_research") -> logging.Logger:
    """Configure and return a logger with file + console handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, config.LOG_LEVEL))

    formatter = logging.Formatter(config.LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_file = config.LOGS_DIR / f"{name}.log"
    file_handler = logging.FileHandler(log_file, mode="a")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


logger = setup_logging()


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_data(timeframe: str = "5m") -> pd.DataFrame:
    """
    Load NIFTY CSV for given timeframe.
    Returns DataFrame with DatetimeIndex, columns: open, high, low, close, volume.
    """
    path = config.DATA_FILES[timeframe]
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    logger.info("Loading %s data from %s", timeframe, path)

    df = pd.read_csv(
        path,
        parse_dates=["date"],
        dtype={
            "open": np.float64,
            "high": np.float64,
            "low": np.float64,
            "close": np.float64,
            "volume": np.float64,
        },
    )

    df.columns = [c.lower().strip() for c in df.columns]

    if "date" in df.columns:
        df.rename(columns={"date": "datetime"}, inplace=True)

    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.set_index("datetime", inplace=True)
    df = df[~df.index.duplicated(keep="first")]

    logger.info(
        "Loaded %d bars | %s → %s",
        len(df),
        df.index[0].strftime("%Y-%m-%d"),
        df.index[-1].strftime("%Y-%m-%d"),
    )

    return df


# ── Date Splitting ────────────────────────────────────────────────────────────

def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train, validation, and test sets."""
    train = df.loc[config.TRAIN_START: config.TRAIN_END]
    val = df.loc[config.VALIDATION_START: config.VALIDATION_END]
    test = df.loc[config.TEST_START: config.TEST_END]

    logger.info(
        "Split → Train: %d bars | Val: %d bars | Test: %d bars",
        len(train),
        len(val),
        len(test),
    )

    return train, val, test


# ── OHLCV Arrays Extraction ──────────────────────────────────────────────────

def extract_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Extract contiguous float64 arrays from DataFrame for Numba consumption.
    Returns dict with keys: open, high, low, close, volume, timestamp, hour, minute, dayofweek.
    """
    arrays: dict[str, np.ndarray] = {
        "open": df["open"].values.astype(np.float64),
        "high": df["high"].values.astype(np.float64),
        "low": df["low"].values.astype(np.float64),
        "close": df["close"].values.astype(np.float64),
        "volume": df["volume"].values.astype(np.float64),
    }

    idx = df.index
    arrays["timestamp"] = idx.values.astype(np.int64)
    arrays["hour"] = idx.hour.values.astype(np.int32)
    arrays["minute"] = idx.minute.values.astype(np.int32)
    arrays["dayofweek"] = idx.dayofweek.values.astype(np.int32)

    return arrays


# ── Indicator Cache ───────────────────────────────────────────────────────────

def get_cache_path(timeframe: str, date_range: str) -> Path:
    """Return path for indicator cache file."""
    key = f"{timeframe}_{date_range}"
    hsh = hashlib.md5(key.encode()).hexdigest()[:12]
    return config.RESULTS_DIR / f"indicator_cache_{hsh}.pkl"


def save_indicator_cache(
    cache: dict[str, np.ndarray], timeframe: str, date_range: str
) -> None:
    """Persist precomputed indicator arrays to disk."""
    path = get_cache_path(timeframe, date_range)
    with open(path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Indicator cache saved → %s (%.1f MB)", path.name, path.stat().st_size / 1e6)


def load_indicator_cache(
    timeframe: str, date_range: str
) -> dict[str, np.ndarray] | None:
    """Load cached indicator arrays if available."""
    path = get_cache_path(timeframe, date_range)
    if not path.exists():
        return None
    logger.info("Loading indicator cache ← %s", path.name)
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Checkpoint Management ─────────────────────────────────────────────────────

def checkpoint_path(run_id: str) -> Path:
    """Return checkpoint file path for a given run ID."""
    return config.CHECKPOINT_DIR / f"checkpoint_{run_id}.pkl"


def save_checkpoint(
    run_id: str,
    results: list[dict[str, Any]],
    evaluated_keys: set[str],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save optimization checkpoint (results + evaluated param keys)."""
    path = checkpoint_path(run_id)
    payload = {
        "results": results,
        "evaluated_keys": evaluated_keys,
        "metadata": metadata or {},
        "timestamp": time.time(),
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(
        "Checkpoint saved → %s | %d results",
        path.name,
        len(results),
    )


def load_checkpoint(
    run_id: str,
) -> tuple[list[dict[str, Any]], set[str], dict[str, Any]] | None:
    """Load checkpoint if exists. Returns (results, evaluated_keys, metadata) or None."""
    path = checkpoint_path(run_id)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        payload = pickle.load(f)
    logger.info(
        "Checkpoint loaded ← %s | %d results",
        path.name,
        len(payload["results"]),
    )
    return (
        payload["results"],
        payload["evaluated_keys"],
        payload["metadata"],
    )


# ── Parameter Key Hashing ────────────────────────────────────────────────────

def param_key(params: dict[str, Any]) -> str:
    """Generate a deterministic string key for a parameter combination."""
    sorted_items = sorted(params.items())
    raw = json.dumps(sorted_items, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()


# ── Results I/O ───────────────────────────────────────────────────────────────

def save_results_csv(
    results: list[dict[str, Any]],
    filename: str = "optimization_results.csv",
) -> Path:
    """Save optimization results to CSV."""
    path = config.RESULTS_DIR / filename
    df = pd.DataFrame(results)
    df.to_csv(path, index=False)
    logger.info("Results saved → %s (%d rows)", path.name, len(df))
    return path


def load_results_csv(filename: str = "optimization_results.csv") -> pd.DataFrame:
    """Load optimization results from CSV."""
    path = config.RESULTS_DIR / filename
    return pd.read_csv(path)


# ── Timer Context Manager ────────────────────────────────────────────────────

class Timer:
    """Simple context manager for timing code blocks."""

    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            logger.info("%s completed in %.2fs", self.label, self.elapsed)


# ── Session Detection ─────────────────────────────────────────────────────────

def is_market_hours(hour: int, minute: int) -> bool:
    """Check if time falls within NSE market hours (9:15 - 15:30 IST)."""
    t = hour * 60 + minute
    open_t = config.MARKET_OPEN_HOUR * 60 + config.MARKET_OPEN_MINUTE
    close_t = config.MARKET_CLOSE_HOUR * 60 + config.MARKET_CLOSE_MINUTE
    return open_t <= t <= close_t


def get_session(hour: int, minute: int) -> str:
    """Return session label: 'morning' (9:15-12:00) or 'afternoon' (12:00-15:30)."""
    t = hour * 60 + minute
    if t < 12 * 60:
        return "morning"
    return "afternoon"


# ── Robustness Score ──────────────────────────────────────────────────────────

def compute_robustness_score(metrics: dict[str, float]) -> float:
    """
    Compute composite robustness score from individual metric scores.
    Each metric is normalized to 0-1 range, then weighted.
    """
    scores: dict[str, float] = {}

    # Profit factor: 1.0 → 0, 2.0 → 0.5, 3.0+ → 1.0
    pf = metrics.get("profit_factor", 1.0)
    scores["profit_factor"] = min(max((pf - 1.0) / 2.0, 0.0), 1.0)

    # Win rate: 30% → 0, 50% → 0.5, 70%+ → 1.0
    wr = metrics.get("win_rate", 0.0)
    scores["win_rate"] = min(max((wr - 30.0) / 40.0, 0.0), 1.0)

    # Max drawdown: 0% → 1.0, 15% → 0.5, 30%+ → 0.0 (inverted)
    dd = metrics.get("max_drawdown_pct", 100.0)
    scores["max_drawdown"] = min(max(1.0 - dd / 30.0, 0.0), 1.0)

    # Trade count: <50 → 0, 200 → 0.5, 500+ → 1.0
    tc = metrics.get("trade_count", 0)
    scores["trade_count"] = min(max((tc - 50) / 450.0, 0.0), 1.0)

    # Expectancy: 0 → 0, 5 → 0.5, 10+ → 1.0 (points per trade)
    exp = metrics.get("expectancy", 0.0)
    scores["expectancy"] = min(max(exp / 10.0, 0.0), 1.0)

    # Walk-forward efficiency: 0 → 0, 0.5 → 0.5, 1.0 → 1.0
    wfe = metrics.get("walk_forward_efficiency", 0.0)
    scores["walk_forward_efficiency"] = min(max(wfe, 0.0), 1.0)

    # Stability: based on equity curve R² (0 → 0, 1 → 1)
    stab = metrics.get("stability", 0.0)
    scores["stability"] = min(max(stab, 0.0), 1.0)

    # Weighted sum
    total = 0.0
    for key, weight in config.SCORING_WEIGHTS.items():
        total += scores.get(key, 0.0) * weight

    return round(total, 6)