"""
Strategy signal generator.
Takes precomputed indicator cache + parameter dict,
returns buy/sell boolean arrays using pure NumPy — no DataFrames in the hot path.
"""

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np


@dataclass
class StrategyParams:
    """Complete parameter set for a single strategy configuration."""

    # Trend filter
    fast_ema: int = 20
    slow_ema: int = 50

    # Entry
    entry_type: str = "ema_cross"
    rsi_period: int = 14
    rsi_buy_threshold: int = 55
    rsi_sell_threshold: int = 45

    # ADX
    adx_threshold: int = 20

    # Direction
    direction: str = "both"  # "both", "long_only", "short_only"

    # Stop loss
    sl_type: str = "atr"  # "atr", "swing", "fixed_points"
    atr_sl_mult: float = 2.0
    fixed_sl_points: float = 50.0

    # Take profit
    tp_type: str = "rr"  # "rr", "atr", "fixed_points"
    rr_ratio: float = 2.0
    atr_tp_mult: float = 3.0
    fixed_tp_points: float = 100.0

    # Trailing stop
    use_trailing: bool = False
    trail_atr_mult: float = 2.0

    # Break-even
    use_breakeven: bool = False
    breakeven_trigger_rr: float = 1.0

    # Time exit
    max_bars_in_trade: int = 0  # 0 = disabled

    # Session filter
    session_filter: str = "none"  # "none", "morning", "afternoon"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategyParams":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)

    def label(self) -> str:
        parts = [
            f"entry={self.entry_type}",
            f"ema={self.fast_ema}/{self.slow_ema}",
            f"rsi={self.rsi_period}({self.rsi_buy_threshold}/{self.rsi_sell_threshold})",
            f"adx>{self.adx_threshold}",
            f"sl={self.sl_type}({self.atr_sl_mult if self.sl_type == 'atr' else self.fixed_sl_points})",
            f"tp={self.tp_type}({self.rr_ratio if self.tp_type == 'rr' else self.atr_tp_mult if self.tp_type == 'atr' else self.fixed_tp_points})",
            f"dir={self.direction}",
        ]
        if self.use_trailing:
            parts.append(f"trail={self.trail_atr_mult}")
        if self.use_breakeven:
            parts.append(f"be@{self.breakeven_trigger_rr}rr")
        if self.max_bars_in_trade > 0:
            parts.append(f"maxbars={self.max_bars_in_trade}")
        if self.session_filter != "none":
            parts.append(f"sess={self.session_filter}")
        return " | ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION
# ═══════════════════════════════════════════════════════════════════════════════


def generate_signals(
    cache: dict[str, np.ndarray], params: StrategyParams
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate buy/sell boolean arrays from indicator cache and strategy params.
    Returns (buy_signal, sell_signal) as bool arrays of length n.
    All operations are vectorized NumPy — no loops, no DataFrames.
    """
    n = cache["close"].shape[0]
    buy = np.zeros(n, dtype=np.bool_)
    sell = np.zeros(n, dtype=np.bool_)

    # ── Trend filter ──────────────────────────────────────────────────────────
    fast_ema = cache[f"ema_{params.fast_ema}"]
    slow_ema = cache[f"ema_{params.slow_ema}"]
    trend_up = fast_ema > slow_ema
    trend_down = fast_ema < slow_ema

    # ── ADX filter ────────────────────────────────────────────────────────────
    adx = cache["adx"]
    adx_ok = np.nan_to_num(adx, nan=0.0) > params.adx_threshold

    # ── RSI ───────────────────────────────────────────────────────────────────
    rsi = cache[f"rsi_{params.rsi_period}"]
    rsi_filled = np.nan_to_num(rsi, nan=50.0)

    # ── Entry signals by type ─────────────────────────────────────────────────
    entry_type = params.entry_type

    if entry_type == "ema_cross":
        # EMA crossover: fast crosses above/below slow
        cross_up = (fast_ema[1:] > slow_ema[1:]) & (fast_ema[:-1] <= slow_ema[:-1])
        cross_down = (fast_ema[1:] < slow_ema[1:]) & (fast_ema[:-1] >= slow_ema[:-1])
        buy_raw = np.zeros(n, dtype=np.bool_)
        sell_raw = np.zeros(n, dtype=np.bool_)
        buy_raw[1:] = cross_up
        sell_raw[1:] = cross_down

        buy = buy_raw & adx_ok & (rsi_filled > params.rsi_buy_threshold)
        sell = sell_raw & adx_ok & (rsi_filled < params.rsi_sell_threshold)

    elif entry_type == "rsi_trend":
        buy = (
            trend_up
            & adx_ok
            & (rsi_filled > params.rsi_buy_threshold)
            & (np.roll(rsi_filled, 1) <= params.rsi_buy_threshold)
        )
        sell = (
            trend_down
            & adx_ok
            & (rsi_filled < params.rsi_sell_threshold)
            & (np.roll(rsi_filled, 1) >= params.rsi_sell_threshold)
        )
        buy[0] = False
        sell[0] = False

    elif entry_type == "supertrend":
        st_dir_key = None
        for atr_p, mult in [(10, 3.0), (10, 2.0), (7, 3.0)]:
            k = f"supertrend_dir_{atr_p}_{mult}"
            if k in cache:
                st_dir_key = k
                break
        if st_dir_key is None:
            st_dir_key = f"supertrend_dir_10_3.0"

        st_dir = cache[st_dir_key]
        # Direction flip
        flip_up = (st_dir[1:] == 1.0) & (st_dir[:-1] == -1.0)
        flip_down = (st_dir[1:] == -1.0) & (st_dir[:-1] == 1.0)
        buy_raw = np.zeros(n, dtype=np.bool_)
        sell_raw = np.zeros(n, dtype=np.bool_)
        buy_raw[1:] = flip_up
        sell_raw[1:] = flip_down

        buy = buy_raw & adx_ok & (rsi_filled > params.rsi_buy_threshold)
        sell = sell_raw & adx_ok & (rsi_filled < params.rsi_sell_threshold)

    elif entry_type == "bollinger_breakout":
        bb_upper = cache.get("bb_upper_20", np.full(n, np.nan))
        bb_lower = cache.get("bb_lower_20", np.full(n, np.nan))
        close = cache["close"]

        break_up = (close > bb_upper) & (np.roll(close, 1) <= np.roll(bb_upper, 1))
        break_down = (close < bb_lower) & (np.roll(close, 1) >= np.roll(bb_lower, 1))
        break_up[0] = False
        break_down[0] = False

        buy = break_up & trend_up & adx_ok
        sell = break_down & trend_down & adx_ok

    elif entry_type == "keltner_breakout":
        kc_upper = cache.get("kc_upper_20", np.full(n, np.nan))
        kc_lower = cache.get("kc_lower_20", np.full(n, np.nan))
        close = cache["close"]

        break_up = (close > kc_upper) & (np.roll(close, 1) <= np.roll(kc_upper, 1))
        break_down = (close < kc_lower) & (np.roll(close, 1) >= np.roll(kc_lower, 1))
        break_up[0] = False
        break_down[0] = False

        buy = break_up & trend_up & adx_ok
        sell = break_down & trend_down & adx_ok

    elif entry_type == "cci_reversal":
        cci = cache.get("cci_14", np.full(n, np.nan))
        cci_filled = np.nan_to_num(cci, nan=0.0)

        # CCI crosses above -100 (bullish) or below +100 (bearish)
        buy_cross = (cci_filled > -100) & (np.roll(cci_filled, 1) <= -100)
        sell_cross = (cci_filled < 100) & (np.roll(cci_filled, 1) >= 100)
        buy_cross[0] = False
        sell_cross[0] = False

        buy = buy_cross & trend_up & adx_ok
        sell = sell_cross & trend_down & adx_ok

    elif entry_type == "stoch_cross":
        stoch_k = cache.get("stoch_k_14", np.full(n, np.nan))
        stoch_d = cache.get("stoch_d_14", np.full(n, np.nan))
        k_filled = np.nan_to_num(stoch_k, nan=50.0)
        d_filled = np.nan_to_num(stoch_d, nan=50.0)

        # K crosses above D from oversold / K crosses below D from overbought
        k_above = (k_filled > d_filled) & (np.roll(k_filled, 1) <= np.roll(d_filled, 1))
        k_below = (k_filled < d_filled) & (np.roll(k_filled, 1) >= np.roll(d_filled, 1))
        k_above[0] = False
        k_below[0] = False

        buy = k_above & (k_filled < 30) & trend_up & adx_ok
        sell = k_below & (k_filled > 70) & trend_down & adx_ok

    elif entry_type == "bos":
        bos_up = cache.get("bos_up", np.zeros(n))
        bos_down = cache.get("bos_down", np.zeros(n))

        buy = (bos_up > 0) & trend_up & adx_ok & (rsi_filled > params.rsi_buy_threshold)
        sell = (bos_down > 0) & trend_down & adx_ok & (rsi_filled < params.rsi_sell_threshold)

    elif entry_type == "macd_cross":
        macd_line = cache.get("macd_12_26_9", np.zeros(n))
        macd_signal = cache.get("macd_signal_12_26_9", np.zeros(n))

        cross_up = (macd_line[1:] > macd_signal[1:]) & (macd_line[:-1] <= macd_signal[:-1])
        cross_down = (macd_line[1:] < macd_signal[1:]) & (macd_line[:-1] >= macd_signal[:-1])
        buy_raw = np.zeros(n, dtype=np.bool_)
        sell_raw = np.zeros(n, dtype=np.bool_)
        buy_raw[1:] = cross_up
        sell_raw[1:] = cross_down

        buy = buy_raw & trend_up & adx_ok
        sell = sell_raw & trend_down & adx_ok

    else:
        buy = trend_up & adx_ok & (rsi_filled > params.rsi_buy_threshold)
        sell = trend_down & adx_ok & (rsi_filled < params.rsi_sell_threshold)

    # ── Direction filter ──────────────────────────────────────────────────────
    if params.direction == "long_only":
        sell[:] = False
    elif params.direction == "short_only":
        buy[:] = False

    # ── Session filter ────────────────────────────────────────────────────────
    if params.session_filter != "none":
        hour = cache["hour"]
        minute = cache["minute"]
        t = hour * 60.0 + minute

        if params.session_filter == "morning":
            # 9:15 - 12:00
            mask = (t >= 9 * 60 + 15) & (t < 12 * 60)
        elif params.session_filter == "afternoon":
            # 12:00 - 15:30
            mask = (t >= 12 * 60) & (t <= 15 * 60 + 30)
        else:
            mask = np.ones(n, dtype=np.bool_)

        buy = buy & mask
        sell = sell & mask

    # ── No signal on first bar (avoid look-ahead) ────────────────────────────
    buy[0] = False
    sell[0] = False

    return buy, sell


# ═══════════════════════════════════════════════════════════════════════════════
# STOP / TP ARRAYS
# ═══════════════════════════════════════════════════════════════════════════════


def compute_sl_tp_arrays(
    cache: dict[str, np.ndarray], params: StrategyParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-bar SL distance and TP distance for long and short.
    Returns (long_sl_dist, long_tp_dist, short_sl_dist, short_tp_dist).
    All positive values representing distance from entry.
    """
    n = cache["close"].shape[0]

    # ── Stop Loss distance ────────────────────────────────────────────────────
    if params.sl_type == "atr":
        atr = cache.get("atr_14", np.full(n, 50.0))
        atr_filled = np.where(np.isnan(atr), 50.0, atr)
        long_sl_dist = atr_filled * params.atr_sl_mult
        short_sl_dist = long_sl_dist.copy()
    elif params.sl_type == "swing":
        close = cache["close"]
        swing_lo = cache.get("swing_low", np.full(n, np.nan))
        swing_hi = cache.get("swing_high", np.full(n, np.nan))
        swing_lo_filled = np.where(np.isnan(swing_lo), close - 50.0, swing_lo)
        swing_hi_filled = np.where(np.isnan(swing_hi), close + 50.0, swing_hi)

        long_sl_dist = np.maximum(close - swing_lo_filled, 5.0)
        short_sl_dist = np.maximum(swing_hi_filled - close, 5.0)
    else:  # fixed_points
        long_sl_dist = np.full(n, params.fixed_sl_points, dtype=np.float64)
        short_sl_dist = long_sl_dist.copy()

    # ── Take Profit distance ─────────────────────────────────────────────────
    if params.tp_type == "rr":
        long_tp_dist = long_sl_dist * params.rr_ratio
        short_tp_dist = short_sl_dist * params.rr_ratio
    elif params.tp_type == "atr":
        atr = cache.get("atr_14", np.full(n, 50.0))
        atr_filled = np.where(np.isnan(atr), 50.0, atr)
        long_tp_dist = atr_filled * params.atr_tp_mult
        short_tp_dist = long_tp_dist.copy()
    else:  # fixed_points
        long_tp_dist = np.full(n, params.fixed_tp_points, dtype=np.float64)
        short_tp_dist = long_tp_dist.copy()

    return long_sl_dist, long_tp_dist, short_sl_dist, short_tp_dist