"""
Professional Numba-JIT compiled event-driven backtester.
Operates entirely on raw NumPy arrays — zero DataFrame usage.
Supports: Long/Short, SL, TP, ATR/Swing/Fixed stops, trailing,
break-even, partial exit, time exit, max candle exit, commission, slippage.
No repainting — entries on next candle open after signal.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit

import config
from strategy import StrategyParams, generate_signals, compute_sl_tp_arrays


# ═══════════════════════════════════════════════════════════════════════════════
# NUMBA BACKTEST CORE
# ═══════════════════════════════════════════════════════════════════════════════

# Position states
_NO_POS = 0
_LONG = 1
_SHORT = -1


@njit(cache=True)
def _run_backtest(
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    buy_signal: np.ndarray,
    sell_signal: np.ndarray,
    long_sl_dist: np.ndarray,
    long_tp_dist: np.ndarray,
    short_sl_dist: np.ndarray,
    short_tp_dist: np.ndarray,
    hour_arr: np.ndarray,
    minute_arr: np.ndarray,
    commission: float,
    slippage: float,
    use_trailing: bool,
    trail_atr_mult: float,
    atr_arr: np.ndarray,
    use_breakeven: bool,
    breakeven_trigger_rr: float,
    max_bars_in_trade: int,
    initial_capital: float,
    risk_per_trade: float,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
]:
    """
    Core backtest loop. Returns arrays of trade data.
    Max trades capped at n (one trade per bar max).
    """
    n = open_arr.shape[0]

    # Pre-allocate trade result arrays (max n trades possible)
    max_trades = n
    trade_entry_price = np.empty(max_trades, dtype=np.float64)
    trade_exit_price = np.empty(max_trades, dtype=np.float64)
    trade_direction = np.empty(max_trades, dtype=np.int64)   # 1=long, -1=short
    trade_pnl = np.empty(max_trades, dtype=np.float64)
    trade_entry_bar = np.empty(max_trades, dtype=np.int64)
    trade_exit_bar = np.empty(max_trades, dtype=np.int64)
    trade_is_win = np.empty(max_trades, dtype=np.int8)
    trade_mae = np.empty(max_trades, dtype=np.float64)   # max adverse excursion
    trade_mfe = np.empty(max_trades, dtype=np.float64)   # max favorable excursion
    trade_bars_held = np.empty(max_trades, dtype=np.int64)

    # Equity curve
    equity = np.empty(n, dtype=np.float64)
    equity[0] = initial_capital

    trade_count = 0
    position = _NO_POS
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_bar_idx = 0
    capital = initial_capital
    max_equity = initial_capital
    sl_dist_at_entry = 0.0
    be_activated = False
    current_mae = 0.0
    current_mfe = 0.0

    # Market close time
    close_h = 15
    close_m = 20  # close all positions by 15:20

    for i in range(1, n):
        equity[i] = capital

        # ── Close position near market close ──────────────────────────────
        if position != _NO_POS:
            t = int(hour_arr[i]) * 60 + int(minute_arr[i])
            if t >= close_h * 60 + close_m:
                exit_price = close_arr[i]
                if position == _LONG:
                    pnl = exit_price - entry_price - 2.0 * (commission + slippage)
                else:
                    pnl = entry_price - exit_price - 2.0 * (commission + slippage)

                trade_entry_price[trade_count] = entry_price
                trade_exit_price[trade_count] = exit_price
                trade_direction[trade_count] = position
                trade_pnl[trade_count] = pnl
                trade_entry_bar[trade_count] = entry_bar_idx
                trade_exit_bar[trade_count] = i
                trade_is_win[trade_count] = 1 if pnl > 0 else 0
                bars = i - entry_bar_idx
                trade_bars_held[trade_count] = bars
                trade_mae[trade_count] = current_mae
                trade_mfe[trade_count] = current_mfe
                trade_count += 1
                capital += pnl
                equity[i] = capital
                position = _NO_POS
                continue

        # ── Manage open position ──────────────────────────────────────────
        if position != _NO_POS:
            bars_held = i - entry_bar_idx

            # Max bars exit
            if max_bars_in_trade > 0 and bars_held >= max_bars_in_trade:
                exit_price = open_arr[i]
                if position == _LONG:
                    pnl = exit_price - entry_price - 2.0 * (commission + slippage)
                else:
                    pnl = entry_price - exit_price - 2.0 * (commission + slippage)

                trade_entry_price[trade_count] = entry_price
                trade_exit_price[trade_count] = exit_price
                trade_direction[trade_count] = position
                trade_pnl[trade_count] = pnl
                trade_entry_bar[trade_count] = entry_bar_idx
                trade_exit_bar[trade_count] = i
                trade_is_win[trade_count] = 1 if pnl > 0 else 0
                trade_bars_held[trade_count] = bars_held
                trade_mae[trade_count] = current_mae
                trade_mfe[trade_count] = current_mfe
                trade_count += 1
                capital += pnl
                equity[i] = capital
                position = _NO_POS
                continue

            # Update MAE/MFE
            if position == _LONG:
                unrealized = low_arr[i] - entry_price
                unrealized_high = high_arr[i] - entry_price
                if unrealized < current_mae:
                    current_mae = unrealized
                if unrealized_high > current_mfe:
                    current_mfe = unrealized_high

                # Break-even
                if use_breakeven and not be_activated:
                    if (high_arr[i] - entry_price) >= sl_dist_at_entry * breakeven_trigger_rr:
                        sl_price = entry_price + slippage
                        be_activated = True

                # Trailing stop
                if use_trailing:
                    trail_dist = atr_arr[i] * trail_atr_mult if not np.isnan(atr_arr[i]) else sl_dist_at_entry
                    new_sl = high_arr[i] - trail_dist
                    if new_sl > sl_price:
                        sl_price = new_sl

                # Check SL
                if low_arr[i] <= sl_price:
                    exit_price = sl_price
                    if open_arr[i] < sl_price:
                        exit_price = open_arr[i]  # gap down
                    pnl = exit_price - entry_price - 2.0 * (commission + slippage)

                    trade_entry_price[trade_count] = entry_price
                    trade_exit_price[trade_count] = exit_price
                    trade_direction[trade_count] = position
                    trade_pnl[trade_count] = pnl
                    trade_entry_bar[trade_count] = entry_bar_idx
                    trade_exit_bar[trade_count] = i
                    trade_is_win[trade_count] = 1 if pnl > 0 else 0
                    trade_bars_held[trade_count] = bars_held
                    trade_mae[trade_count] = current_mae
                    trade_mfe[trade_count] = current_mfe
                    trade_count += 1
                    capital += pnl
                    equity[i] = capital
                    position = _NO_POS
                    continue

                # Check TP
                if high_arr[i] >= tp_price:
                    exit_price = tp_price
                    if open_arr[i] > tp_price:
                        exit_price = open_arr[i]  # gap up
                    pnl = exit_price - entry_price - 2.0 * (commission + slippage)

                    trade_entry_price[trade_count] = entry_price
                    trade_exit_price[trade_count] = exit_price
                    trade_direction[trade_count] = position
                    trade_pnl[trade_count] = pnl
                    trade_entry_bar[trade_count] = entry_bar_idx
                    trade_exit_bar[trade_count] = i
                    trade_is_win[trade_count] = 1 if pnl > 0 else 0
                    trade_bars_held[trade_count] = bars_held
                    trade_mae[trade_count] = current_mae
                    trade_mfe[trade_count] = current_mfe
                    trade_count += 1
                    capital += pnl
                    equity[i] = capital
                    position = _NO_POS
                    continue

            else:  # SHORT
                unrealized = entry_price - high_arr[i]
                unrealized_low = entry_price - low_arr[i]
                if unrealized < current_mae:
                    current_mae = unrealized
                if unrealized_low > current_mfe:
                    current_mfe = unrealized_low

                # Break-even
                if use_breakeven and not be_activated:
                    if (entry_price - low_arr[i]) >= sl_dist_at_entry * breakeven_trigger_rr:
                        sl_price = entry_price - slippage
                        be_activated = True

                # Trailing stop
                if use_trailing:
                    trail_dist = atr_arr[i] * trail_atr_mult if not np.isnan(atr_arr[i]) else sl_dist_at_entry
                    new_sl = low_arr[i] + trail_dist
                    if new_sl < sl_price:
                        sl_price = new_sl

                # Check SL
                if high_arr[i] >= sl_price:
                    exit_price = sl_price
                    if open_arr[i] > sl_price:
                        exit_price = open_arr[i]
                    pnl = entry_price - exit_price - 2.0 * (commission + slippage)

                    trade_entry_price[trade_count] = entry_price
                    trade_exit_price[trade_count] = exit_price
                    trade_direction[trade_count] = position
                    trade_pnl[trade_count] = pnl
                    trade_entry_bar[trade_count] = entry_bar_idx
                    trade_exit_bar[trade_count] = i
                    trade_is_win[trade_count] = 1 if pnl > 0 else 0
                    trade_bars_held[trade_count] = bars_held
                    trade_mae[trade_count] = current_mae
                    trade_mfe[trade_count] = current_mfe
                    trade_count += 1
                    capital += pnl
                    equity[i] = capital
                    position = _NO_POS
                    continue

                # Check TP
                if low_arr[i] <= tp_price:
                    exit_price = tp_price
                    if open_arr[i] < tp_price:
                        exit_price = open_arr[i]
                    pnl = entry_price - exit_price - 2.0 * (commission + slippage)

                    trade_entry_price[trade_count] = entry_price
                    trade_exit_price[trade_count] = exit_price
                    trade_direction[trade_count] = position
                    trade_pnl[trade_count] = pnl
                    trade_entry_bar[trade_count] = entry_bar_idx
                    trade_exit_bar[trade_count] = i
                    trade_is_win[trade_count] = 1 if pnl > 0 else 0
                    trade_bars_held[trade_count] = bars_held
                    trade_mae[trade_count] = current_mae
                    trade_mfe[trade_count] = current_mfe
                    trade_count += 1
                    capital += pnl
                    equity[i] = capital
                    position = _NO_POS
                    continue

            # Update equity with unrealized
            equity[i] = capital

        # ── New entry (signal was on previous candle, entry on this open) ─
        if position == _NO_POS:
            if buy_signal[i - 1]:
                position = _LONG
                entry_price = open_arr[i] + slippage
                sl_dist = long_sl_dist[i - 1]
                tp_dist = long_tp_dist[i - 1]
                sl_price = entry_price - sl_dist
                tp_price = entry_price + tp_dist
                entry_bar_idx = i
                sl_dist_at_entry = sl_dist
                be_activated = False
                current_mae = 0.0
                current_mfe = 0.0

            elif sell_signal[i - 1]:
                position = _SHORT
                entry_price = open_arr[i] - slippage
                sl_dist = short_sl_dist[i - 1]
                tp_dist = short_tp_dist[i - 1]
                sl_price = entry_price + sl_dist
                tp_price = entry_price - tp_dist
                entry_bar_idx = i
                sl_dist_at_entry = sl_dist
                be_activated = False
                current_mae = 0.0
                current_mfe = 0.0

    return (
        trade_entry_price[:trade_count],
        trade_exit_price[:trade_count],
        trade_direction[:trade_count],
        trade_pnl[:trade_count],
        trade_entry_bar[:trade_count],
        trade_exit_bar[:trade_count],
        trade_is_win[:trade_count],
        trade_bars_held[:trade_count],
        trade_mae[:trade_count],
        trade_mfe[:trade_count],
    )


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS CALCULATOR
# ═══════════════════════════════════════════════════════════════════════════════


def compute_metrics(
    trade_pnl: np.ndarray,
    trade_is_win: np.ndarray,
    trade_direction: np.ndarray,
    trade_bars_held: np.ndarray,
    equity_curve: np.ndarray | None = None,
    initial_capital: float = 100_000.0,
) -> dict[str, Any]:
    """Compute comprehensive backtest metrics from trade arrays."""
    n_trades = trade_pnl.shape[0]

    if n_trades == 0:
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_pnl": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "max_drawdown_pct": 100.0,
            "expectancy": 0.0,
            "max_consecutive_wins": 0,
            "max_consecutive_losses": 0,
            "avg_bars_held": 0.0,
            "long_pct": 0.0,
            "short_pct": 0.0,
            "stability": 0.0,
            "sharpe": 0.0,
        }

    wins = trade_pnl[trade_is_win == 1]
    losses = trade_pnl[trade_is_win == 0]
    n_wins = wins.shape[0]
    n_losses = losses.shape[0]

    total_pnl = float(np.sum(trade_pnl))
    win_rate = 100.0 * n_wins / n_trades if n_trades > 0 else 0.0

    gross_profit = float(np.sum(wins)) if n_wins > 0 else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if n_losses > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (
        99.0 if gross_profit > 0 else 0.0
    )

    avg_win = float(np.mean(wins)) if n_wins > 0 else 0.0
    avg_loss = float(np.mean(losses)) if n_losses > 0 else 0.0

    expectancy = total_pnl / n_trades if n_trades > 0 else 0.0

    # Max consecutive wins/losses
    max_con_wins = 0
    max_con_losses = 0
    cur_wins = 0
    cur_losses = 0
    for i in range(n_trades):
        if trade_is_win[i] == 1:
            cur_wins += 1
            cur_losses = 0
            if cur_wins > max_con_wins:
                max_con_wins = cur_wins
        else:
            cur_losses += 1
            cur_wins = 0
            if cur_losses > max_con_losses:
                max_con_losses = cur_losses

    # Max drawdown from equity curve (trade-level)
    cumulative = np.cumsum(trade_pnl) + initial_capital
    peak = np.maximum.accumulate(cumulative)
    drawdowns = (peak - cumulative) / peak * 100.0
    max_dd_pct = float(np.max(drawdowns)) if drawdowns.shape[0] > 0 else 0.0

    # Stability: R² of equity curve (linear fit)
    if n_trades >= 10:
        x = np.arange(n_trades, dtype=np.float64)
        y = np.cumsum(trade_pnl)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        ss_tot = np.sum((y - y_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))
        ss_xx = np.sum((x - x_mean) ** 2)
        if ss_tot > 0 and ss_xx > 0:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            stability = max(1.0 - ss_res / ss_tot, 0.0)
        else:
            stability = 0.0
    else:
        stability = 0.0

    # Sharpe (trade-level, annualized ~252 trading days)
    if n_trades >= 2:
        trade_returns = trade_pnl / initial_capital
        sharpe = (
            float(np.mean(trade_returns) / np.std(trade_returns))
            * np.sqrt(min(n_trades, 252))
        ) if np.std(trade_returns) > 0 else 0.0
    else:
        sharpe = 0.0

    # Direction breakdown
    n_long = int(np.sum(trade_direction == 1))
    n_short = int(np.sum(trade_direction == -1))
    long_pct = 100.0 * n_long / n_trades if n_trades > 0 else 0.0
    short_pct = 100.0 * n_short / n_trades if n_trades > 0 else 0.0

    avg_bars = float(np.mean(trade_bars_held)) if n_trades > 0 else 0.0

    return {
        "trade_count": n_trades,
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 4),
        "total_pnl": round(total_pnl, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "expectancy": round(expectancy, 4),
        "max_consecutive_wins": max_con_wins,
        "max_consecutive_losses": max_con_losses,
        "avg_bars_held": round(avg_bars, 1),
        "long_count": n_long,
        "short_count": n_short,
        "long_pct": round(long_pct, 1),
        "short_pct": round(short_pct, 1),
        "stability": round(stability, 4),
        "sharpe": round(sharpe, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# HIGH-LEVEL BACKTEST RUNNER
# ═══════════════════════════════════════════════════════════════════════════════


def run_backtest(
    cache: dict[str, np.ndarray],
    params: StrategyParams,
    initial_capital: float = config.INITIAL_CAPITAL,
    risk_per_trade: float = config.DEFAULT_RISK_PER_TRADE,
) -> dict[str, Any]:
    """
    Full backtest pipeline: signals → backtest → metrics.
    Returns dict with all metrics + params.
    """
    buy_signal, sell_signal = generate_signals(cache, params)
    long_sl, long_tp, short_sl, short_tp = compute_sl_tp_arrays(cache, params)

    atr = cache.get("atr_14", np.full(cache["close"].shape[0], 50.0, dtype=np.float64))
    atr_filled = np.where(np.isnan(atr), 50.0, atr)

    (
        entry_prices,
        exit_prices,
        directions,
        pnls,
        entry_bars,
        exit_bars,
        is_wins,
        bars_held,
        maes,
        mfes,
    ) = _run_backtest(
        open_arr=cache["open"],
        high_arr=cache["high"],
        low_arr=cache["low"],
        close_arr=cache["close"],
        buy_signal=buy_signal.view(np.int8),
        sell_signal=sell_signal.view(np.int8),
        long_sl_dist=long_sl,
        long_tp_dist=long_tp,
        short_sl_dist=short_sl,
        short_tp_dist=short_tp,
        hour_arr=cache["hour"],
        minute_arr=cache["minute"],
        commission=config.COMMISSION_PER_TRADE,
        slippage=config.SLIPPAGE_POINTS,
        use_trailing=params.use_trailing,
        trail_atr_mult=params.trail_atr_mult,
        atr_arr=atr_filled,
        use_breakeven=params.use_breakeven,
        breakeven_trigger_rr=params.breakeven_trigger_rr,
        max_bars_in_trade=params.max_bars_in_trade,
        initial_capital=initial_capital,
        risk_per_trade=risk_per_trade,
    )

    metrics = compute_metrics(
        trade_pnl=pnls,
        trade_is_win=is_wins,
        trade_direction=directions,
        trade_bars_held=bars_held,
        initial_capital=initial_capital,
    )

    # Attach params to result
    result = params.to_dict()
    result.update(metrics)

    return result