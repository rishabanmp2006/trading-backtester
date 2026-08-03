"""
Precomputed indicator library.
All indicators computed once via Numba @njit or vectorized NumPy,
stored as flat dict[str, ndarray] for zero-copy backtester access.
"""

import numpy as np
from numba import njit, prange

import config
from utils import logger, Timer


# ═══════════════════════════════════════════════════════════════════════════════
# NUMBA KERNELS
# ═══════════════════════════════════════════════════════════════════════════════


@njit(cache=True)
def _ema(close: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average."""
    n = close.shape[0]
    out = np.empty(n, dtype=np.float64)
    alpha = 2.0 / (period + 1.0)
    out[0] = close[0]
    for i in range(1, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit(cache=True)
def _sma(close: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average."""
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    cumsum = 0.0
    for i in range(n):
        cumsum += close[i]
        if i >= period:
            cumsum -= close[i - period]
        if i >= period - 1:
            out[i] = cumsum / period
    return out


@njit(cache=True)
def _rsi(close: np.ndarray, period: int) -> np.ndarray:
    """Relative Strength Index using Wilder smoothing."""
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return out

    gain_sum = 0.0
    loss_sum = 0.0
    for i in range(1, period + 1):
        delta = close[i] - close[i - 1]
        if delta > 0:
            gain_sum += delta
        else:
            loss_sum -= delta

    avg_gain = gain_sum / period
    avg_loss = loss_sum / period

    if avg_loss == 0:
        out[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        out[period] = 100.0 - 100.0 / (1.0 + rs)

    for i in range(period + 1, n):
        delta = close[i] - close[i - 1]
        g = delta if delta > 0 else 0.0
        lo = -delta if delta < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + lo) / period
        if avg_loss == 0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


@njit(cache=True)
def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True Range array."""
    n = high.shape[0]
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))
    return tr


@njit(cache=True)
def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Average True Range (Wilder smoothing)."""
    tr = _true_range(high, low, close)
    n = tr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    s = 0.0
    for i in range(period):
        s += tr[i]
    out[period - 1] = s / period

    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


@njit(cache=True)
def _adx(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX with +DI and -DI."""
    n = high.shape[0]
    adx_out = np.full(n, np.nan, dtype=np.float64)
    plus_di = np.full(n, np.nan, dtype=np.float64)
    minus_di = np.full(n, np.nan, dtype=np.float64)

    if n < 2 * period:
        return adx_out, plus_di, minus_di

    tr = _true_range(high, low, close)

    plus_dm = np.empty(n, dtype=np.float64)
    minus_dm = np.empty(n, dtype=np.float64)
    plus_dm[0] = 0.0
    minus_dm[0] = 0.0

    for i in range(1, n):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0

    atr_sum = 0.0
    pdm_sum = 0.0
    mdm_sum = 0.0
    for i in range(1, period + 1):
        atr_sum += tr[i]
        pdm_sum += plus_dm[i]
        mdm_sum += minus_dm[i]

    smooth_tr = atr_sum
    smooth_pdm = pdm_sum
    smooth_mdm = mdm_sum

    pdi_val = 100.0 * smooth_pdm / smooth_tr if smooth_tr != 0 else 0.0
    mdi_val = 100.0 * smooth_mdm / smooth_tr if smooth_tr != 0 else 0.0
    plus_di[period] = pdi_val
    minus_di[period] = mdi_val

    dx_sum = 0.0
    denom = pdi_val + mdi_val
    dx_val = 100.0 * abs(pdi_val - mdi_val) / denom if denom != 0 else 0.0
    dx_sum += dx_val

    for i in range(period + 1, 2 * period):
        smooth_tr = smooth_tr - smooth_tr / period + tr[i]
        smooth_pdm = smooth_pdm - smooth_pdm / period + plus_dm[i]
        smooth_mdm = smooth_mdm - smooth_mdm / period + minus_dm[i]
        pdi_val = 100.0 * smooth_pdm / smooth_tr if smooth_tr != 0 else 0.0
        mdi_val = 100.0 * smooth_mdm / smooth_tr if smooth_tr != 0 else 0.0
        plus_di[i] = pdi_val
        minus_di[i] = mdi_val
        denom = pdi_val + mdi_val
        dx_val = 100.0 * abs(pdi_val - mdi_val) / denom if denom != 0 else 0.0
        dx_sum += dx_val

    adx_val = dx_sum / period
    adx_out[2 * period - 1] = adx_val

    for i in range(2 * period, n):
        smooth_tr = smooth_tr - smooth_tr / period + tr[i]
        smooth_pdm = smooth_pdm - smooth_pdm / period + plus_dm[i]
        smooth_mdm = smooth_mdm - smooth_mdm / period + minus_dm[i]
        pdi_val = 100.0 * smooth_pdm / smooth_tr if smooth_tr != 0 else 0.0
        mdi_val = 100.0 * smooth_mdm / smooth_tr if smooth_tr != 0 else 0.0
        plus_di[i] = pdi_val
        minus_di[i] = mdi_val
        denom = pdi_val + mdi_val
        dx_val = 100.0 * abs(pdi_val - mdi_val) / denom if denom != 0 else 0.0
        adx_val = (adx_val * (period - 1) + dx_val) / period
        adx_out[i] = adx_val

    return adx_out, plus_di, minus_di


@njit(cache=True)
def _supertrend(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    multiplier: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Supertrend: returns (supertrend_line, direction). direction: 1=up, -1=down."""
    n = high.shape[0]
    st = np.empty(n, dtype=np.float64)
    direction = np.empty(n, dtype=np.float64)
    upper_band = np.empty(n, dtype=np.float64)
    lower_band = np.empty(n, dtype=np.float64)

    for i in range(n):
        mid = (high[i] + low[i]) / 2.0
        a = atr[i] if not np.isnan(atr[i]) else 0.0
        upper_band[i] = mid + multiplier * a
        lower_band[i] = mid - multiplier * a

    st[0] = upper_band[0]
    direction[0] = 1.0

    for i in range(1, n):
        if lower_band[i] > lower_band[i - 1] or close[i - 1] < lower_band[i - 1]:
            pass
        else:
            lower_band[i] = lower_band[i - 1]

        if upper_band[i] < upper_band[i - 1] or close[i - 1] > upper_band[i - 1]:
            pass
        else:
            upper_band[i] = upper_band[i - 1]

        if direction[i - 1] == 1.0:
            if close[i] < lower_band[i]:
                direction[i] = -1.0
                st[i] = upper_band[i]
            else:
                direction[i] = 1.0
                st[i] = lower_band[i]
        else:
            if close[i] > upper_band[i]:
                direction[i] = 1.0
                st[i] = lower_band[i]
            else:
                direction[i] = -1.0
                st[i] = upper_band[i]

    return st, direction


@njit(cache=True)
def _cci(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int
) -> np.ndarray:
    """Commodity Channel Index."""
    n = high.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    tp = (high + low + close) / 3.0

    for i in range(period - 1, n):
        mean_tp = 0.0
        for j in range(i - period + 1, i + 1):
            mean_tp += tp[j]
        mean_tp /= period

        mean_dev = 0.0
        for j in range(i - period + 1, i + 1):
            mean_dev += abs(tp[j] - mean_tp)
        mean_dev /= period

        if mean_dev != 0:
            out[i] = (tp[i] - mean_tp) / (0.015 * mean_dev)
        else:
            out[i] = 0.0

    return out


@njit(cache=True)
def _stochastic(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray]:
    """%K and %D (3-period SMA of %K)."""
    n = high.shape[0]
    k = np.full(n, np.nan, dtype=np.float64)
    d = np.full(n, np.nan, dtype=np.float64)

    for i in range(period - 1, n):
        hh = high[i]
        ll = low[i]
        for j in range(i - period + 1, i):
            if high[j] > hh:
                hh = high[j]
            if low[j] < ll:
                ll = low[j]
        diff = hh - ll
        if diff != 0:
            k[i] = 100.0 * (close[i] - ll) / diff
        else:
            k[i] = 50.0

    d_period = 3
    for i in range(period - 1 + d_period - 1, n):
        s = 0.0
        cnt = 0
        for j in range(i - d_period + 1, i + 1):
            if not np.isnan(k[j]):
                s += k[j]
                cnt += 1
        if cnt > 0:
            d[i] = s / cnt

    return k, d


@njit(cache=True)
def _swing_high(high: np.ndarray, lookback: int) -> np.ndarray:
    """Detect swing highs. Returns array of highest swing high level (carried forward)."""
    n = high.shape[0]
    is_swing = np.zeros(n, dtype=np.int8)
    level = np.full(n, np.nan, dtype=np.float64)

    for i in range(lookback, n - lookback):
        is_sh = True
        for j in range(i - lookback, i):
            if high[j] >= high[i]:
                is_sh = False
                break
        if is_sh:
            for j in range(i + 1, i + lookback + 1):
                if high[j] >= high[i]:
                    is_sh = False
                    break
        if is_sh:
            is_swing[i] = 1

    # Carry forward the last swing high level
    last = np.nan
    for i in range(n):
        if is_swing[i] == 1:
            last = high[i]
        level[i] = last

    return level


@njit(cache=True)
def _swing_low(low: np.ndarray, lookback: int) -> np.ndarray:
    """Detect swing lows. Returns array of lowest swing low level (carried forward)."""
    n = low.shape[0]
    is_swing = np.zeros(n, dtype=np.int8)
    level = np.full(n, np.nan, dtype=np.float64)

    for i in range(lookback, n - lookback):
        is_sl = True
        for j in range(i - lookback, i):
            if low[j] <= low[i]:
                is_sl = False
                break
        if is_sl:
            for j in range(i + 1, i + lookback + 1):
                if low[j] <= low[i]:
                    is_sl = False
                    break
        if is_sl:
            is_swing[i] = 1

    last = np.nan
    for i in range(n):
        if is_swing[i] == 1:
            last = low[i]
        level[i] = last

    return level


@njit(cache=True)
def _bos_choch(
    close: np.ndarray, swing_high_level: np.ndarray, swing_low_level: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Break of Structure and Change of Character.
    Returns: bos_up, bos_down, choch_up, choch_down (boolean int8 arrays).
    """
    n = close.shape[0]
    bos_up = np.zeros(n, dtype=np.int8)
    bos_down = np.zeros(n, dtype=np.int8)
    choch_up = np.zeros(n, dtype=np.int8)
    choch_down = np.zeros(n, dtype=np.int8)

    # Track trend: 1 = bullish, -1 = bearish
    trend = 0
    prev_sh = np.nan
    prev_sl = np.nan

    for i in range(1, n):
        sh = swing_high_level[i]
        sl = swing_low_level[i]

        # BOS up: close breaks above swing high in bullish trend
        if not np.isnan(sh) and close[i] > sh and close[i - 1] <= sh:
            if trend == 1:
                bos_up[i] = 1
            elif trend == -1 or trend == 0:
                choch_up[i] = 1
                trend = 1

        # BOS down: close breaks below swing low in bearish trend
        if not np.isnan(sl) and close[i] < sl and close[i - 1] >= sl:
            if trend == -1:
                bos_down[i] = 1
            elif trend == 1 or trend == 0:
                choch_down[i] = 1
                trend = -1

    return bos_up, bos_down, choch_up, choch_down


@njit(cache=True)
def _liquidity_sweep(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    swing_high_level: np.ndarray,
    swing_low_level: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Liquidity sweep: price spikes above swing high / below swing low
    then closes back inside.
    Returns sweep_high, sweep_low (int8).
    """
    n = high.shape[0]
    sweep_high = np.zeros(n, dtype=np.int8)
    sweep_low = np.zeros(n, dtype=np.int8)

    for i in range(1, n):
        sh = swing_high_level[i - 1]
        sl = swing_low_level[i - 1]

        if not np.isnan(sh) and high[i] > sh and close[i] < sh:
            sweep_high[i] = 1

        if not np.isnan(sl) and low[i] < sl and close[i] > sl:
            sweep_low[i] = 1

    return sweep_high, sweep_low


# ═══════════════════════════════════════════════════════════════════════════════
# VECTORIZED INDICATOR FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════


def _bollinger_bands(
    close: np.ndarray, period: int, std_dev: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands: upper, middle, lower."""
    middle = _sma(close, period)
    n = close.shape[0]
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)

    for i in range(period - 1, n):
        window = close[i - period + 1: i + 1]
        std = np.std(window)
        upper[i] = middle[i] + std_dev * std
        lower[i] = middle[i] - std_dev * std

    return upper, middle, lower


def _keltner_channel(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    period: int,
    multiplier: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keltner Channel: upper, middle, lower."""
    middle = _ema(close, period)
    upper = middle + multiplier * atr
    lower = middle - multiplier * atr
    return upper, middle, lower


def _donchian(
    high: np.ndarray, low: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Donchian Channel: upper, middle, lower."""
    n = high.shape[0]
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)

    for i in range(period - 1, n):
        upper[i] = np.max(high[i - period + 1: i + 1])
        lower[i] = np.min(low[i - period + 1: i + 1])

    middle = (upper + lower) / 2.0
    return upper, middle, lower


def _macd(
    close: np.ndarray, fast: int, slow: int, signal: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD line, signal line, histogram."""
    fast_ema = _ema(close, fast)
    slow_ema = _ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _ichimoku(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    tenkan: int, kijun: int, senkou: int,
) -> dict[str, np.ndarray]:
    """Ichimoku components (non-displaced for backtest use)."""
    n = high.shape[0]

    def period_hl(period: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(period - 1, n):
            hh = np.max(high[i - period + 1: i + 1])
            ll = np.min(low[i - period + 1: i + 1])
            out[i] = (hh + ll) / 2.0
        return out

    tenkan_sen = period_hl(tenkan)
    kijun_sen = period_hl(kijun)
    senkou_a = (tenkan_sen + kijun_sen) / 2.0
    senkou_b = period_hl(senkou)
    chikou = np.roll(close, -kijun)
    chikou[-kijun:] = np.nan

    return {
        "tenkan": tenkan_sen,
        "kijun": kijun_sen,
        "senkou_a": senkou_a,
        "senkou_b": senkou_b,
        "chikou": chikou,
    }


def _vwap(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    hour: np.ndarray,
    minute: np.ndarray,
) -> np.ndarray:
    """Session VWAP (resets each day at market open)."""
    n = close.shape[0]
    vwap = np.full(n, np.nan, dtype=np.float64)
    tp = (high + low + close) / 3.0

    cum_tpv = 0.0
    cum_vol = 0.0

    open_h = config.MARKET_OPEN_HOUR
    open_m = config.MARKET_OPEN_MINUTE

    for i in range(n):
        if hour[i] == open_h and minute[i] == open_m:
            cum_tpv = 0.0
            cum_vol = 0.0

        vol = volume[i] if volume[i] > 0 else 1.0
        cum_tpv += tp[i] * vol
        cum_vol += vol

        if cum_vol > 0:
            vwap[i] = cum_tpv / cum_vol

    return vwap


def _prev_day_hl(
    high: np.ndarray, low: np.ndarray, hour: np.ndarray, minute: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Previous day high and low (carried forward)."""
    n = high.shape[0]
    prev_high = np.full(n, np.nan, dtype=np.float64)
    prev_low = np.full(n, np.nan, dtype=np.float64)

    open_h = config.MARKET_OPEN_HOUR
    open_m = config.MARKET_OPEN_MINUTE

    day_high = high[0]
    day_low = low[0]
    last_day_high = np.nan
    last_day_low = np.nan

    for i in range(n):
        if hour[i] == open_h and minute[i] == open_m:
            last_day_high = day_high
            last_day_low = day_low
            day_high = high[i]
            day_low = low[i]
        else:
            if high[i] > day_high:
                day_high = high[i]
            if low[i] < day_low:
                day_low = low[i]

        prev_high[i] = last_day_high
        prev_low[i] = last_day_low

    return prev_high, prev_low


def _session_hl(
    high: np.ndarray, low: np.ndarray, hour: np.ndarray, minute: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Running session high and low (resets at market open)."""
    n = high.shape[0]
    sess_high = np.empty(n, dtype=np.float64)
    sess_low = np.empty(n, dtype=np.float64)

    open_h = config.MARKET_OPEN_HOUR
    open_m = config.MARKET_OPEN_MINUTE

    sh = high[0]
    sl = low[0]

    for i in range(n):
        if hour[i] == open_h and minute[i] == open_m:
            sh = high[i]
            sl = low[i]
        else:
            if high[i] > sh:
                sh = high[i]
            if low[i] < sl:
                sl = low[i]
        sess_high[i] = sh
        sess_low[i] = sl

    return sess_high, sess_low


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PRECOMPUTE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════


def precompute_all(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Precompute all indicators from raw OHLCV arrays.
    Returns a dict of indicator_name → numpy array, ready for backtester.
    """
    cache: dict[str, np.ndarray] = {}

    o = arrays["open"]
    h = arrays["high"]
    lo = arrays["low"]
    c = arrays["close"]
    v = arrays["volume"]
    hour = arrays["hour"]
    minute = arrays["minute"]
    dow = arrays["dayofweek"]

    cache["open"] = o
    cache["high"] = h
    cache["low"] = lo
    cache["close"] = c
    cache["volume"] = v
    cache["hour"] = hour.astype(np.float64)
    cache["minute"] = minute.astype(np.float64)
    cache["dayofweek"] = dow.astype(np.float64)

    n = c.shape[0]

    with Timer("EMA computation"):
        for p in config.EMA_PERIODS:
            cache[f"ema_{p}"] = _ema(c, p)

    with Timer("SMA computation"):
        for p in config.SMA_PERIODS:
            cache[f"sma_{p}"] = _sma(c, p)

    with Timer("RSI computation"):
        for p in config.RSI_PERIODS:
            cache[f"rsi_{p}"] = _rsi(c, p)

    with Timer("ATR computation"):
        for p in config.ATR_PERIODS:
            cache[f"atr_{p}"] = _atr(h, lo, c, p)

    with Timer("ADX computation"):
        adx_arr, plus_di, minus_di = _adx(h, lo, c, config.ADX_PERIOD)
        cache["adx"] = adx_arr
        cache["plus_di"] = plus_di
        cache["minus_di"] = minus_di

    with Timer("MACD computation"):
        for fast, slow, sig in config.MACD_PARAMS:
            ml, sl_, hist = _macd(c, fast, slow, sig)
            cache[f"macd_{fast}_{slow}_{sig}"] = ml
            cache[f"macd_signal_{fast}_{slow}_{sig}"] = sl_
            cache[f"macd_hist_{fast}_{slow}_{sig}"] = hist

    with Timer("Bollinger Bands computation"):
        for period, std in config.BB_PARAMS:
            upper, mid, lower = _bollinger_bands(c, period, std)
            cache[f"bb_upper_{period}"] = upper
            cache[f"bb_middle_{period}"] = mid
            cache[f"bb_lower_{period}"] = lower

    with Timer("Keltner Channel computation"):
        for period, mult in config.KELTNER_PARAMS:
            atr_for_kc = cache.get(f"atr_{period}", _atr(h, lo, c, period))
            ku, km, kl = _keltner_channel(c, h, lo, atr_for_kc, period, mult)
            cache[f"kc_upper_{period}"] = ku
            cache[f"kc_middle_{period}"] = km
            cache[f"kc_lower_{period}"] = kl

    with Timer("Donchian computation"):
        for p in config.DONCHIAN_PERIODS:
            du, dm, dl = _donchian(h, lo, p)
            cache[f"dc_upper_{p}"] = du
            cache[f"dc_middle_{p}"] = dm
            cache[f"dc_lower_{p}"] = dl

    with Timer("CCI computation"):
        for p in config.CCI_PERIODS:
            cache[f"cci_{p}"] = _cci(h, lo, c, p)

    with Timer("Stochastic computation"):
        for p in config.STOCH_PERIODS:
            k, d = _stochastic(h, lo, c, p)
            cache[f"stoch_k_{p}"] = k
            cache[f"stoch_d_{p}"] = d

    with Timer("Supertrend computation"):
        for atr_p, mult in config.SUPERTREND_PARAMS:
            atr_arr = cache.get(f"atr_{atr_p}", _atr(h, lo, c, atr_p))
            st_line, st_dir = _supertrend(h, lo, c, atr_arr, mult)
            cache[f"supertrend_{atr_p}_{mult}"] = st_line
            cache[f"supertrend_dir_{atr_p}_{mult}"] = st_dir

    with Timer("Ichimoku computation"):
        for tenkan, kijun, senkou in config.ICHIMOKU_PARAMS:
            ichi = _ichimoku(h, lo, c, tenkan, kijun, senkou)
            cache[f"ichi_tenkan_{tenkan}_{kijun}"] = ichi["tenkan"]
            cache[f"ichi_kijun_{tenkan}_{kijun}"] = ichi["kijun"]
            cache[f"ichi_senkou_a_{tenkan}_{kijun}"] = ichi["senkou_a"]
            cache[f"ichi_senkou_b_{tenkan}_{kijun}"] = ichi["senkou_b"]
            cache[f"ichi_chikou_{tenkan}_{kijun}"] = ichi["chikou"]

    with Timer("VWAP computation"):
        cache["vwap"] = _vwap(h, lo, c, v, hour, minute)

    with Timer("Previous day H/L computation"):
        pdh, pdl = _prev_day_hl(h, lo, hour, minute)
        cache["prev_day_high"] = pdh
        cache["prev_day_low"] = pdl

    with Timer("Session H/L computation"):
        ssh, ssl_ = _session_hl(h, lo, hour, minute)
        cache["session_high"] = ssh
        cache["session_low"] = ssl_

    with Timer("Swing High/Low computation"):
        lb = config.SWING_LOOKBACK
        cache["swing_high"] = _swing_high(h, lb)
        cache["swing_low"] = _swing_low(lo, lb)

    with Timer("BOS/CHOCH computation"):
        bos_up, bos_down, choch_up, choch_down = _bos_choch(
            c, cache["swing_high"], cache["swing_low"]
        )
        cache["bos_up"] = bos_up.astype(np.float64)
        cache["bos_down"] = bos_down.astype(np.float64)
        cache["choch_up"] = choch_up.astype(np.float64)
        cache["choch_down"] = choch_down.astype(np.float64)

    with Timer("Liquidity sweep computation"):
        sweep_h, sweep_l = _liquidity_sweep(
            h, lo, c, cache["swing_high"], cache["swing_low"]
        )
        cache["sweep_high"] = sweep_h.astype(np.float64)
        cache["sweep_low"] = sweep_l.astype(np.float64)

    logger.info("All indicators precomputed: %d arrays, %d bars each", len(cache), n)

    return cache
