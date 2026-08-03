"""
Central configuration for the NIFTY Quantitative Research Platform.
All paths, parameter grids, scoring weights, and optimization settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Paths ──────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

DATA_FILES = {
    "1m": DATA_DIR / "NIFTY_1m.csv",
    "5m": DATA_DIR / "NIFTY_5m.csv",
    "15m": DATA_DIR / "NIFTY_15m.csv",
    "1h": DATA_DIR / "NIFTY_1h.csv",
}

# ── Date Splits ────────────────────────────────────────────────────────────────

TRAIN_START = "2015-01-01"
TRAIN_END = "2022-12-31"
VALIDATION_START = "2023-01-01"
VALIDATION_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-12-31"

# ── Session Timing (IST) ──────────────────────────────────────────────────────

MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30

# ── Trading Costs ─────────────────────────────────────────────────────────────

COMMISSION_PER_TRADE = 0.0  # flat per-side in points
SLIPPAGE_POINTS = 0.5  # one-side slippage in index points
INITIAL_CAPITAL = 100_000.0
DEFAULT_RISK_PER_TRADE = 0.01  # 1% of capital

# ── Indicator Periods ─────────────────────────────────────────────────────────

EMA_PERIODS = list(range(5, 201))  # 5 to 200
SMA_PERIODS = [10, 20, 50, 100, 200]
RSI_PERIODS = [7, 14, 21]
ADX_PERIOD = 14
ATR_PERIODS = [7, 14, 21]
CCI_PERIODS = [14, 20]
STOCH_PERIODS = [14]
MACD_PARAMS = [(12, 26, 9)]
BB_PARAMS = [(20, 2.0)]
KELTNER_PARAMS = [(20, 1.5)]
DONCHIAN_PERIODS = [20]
SUPERTREND_PARAMS = [(10, 3.0), (10, 2.0), (7, 3.0)]
ICHIMOKU_PARAMS = [(9, 26, 52)]
SWING_LOOKBACK = 5

# ── Strategy Parameter Space ──────────────────────────────────────────────────


@dataclass
class ParameterSpace:
    """Defines the search space for strategy optimization."""

    # Trend filter
    fast_ema: list[int] = field(
        default_factory=lambda: [5, 8, 10, 13, 15, 20, 25, 30]
    )
    slow_ema: list[int] = field(
        default_factory=lambda: [30, 40, 50, 75, 100, 150, 200]
    )

    # Entry conditions
    rsi_period: list[int] = field(default_factory=lambda: [7, 14, 21])
    rsi_buy_threshold: list[int] = field(
        default_factory=lambda: [45, 50, 55, 60]
    )
    rsi_sell_threshold: list[int] = field(
        default_factory=lambda: [40, 45, 50, 55]
    )

    # ADX filter
    adx_threshold: list[int] = field(
        default_factory=lambda: [15, 20, 25, 30]
    )

    # Entry type
    entry_type: list[str] = field(
        default_factory=lambda: [
            "ema_cross",
            "rsi_trend",
            "supertrend",
            "bollinger_breakout",
            "keltner_breakout",
            "cci_reversal",
            "stoch_cross",
            "bos",
            "macd_cross",
        ]
    )

    # Direction
    direction: list[str] = field(
        default_factory=lambda: ["both", "long_only", "short_only"]
    )

    # Stop loss
    sl_type: list[str] = field(
        default_factory=lambda: ["atr", "swing", "fixed_points"]
    )
    atr_sl_mult: list[float] = field(
        default_factory=lambda: [1.0, 1.5, 2.0, 2.5, 3.0]
    )
    fixed_sl_points: list[float] = field(
        default_factory=lambda: [20.0, 30.0, 50.0, 75.0, 100.0]
    )

    # Take profit
    tp_type: list[str] = field(
        default_factory=lambda: ["rr", "atr", "fixed_points"]
    )
    rr_ratio: list[float] = field(
        default_factory=lambda: [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    )
    atr_tp_mult: list[float] = field(
        default_factory=lambda: [2.0, 3.0, 4.0, 5.0]
    )
    fixed_tp_points: list[float] = field(
        default_factory=lambda: [30.0, 50.0, 75.0, 100.0, 150.0]
    )

    # Trailing stop
    use_trailing: list[bool] = field(
        default_factory=lambda: [False, True]
    )
    trail_atr_mult: list[float] = field(
        default_factory=lambda: [1.5, 2.0, 2.5]
    )

    # Break-even
    use_breakeven: list[bool] = field(
        default_factory=lambda: [False, True]
    )
    breakeven_trigger_rr: list[float] = field(
        default_factory=lambda: [0.5, 1.0, 1.5]
    )

    # Time exit
    max_bars_in_trade: list[int] = field(
        default_factory=lambda: [0, 10, 20, 50, 100]
    )  # 0 = disabled

    # Session filter
    session_filter: list[str] = field(
        default_factory=lambda: ["none", "morning", "afternoon"]
    )  # none = all day


# ── Default Parameter Space Instance ──────────────────────────────────────────

PARAM_SPACE = ParameterSpace()

# ── Scoring Weights (robustness score) ────────────────────────────────────────

SCORING_WEIGHTS: dict[str, float] = {
    "profit_factor": 0.20,
    "win_rate": 0.10,
    "max_drawdown": 0.15,
    "trade_count": 0.05,
    "expectancy": 0.15,
    "walk_forward_efficiency": 0.20,
    "stability": 0.15,
}

# ── Validation Thresholds ─────────────────────────────────────────────────────

MIN_TRADE_COUNT = 50
MIN_PROFIT_FACTOR = 1.2
MAX_DRAWDOWN_PCT = 30.0  # reject if DD > 30%
MIN_WIN_RATE = 35.0
MAX_WIN_RATE_DROP = 15.0  # reject if val WR drops >15pp vs train
MAX_PF_DROP_RATIO = 0.5  # reject if val PF < 50% of train PF
MIN_EXPECTANCY = 0.5  # minimum points per trade

# ── Optimizer Settings ────────────────────────────────────────────────────────

OPTIMIZER_CHECKPOINT_EVERY = 500  # save every N evaluations
RANDOM_SEARCH_ITERATIONS = 50_000
GA_POPULATION_SIZE = 200
GA_GENERATIONS = 100
GA_CROSSOVER_PROB = 0.7
GA_MUTATION_PROB = 0.2
GA_TOURNAMENT_SIZE = 5
BAYESIAN_N_TRIALS = 10_000
TOP_N_STRATEGIES = 100

# ── Walk Forward Settings ─────────────────────────────────────────────────────

WF_TRAIN_BARS_RATIO = 0.7  # 70% train, 30% test in each window
WF_N_WINDOWS = 5
WF_MIN_EFFICIENCY = 0.5  # reject if WF efficiency < 0.5

# ── Monte Carlo Settings ──────────────────────────────────────────────────────

MC_N_SIMULATIONS = 1_000
MC_CONFIDENCE_LEVEL = 0.95

# ── Logging ───────────────────────────────────────────────────────────────────

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# ── Ensure directories exist ─────────────────────────────────────────────────

for d in [RESULTS_DIR, LOGS_DIR, CHECKPOINT_DIR]:
    d.mkdir(parents=True, exist_ok=True)