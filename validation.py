"""
Out-of-sample validation pipeline.
Runs top strategies on validation and test sets, rejects overfitted ones,
computes robustness scores with OOS performance factored in.
"""

from typing import Any

import numpy as np

import config
from backtest import run_backtest
from strategy import StrategyParams
from utils import (
    logger,
    compute_robustness_score,
    save_results_csv,
    Timer,
)


def validate_strategy(
    train_cache: dict[str, np.ndarray],
    val_cache: dict[str, np.ndarray],
    test_cache: dict[str, np.ndarray],
    params_dict: dict[str, Any],
) -> dict[str, Any]:
    """
    Run a strategy on train/val/test splits.
    Returns combined result with all three sets' metrics + pass/fail flags.
    """
    params = StrategyParams.from_dict(params_dict)

    train_result = run_backtest(train_cache, params)
    val_result = run_backtest(val_cache, params)
    test_result = run_backtest(test_cache, params)

    # Prefix metrics
    combined: dict[str, Any] = {}

    # Copy param fields
    for k, v in params.to_dict().items():
        combined[k] = v

    # Training metrics
    for k, v in train_result.items():
        if k not in combined:
            combined[f"train_{k}"] = v

    # Validation metrics
    for k, v in val_result.items():
        if k not in params.to_dict():
            combined[f"val_{k}"] = v

    # Test metrics
    for k, v in test_result.items():
        if k not in params.to_dict():
            combined[f"test_{k}"] = v

    # ── Rejection criteria ────────────────────────────────────────────────
    rejection_reasons: list[str] = []

    # 1. Minimum trade count in validation
    val_trades = val_result.get("trade_count", 0)
    if val_trades < config.MIN_TRADE_COUNT // 2:  # Lower threshold for shorter period
        rejection_reasons.append(
            f"val_trades={val_trades} < {config.MIN_TRADE_COUNT // 2}"
        )

    # 2. Validation profit factor
    val_pf = val_result.get("profit_factor", 0)
    if val_pf < 1.0:
        rejection_reasons.append(f"val_pf={val_pf:.2f} < 1.0")

    # 3. Win rate drop
    train_wr = train_result.get("win_rate", 0)
    val_wr = val_result.get("win_rate", 0)
    wr_drop = train_wr - val_wr
    if wr_drop > config.MAX_WIN_RATE_DROP:
        rejection_reasons.append(
            f"wr_drop={wr_drop:.1f}pp (train={train_wr:.1f}, val={val_wr:.1f})"
        )

    # 4. Profit factor drop
    train_pf = train_result.get("profit_factor", 0)
    if train_pf > 0 and val_pf < train_pf * config.MAX_PF_DROP_RATIO:
        rejection_reasons.append(
            f"val_pf={val_pf:.2f} < {config.MAX_PF_DROP_RATIO*100:.0f}% of train_pf={train_pf:.2f}"
        )

    # 5. Validation drawdown
    val_dd = val_result.get("max_drawdown_pct", 100)
    if val_dd > config.MAX_DRAWDOWN_PCT:
        rejection_reasons.append(f"val_dd={val_dd:.1f}% > {config.MAX_DRAWDOWN_PCT}%")

    # 6. Minimum expectancy
    val_exp = val_result.get("expectancy", 0)
    if val_exp < config.MIN_EXPECTANCY:
        rejection_reasons.append(f"val_expectancy={val_exp:.2f} < {config.MIN_EXPECTANCY}")

    combined["passed_validation"] = len(rejection_reasons) == 0
    combined["rejection_reasons"] = "; ".join(rejection_reasons) if rejection_reasons else "none"

    # ── Composite score incorporating OOS performance ─────────────────────
    # Blend train and validation metrics for robustness score
    blended_metrics = {
        "profit_factor": (train_pf + val_pf) / 2.0,
        "win_rate": (train_wr + val_wr) / 2.0,
        "max_drawdown_pct": max(
            train_result.get("max_drawdown_pct", 0),
            val_dd,
        ),
        "trade_count": train_result.get("trade_count", 0) + val_trades,
        "expectancy": (
            train_result.get("expectancy", 0) + val_exp
        ) / 2.0,
        "walk_forward_efficiency": 0.0,  # Filled later by walkforward
        "stability": (
            train_result.get("stability", 0) + val_result.get("stability", 0)
        ) / 2.0,
    }

    combined["robustness_score"] = compute_robustness_score(blended_metrics)

    # Consistency ratio: how much of train performance survives in validation
    if train_pf > 0:
        combined["pf_consistency"] = round(val_pf / train_pf, 4)
    else:
        combined["pf_consistency"] = 0.0

    if train_wr > 0:
        combined["wr_consistency"] = round(val_wr / train_wr, 4)
    else:
        combined["wr_consistency"] = 0.0

    return combined


def validate_top_strategies(
    train_cache: dict[str, np.ndarray],
    val_cache: dict[str, np.ndarray],
    test_cache: dict[str, np.ndarray],
    top_strategies: list[dict[str, Any]],
    save_csv: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Validate a list of top strategies from optimization.
    Returns (passed, rejected) lists.
    """
    passed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    logger.info("Validating %d strategies on OOS data...", len(top_strategies))

    for i, strat in enumerate(top_strategies):
        result = validate_strategy(train_cache, val_cache, test_cache, strat)

        if result["passed_validation"]:
            passed.append(result)
        else:
            rejected.append(result)

        if (i + 1) % 10 == 0:
            logger.info(
                "Validated %d/%d | Passed: %d | Rejected: %d",
                i + 1, len(top_strategies), len(passed), len(rejected),
            )

    logger.info(
        "Validation complete: %d passed, %d rejected (%.1f%% pass rate)",
        len(passed),
        len(rejected),
        100.0 * len(passed) / max(len(top_strategies), 1),
    )

    # Sort by robustness
    passed.sort(key=lambda x: x.get("robustness_score", 0), reverse=True)
    rejected.sort(key=lambda x: x.get("robustness_score", 0), reverse=True)

    if save_csv:
        if passed:
            save_results_csv(passed, "validated_passed.csv")
        if rejected:
            save_results_csv(rejected, "validated_rejected.csv")

    return passed, rejected


def compute_validation_summary(
    passed: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute summary statistics for the validation run."""
    total = len(passed) + len(rejected)

    summary = {
        "total_tested": total,
        "passed": len(passed),
        "rejected": len(rejected),
        "pass_rate_pct": round(100.0 * len(passed) / max(total, 1), 1),
    }

    if passed:
        scores = [s.get("robustness_score", 0) for s in passed]
        summary["best_score"] = round(max(scores), 6)
        summary["avg_score"] = round(float(np.mean(scores)), 6)
        summary["median_score"] = round(float(np.median(scores)), 6)

        pf_vals = [s.get("val_profit_factor", 0) for s in passed]
        summary["avg_val_pf"] = round(float(np.mean(pf_vals)), 4)

        wr_vals = [s.get("val_win_rate", 0) for s in passed]
        summary["avg_val_wr"] = round(float(np.mean(wr_vals)), 2)

        consistency_vals = [s.get("pf_consistency", 0) for s in passed]
        summary["avg_pf_consistency"] = round(float(np.mean(consistency_vals)), 4)

    if rejected:
        reasons: dict[str, int] = {}
        for r in rejected:
            for reason in r.get("rejection_reasons", "").split("; "):
                tag = reason.split("=")[0] if "=" in reason else reason
                reasons[tag] = reasons.get(tag, 0) + 1
        summary["rejection_breakdown"] = reasons

    return summary
