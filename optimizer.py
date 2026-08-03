"""
Multi-method optimizer with parallel execution, checkpointing, and resume.
Supports Grid Search, Random Search, Genetic Algorithm, and Bayesian Optimization.
"""

import hashlib
import itertools
import multiprocessing as mp
import random
import time
from functools import partial
from typing import Any

import numpy as np
from tqdm import tqdm

import config
from backtest import run_backtest
from strategy import StrategyParams
from utils import (
    logger,
    param_key,
    save_checkpoint,
    load_checkpoint,
    save_results_csv,
    compute_robustness_score,
    Timer,
)


# ═══════════════════════════════════════════════════════════════════════════════
# PARAMETER SPACE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def _build_param_grid(space: config.ParameterSpace) -> list[dict[str, Any]]:
    """Build exhaustive grid of parameter combinations with constraints."""
    combos = []

    for entry_type in space.entry_type:
        for fast in space.fast_ema:
            for slow in space.slow_ema:
                if fast >= slow:
                    continue
                for rsi_p in space.rsi_period:
                    for rsi_buy in space.rsi_buy_threshold:
                        for rsi_sell in space.rsi_sell_threshold:
                            if rsi_sell >= rsi_buy:
                                continue
                            for adx_t in space.adx_threshold:
                                for direction in space.direction:
                                    for sl_type in space.sl_type:
                                        sl_vals = (
                                            space.atr_sl_mult if sl_type == "atr"
                                            else space.fixed_sl_points if sl_type == "fixed_points"
                                            else [2.0]
                                        )
                                        for sl_val in sl_vals:
                                            for tp_type in space.tp_type:
                                                tp_vals = (
                                                    space.rr_ratio if tp_type == "rr"
                                                    else space.atr_tp_mult if tp_type == "atr"
                                                    else space.fixed_tp_points
                                                )
                                                for tp_val in tp_vals:
                                                    d = {
                                                        "entry_type": entry_type,
                                                        "fast_ema": fast,
                                                        "slow_ema": slow,
                                                        "rsi_period": rsi_p,
                                                        "rsi_buy_threshold": rsi_buy,
                                                        "rsi_sell_threshold": rsi_sell,
                                                        "adx_threshold": adx_t,
                                                        "direction": direction,
                                                        "sl_type": sl_type,
                                                        "atr_sl_mult": sl_val if sl_type == "atr" else 2.0,
                                                        "fixed_sl_points": sl_val if sl_type == "fixed_points" else 50.0,
                                                        "tp_type": tp_type,
                                                        "rr_ratio": tp_val if tp_type == "rr" else 2.0,
                                                        "atr_tp_mult": tp_val if tp_type == "atr" else 3.0,
                                                        "fixed_tp_points": tp_val if tp_type == "fixed_points" else 100.0,
                                                        "use_trailing": False,
                                                        "trail_atr_mult": 2.0,
                                                        "use_breakeven": False,
                                                        "breakeven_trigger_rr": 1.0,
                                                        "max_bars_in_trade": 0,
                                                        "session_filter": "none",
                                                    }
                                                    combos.append(d)

    return combos


def _random_params(space: config.ParameterSpace) -> dict[str, Any]:
    """Sample one random parameter set from the space."""
    fast = random.choice(space.fast_ema)
    slow = random.choice([s for s in space.slow_ema if s > fast])
    if not slow:
        slow = max(space.slow_ema)

    rsi_buy = random.choice(space.rsi_buy_threshold)
    rsi_sell = random.choice([s for s in space.rsi_sell_threshold if s < rsi_buy])
    if not rsi_sell:
        rsi_sell = min(space.rsi_sell_threshold)

    sl_type = random.choice(space.sl_type)
    tp_type = random.choice(space.tp_type)

    return {
        "entry_type": random.choice(space.entry_type),
        "fast_ema": fast,
        "slow_ema": slow,
        "rsi_period": random.choice(space.rsi_period),
        "rsi_buy_threshold": rsi_buy,
        "rsi_sell_threshold": rsi_sell,
        "adx_threshold": random.choice(space.adx_threshold),
        "direction": random.choice(space.direction),
        "sl_type": sl_type,
        "atr_sl_mult": random.choice(space.atr_sl_mult) if sl_type == "atr" else 2.0,
        "fixed_sl_points": random.choice(space.fixed_sl_points) if sl_type == "fixed_points" else 50.0,
        "tp_type": tp_type,
        "rr_ratio": random.choice(space.rr_ratio) if tp_type == "rr" else 2.0,
        "atr_tp_mult": random.choice(space.atr_tp_mult) if tp_type == "atr" else 3.0,
        "fixed_tp_points": random.choice(space.fixed_tp_points) if tp_type == "fixed_points" else 100.0,
        "use_trailing": random.choice(space.use_trailing),
        "trail_atr_mult": random.choice(space.trail_atr_mult),
        "use_breakeven": random.choice(space.use_breakeven),
        "breakeven_trigger_rr": random.choice(space.breakeven_trigger_rr),
        "max_bars_in_trade": random.choice(space.max_bars_in_trade),
        "session_filter": random.choice(space.session_filter),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER FUNCTION (runs in separate process)
# ═══════════════════════════════════════════════════════════════════════════════

_worker_cache: dict[str, np.ndarray] | None = None


def _init_worker(cache_dict: dict[str, np.ndarray]) -> None:
    """Initialize worker process with shared indicator cache."""
    global _worker_cache
    _worker_cache = cache_dict


def _evaluate_params(params_dict: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single parameter set. Runs in worker process."""
    global _worker_cache
    assert _worker_cache is not None

    params = StrategyParams.from_dict(params_dict)
    result = run_backtest(_worker_cache, params)
    result["param_hash"] = param_key(params_dict)
    result["robustness_score"] = compute_robustness_score(result)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# GRID SEARCH
# ═══════════════════════════════════════════════════════════════════════════════


def grid_search(
    cache: dict[str, np.ndarray],
    space: config.ParameterSpace | None = None,
    run_id: str = "grid",
    n_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Exhaustive grid search over parameter space."""
    if space is None:
        space = config.PARAM_SPACE

    all_combos = _build_param_grid(space)
    total = len(all_combos)
    logger.info("Grid search: %d total combinations", total)

    return _parallel_evaluate(cache, all_combos, run_id, n_workers, "Grid Search")


# ═══════════════════════════════════════════════════════════════════════════════
# RANDOM SEARCH
# ═══════════════════════════════════════════════════════════════════════════════


def random_search(
    cache: dict[str, np.ndarray],
    n_iterations: int = config.RANDOM_SEARCH_ITERATIONS,
    space: config.ParameterSpace | None = None,
    run_id: str = "random",
    n_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Random sampling from parameter space."""
    if space is None:
        space = config.PARAM_SPACE

    seen_keys: set[str] = set()
    combos: list[dict[str, Any]] = []

    while len(combos) < n_iterations:
        p = _random_params(space)
        pk = param_key(p)
        if pk not in seen_keys:
            seen_keys.add(pk)
            combos.append(p)

    logger.info("Random search: %d unique combinations", len(combos))

    return _parallel_evaluate(cache, combos, run_id, n_workers, "Random Search")


# ═══════════════════════════════════════════════════════════════════════════════
# GENETIC ALGORITHM
# ═══════════════════════════════════════════════════════════════════════════════


def genetic_search(
    cache: dict[str, np.ndarray],
    space: config.ParameterSpace | None = None,
    run_id: str = "ga",
    n_workers: int | None = None,
    pop_size: int = config.GA_POPULATION_SIZE,
    n_generations: int = config.GA_GENERATIONS,
    cx_prob: float = config.GA_CROSSOVER_PROB,
    mut_prob: float = config.GA_MUTATION_PROB,
    tournament_size: int = config.GA_TOURNAMENT_SIZE,
) -> list[dict[str, Any]]:
    """Genetic Algorithm optimization."""
    from deap import base, creator, tools

    if space is None:
        space = config.PARAM_SPACE

    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    # DEAP setup
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", dict, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("individual", lambda: creator.Individual(_random_params(space)))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def _eval_individual(ind: dict) -> tuple[float]:
        params = StrategyParams.from_dict(ind)
        result = run_backtest(cache, params)
        score = compute_robustness_score(result)
        ind.update(result)
        ind["robustness_score"] = score
        ind["param_hash"] = param_key(dict(ind))
        return (score,)

    toolbox.register("evaluate", _eval_individual)
    toolbox.register("mate", _cx_params, space=space)
    toolbox.register("mutate", _mut_params, space=space, mut_prob=0.3)
    toolbox.register("select", tools.selTournament, tournsize=tournament_size)

    all_results: list[dict[str, Any]] = []

    # Check for checkpoint
    cp_data = load_checkpoint(run_id)
    start_gen = 0
    if cp_data is not None:
        all_results, _, meta = cp_data
        start_gen = meta.get("generation", 0)
        logger.info("Resuming GA from generation %d", start_gen)

    pop = toolbox.population(n=pop_size)

    logger.info(
        "GA: pop=%d, gens=%d, cx=%.2f, mut=%.2f",
        pop_size, n_generations, cx_prob, mut_prob,
    )

    for gen in tqdm(range(start_gen, n_generations), desc="GA Generations", initial=start_gen, total=n_generations):
        # Evaluate
        fitnesses = list(map(toolbox.evaluate, pop))
        for ind, fit in zip(pop, fitnesses):
            ind.fitness.values = fit

        # Record
        for ind in pop:
            clean = {k: v for k, v in ind.items() if not k.startswith("fitness")}
            all_results.append(clean)

        # Select + breed
        offspring = toolbox.select(pop, len(pop))
        offspring = [creator.Individual(dict(o)) for o in offspring]

        for i in range(0, len(offspring) - 1, 2):
            if random.random() < cx_prob:
                toolbox.mate(offspring[i], offspring[i + 1])
                del offspring[i].fitness.values
                del offspring[i + 1].fitness.values

        for ind in offspring:
            if random.random() < mut_prob:
                toolbox.mutate(ind)
                del ind.fitness.values

        pop[:] = offspring

        # Checkpoint
        if (gen + 1) % 10 == 0:
            save_checkpoint(
                run_id, all_results, set(),
                {"generation": gen + 1},
            )

    # Final save
    save_checkpoint(run_id, all_results, set(), {"generation": n_generations})
    save_results_csv(all_results, f"{run_id}_results.csv")

    return sorted(all_results, key=lambda x: x.get("robustness_score", 0), reverse=True)


def _cx_params(ind1: dict, ind2: dict, space: config.ParameterSpace) -> tuple[dict, dict]:
    """Crossover: uniform swap of parameter values."""
    keys = [
        "entry_type", "fast_ema", "slow_ema", "rsi_period",
        "rsi_buy_threshold", "rsi_sell_threshold", "adx_threshold",
        "direction", "sl_type", "atr_sl_mult", "tp_type", "rr_ratio",
        "use_trailing", "use_breakeven", "max_bars_in_trade", "session_filter",
    ]
    for k in keys:
        if random.random() < 0.5:
            if k in ind1 and k in ind2:
                ind1[k], ind2[k] = ind2[k], ind1[k]

    # Fix constraints
    if ind1.get("fast_ema", 0) >= ind1.get("slow_ema", 999):
        ind1["slow_ema"] = max(space.slow_ema)
    if ind2.get("fast_ema", 0) >= ind2.get("slow_ema", 999):
        ind2["slow_ema"] = max(space.slow_ema)

    return ind1, ind2


def _mut_params(ind: dict, space: config.ParameterSpace, mut_prob: float = 0.3) -> tuple[dict]:
    """Mutation: randomly replace parameter values."""
    if random.random() < mut_prob:
        ind["entry_type"] = random.choice(space.entry_type)
    if random.random() < mut_prob:
        ind["fast_ema"] = random.choice(space.fast_ema)
    if random.random() < mut_prob:
        ind["slow_ema"] = random.choice([s for s in space.slow_ema if s > ind.get("fast_ema", 5)])
    if random.random() < mut_prob:
        ind["rsi_buy_threshold"] = random.choice(space.rsi_buy_threshold)
    if random.random() < mut_prob:
        ind["rsi_sell_threshold"] = random.choice(
            [s for s in space.rsi_sell_threshold if s < ind.get("rsi_buy_threshold", 60)]
        )
    if random.random() < mut_prob:
        ind["adx_threshold"] = random.choice(space.adx_threshold)
    if random.random() < mut_prob:
        ind["sl_type"] = random.choice(space.sl_type)
    if random.random() < mut_prob:
        ind["atr_sl_mult"] = random.choice(space.atr_sl_mult)
    if random.random() < mut_prob:
        ind["rr_ratio"] = random.choice(space.rr_ratio)
    if random.random() < mut_prob:
        ind["use_trailing"] = random.choice(space.use_trailing)
    if random.random() < mut_prob:
        ind["max_bars_in_trade"] = random.choice(space.max_bars_in_trade)
    if random.random() < mut_prob:
        ind["session_filter"] = random.choice(space.session_filter)

    return (ind,)


# ═══════════════════════════════════════════════════════════════════════════════
# BAYESIAN OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════════


def bayesian_search(
    cache: dict[str, np.ndarray],
    space: config.ParameterSpace | None = None,
    run_id: str = "bayesian",
    n_trials: int = config.BAYESIAN_N_TRIALS,
) -> list[dict[str, Any]]:
    """Bayesian optimization using Optuna TPE sampler."""
    import optuna
    from optuna.samplers import TPESampler

    if space is None:
        space = config.PARAM_SPACE

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    all_results: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        fast = trial.suggest_categorical("fast_ema", space.fast_ema)
        slow_choices = [s for s in space.slow_ema if s > fast]
        if not slow_choices:
            return 0.0
        slow = trial.suggest_categorical("slow_ema", slow_choices)

        rsi_buy = trial.suggest_categorical("rsi_buy_threshold", space.rsi_buy_threshold)
        rsi_sell_choices = [s for s in space.rsi_sell_threshold if s < rsi_buy]
        if not rsi_sell_choices:
            return 0.0
        rsi_sell = trial.suggest_categorical("rsi_sell_threshold", rsi_sell_choices)

        sl_type = trial.suggest_categorical("sl_type", space.sl_type)
        tp_type = trial.suggest_categorical("tp_type", space.tp_type)

        params_dict = {
            "entry_type": trial.suggest_categorical("entry_type", space.entry_type),
            "fast_ema": fast,
            "slow_ema": slow,
            "rsi_period": trial.suggest_categorical("rsi_period", space.rsi_period),
            "rsi_buy_threshold": rsi_buy,
            "rsi_sell_threshold": rsi_sell,
            "adx_threshold": trial.suggest_categorical("adx_threshold", space.adx_threshold),
            "direction": trial.suggest_categorical("direction", space.direction),
            "sl_type": sl_type,
            "atr_sl_mult": trial.suggest_categorical("atr_sl_mult", space.atr_sl_mult) if sl_type == "atr" else 2.0,
            "fixed_sl_points": trial.suggest_categorical("fixed_sl_points", space.fixed_sl_points) if sl_type == "fixed_points" else 50.0,
            "tp_type": tp_type,
            "rr_ratio": trial.suggest_categorical("rr_ratio", space.rr_ratio) if tp_type == "rr" else 2.0,
            "atr_tp_mult": trial.suggest_categorical("atr_tp_mult", space.atr_tp_mult) if tp_type == "atr" else 3.0,
            "fixed_tp_points": trial.suggest_categorical("fixed_tp_points", space.fixed_tp_points) if tp_type == "fixed_points" else 100.0,
            "use_trailing": trial.suggest_categorical("use_trailing", [False, True]),
            "trail_atr_mult": trial.suggest_categorical("trail_atr_mult", space.trail_atr_mult),
            "use_breakeven": trial.suggest_categorical("use_breakeven", [False, True]),
            "breakeven_trigger_rr": trial.suggest_categorical("breakeven_trigger_rr", space.breakeven_trigger_rr),
            "max_bars_in_trade": trial.suggest_categorical("max_bars_in_trade", space.max_bars_in_trade),
            "session_filter": trial.suggest_categorical("session_filter", space.session_filter),
        }

        params = StrategyParams.from_dict(params_dict)
        result = run_backtest(cache, params)
        score = compute_robustness_score(result)
        result["robustness_score"] = score
        result["param_hash"] = param_key(params_dict)
        all_results.append(result)

        # Periodic checkpoint
        if len(all_results) % config.OPTIMIZER_CHECKPOINT_EVERY == 0:
            save_checkpoint(run_id, all_results, set(), {"trials": len(all_results)})

        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
    )

    logger.info("Bayesian search: %d trials", n_trials)

    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=True,
    )

    save_checkpoint(run_id, all_results, set(), {"trials": n_trials})
    save_results_csv(all_results, f"{run_id}_results.csv")

    return sorted(all_results, key=lambda x: x.get("robustness_score", 0), reverse=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PARALLEL EVALUATION ENGINE (used by grid + random)
# ═══════════════════════════════════════════════════════════════════════════════


def _parallel_evaluate(
    cache: dict[str, np.ndarray],
    param_combos: list[dict[str, Any]],
    run_id: str,
    n_workers: int | None,
    label: str,
) -> list[dict[str, Any]]:
    """Evaluate parameter combos in parallel with checkpointing + resume."""
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    # Check for existing checkpoint
    results: list[dict[str, Any]] = []
    evaluated_keys: set[str] = set()
    cp_data = load_checkpoint(run_id)
    if cp_data is not None:
        results, evaluated_keys, _ = cp_data
        logger.info("Resumed: %d already evaluated", len(evaluated_keys))

    # Filter out already-evaluated combos
    remaining = [
        p for p in param_combos if param_key(p) not in evaluated_keys
    ]
    logger.info(
        "%s: %d remaining (of %d total), %d workers",
        label, len(remaining), len(param_combos), n_workers,
    )

    if not remaining:
        return sorted(results, key=lambda x: x.get("robustness_score", 0), reverse=True)

    checkpoint_every = config.OPTIMIZER_CHECKPOINT_EVERY
    batch_count = 0

    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(cache,),
    ) as pool:
        with tqdm(total=len(remaining), desc=label, initial=0) as pbar:
            for result in pool.imap_unordered(_evaluate_params, remaining, chunksize=8):
                results.append(result)
                pk = result.get("param_hash", "")
                if pk:
                    evaluated_keys.add(pk)

                batch_count += 1
                pbar.update(1)

                if batch_count % checkpoint_every == 0:
                    save_checkpoint(run_id, results, evaluated_keys)

    # Final save
    save_checkpoint(run_id, results, evaluated_keys)
    save_results_csv(results, f"{run_id}_results.csv")

    return sorted(results, key=lambda x: x.get("robustness_score", 0), reverse=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TOP RESULTS
# ═══════════════════════════════════════════════════════════════════════════════


def get_top_strategies(
    results: list[dict[str, Any]],
    top_n: int = config.TOP_N_STRATEGIES,
) -> list[dict[str, Any]]:
    """Return top N strategies by robustness score, filtered by minimum requirements."""
    filtered = [
        r for r in results
        if r.get("trade_count", 0) >= config.MIN_TRADE_COUNT
        and r.get("profit_factor", 0) >= config.MIN_PROFIT_FACTOR
        and r.get("max_drawdown_pct", 100) <= config.MAX_DRAWDOWN_PCT
        and r.get("win_rate", 0) >= config.MIN_WIN_RATE
    ]

    sorted_results = sorted(
        filtered,
        key=lambda x: x.get("robustness_score", 0),
        reverse=True,
    )

    return sorted_results[:top_n]