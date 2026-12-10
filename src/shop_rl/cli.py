from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from lab08_core import (
    ShopParams,
    compare_strategies,
    day_outcome,
    evaluate_policy,
    greedy_policy,
    legal_mask,
    run_value_iteration,
)
from shop_rl.rl import bellman_backup, choose_action, q_update
from shop_rl.storage import CheckpointError, load_checkpoint, save_checkpoint


def _train_q_steps(
    *,
    params: ShopParams,
    gamma: float,
    q_table: np.ndarray,
    rng: np.random.Generator,
    start_day: int,
    extra_days: int,
    alpha: float,
    alpha_half_life: float,
    epsilon: float,
) -> int:
    mask = legal_mask(params)
    stock = params.max_stock // 2
    demands = np.arange(len(params.demand_probs))

    for step in range(start_day, start_day + extra_days):
        lr = alpha * (0.5 ** (step / alpha_half_life)) if alpha_half_life > 0 else alpha
        action = choose_action(q_table, stock, epsilon, mask, rng)
        demand = int(rng.choice(demands, p=params.demand_probs))
        outcome = day_outcome(params, stock, action, demand)
        q_update(q_table, stock, action, outcome.reward, outcome.end_stock, lr, gamma, mask)
        stock = outcome.end_stock

    return start_day + extra_days


def cmd_train(args: argparse.Namespace) -> int:
    if args.days <= 0:
        print("Error: --days must be positive", file=sys.stderr)
        return 2
    if args.fee < 0:
        print("Error: --fee cannot be negative", file=sys.stderr)
        return 2

    params = ShopParams(order_fee=args.fee)
    mask = legal_mask(params)
    q_table = np.full(mask.shape, -np.inf, dtype=np.float64)
    q_table[mask] = 0.0

    rng = np.random.default_rng(args.seed)
    total_days = _train_q_steps(
        params=params,
        gamma=args.gamma,
        q_table=q_table,
        rng=rng,
        start_day=0,
        extra_days=args.days,
        alpha=args.alpha,
        alpha_half_life=args.alpha_half_life,
        epsilon=args.epsilon,
    )

    save_checkpoint(
        args.checkpoint,
        params=params,
        gamma=args.gamma,
        seed=args.seed,
        alpha=args.alpha,
        alpha_half_life=args.alpha_half_life,
        epsilon=args.epsilon,
        days_trained=total_days,
        q_table=q_table,
        rng_state=rng.bit_generator.state,
    )
    print(f"Trained {total_days} days (fee={params.order_fee}, seed={args.seed}) -> {args.checkpoint}")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    if args.days <= 0:
        print("Error: --days must be positive", file=sys.stderr)
        return 2

    try:
        state = load_checkpoint(args.checkpoint)
    except CheckpointError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    rng = np.random.default_rng(state["seed"])
    rng.bit_generator.state = state["rng_state"]

    total_days = _train_q_steps(
        params=state["params"],
        gamma=state["gamma"],
        q_table=state["q_table"],
        rng=rng,
        start_day=state["days_trained"],
        extra_days=args.days,
        alpha=state["alpha"],
        alpha_half_life=state["alpha_half_life"],
        epsilon=state["epsilon"],
    )

    save_checkpoint(
        args.checkpoint,
        params=state["params"],
        gamma=state["gamma"],
        seed=state["seed"],
        alpha=state["alpha"],
        alpha_half_life=state["alpha_half_life"],
        epsilon=state["epsilon"],
        days_trained=total_days,
        q_table=state["q_table"],
        rng_state=rng.bit_generator.state,
    )
    print(f"Resumed to {total_days} total days -> {args.checkpoint}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        state = load_checkpoint(args.checkpoint)
    except CheckpointError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    params: ShopParams = state["params"]
    gamma: float = state["gamma"]
    q_table: np.ndarray = state["q_table"]

    q_policy = greedy_policy(q_table)
    q_val = evaluate_policy(params, q_policy, gamma)

    vi_res = run_value_iteration(params, gamma, bellman_backup)
    vi_val = evaluate_policy(params, vi_res.policy, gamma)

    comp = compare_strategies(
        params,
        gamma,
        backup=bellman_backup,
        choose_action=choose_action,
        update=q_update,
        q_steps=max(state["days_trained"], 500),
        seeds=(0, 1, 2),
    )

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Days trained: {state['days_trained']} | order_fee: {params.order_fee} | gamma: {gamma}")
    print(f"Q-learning policy value (mean discounted): {float(np.mean(q_val)):.3f}")
    print(f"Value Iteration optimal value (mean discounted): {float(np.mean(vi_val)):.3f}")
    print(f"Learned policy (stock -> order): {q_policy.tolist()}")
    print(f"Optimal VI policy (stock -> order): {vi_res.policy.tolist()}")
    print(f"Benchmark VI iterations: {vi_res.iterations} (seeds evaluated: {len(comp.q_runs)})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shop-rl", description="Perishable shop RL inventory CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a fresh Q-learning agent and save checkpoint")
    p_train.add_argument("--checkpoint", type=Path, required=True, help="Output checkpoint JSON path")
    p_train.add_argument("--days", type=int, default=2000, help="Number of simulated training days")
    p_train.add_argument("--fee", type=float, default=1.5, help="Fixed order fee")
    p_train.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")
    p_train.add_argument("--alpha", type=float, default=0.5, help="Initial learning rate")
    p_train.add_argument("--alpha-half-life", type=float, default=400.0, help="Learning rate half-life in days")
    p_train.add_argument("--epsilon", type=float, default=0.2, help="Exploration rate")
    p_train.set_defaults(func=cmd_train)

    p_resume = sub.add_parser("resume", help="Resume training from an existing checkpoint")
    p_resume.add_argument("--checkpoint", type=Path, required=True, help="Existing checkpoint JSON path")
    p_resume.add_argument("--days", type=int, default=2000, help="Additional simulated training days")
    p_resume.set_defaults(func=cmd_resume)

    p_eval = sub.add_parser("evaluate", help="Evaluate saved Q-table against exact Value Iteration")
    p_eval.add_argument("--checkpoint", type=Path, required=True, help="Existing checkpoint JSON path")
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
