from __future__ import annotations
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import argparse, sys
import numpy as np
from lab08_core import ShopParams, day_outcome, describe_policy, greedy_policy, legal_mask, run_value_iteration, score_policy
from shop_rl.rl import bellman_backup, choose_action, q_update
from shop_rl.storage import CheckpointError, load_checkpoint, save_checkpoint

def _train_q_steps(*, params: ShopParams, gamma: float, q_table: np.ndarray, rng: np.random.Generator, start_day: int, extra_days: int, start_stock: int, alpha: float, alpha_half_life: float, epsilon: float) -> tuple[int, int]:
    mask = legal_mask(params)
    stock = start_stock
    demands = np.arange(len(params.demand_probs))
    for step in range(start_day, start_day + extra_days):
        lr = alpha / (1.0 + step / alpha_half_life) if np.isfinite(alpha_half_life) and alpha_half_life > 0 else alpha
        action = choose_action(q_table, stock, epsilon, mask, rng)
        demand = int(rng.choice(demands, p=params.demand_probs))
        outcome = day_outcome(params, stock, action, demand)
        q_update(q_table, stock, action, outcome.reward, outcome.end_stock, lr, gamma, mask)
        stock = outcome.end_stock
    return start_day + extra_days, stock

def cmd_train(args: argparse.Namespace) -> int:
    if args.days <= 0:
        print("Error: --days must be positive", file=sys.stderr)
        return 2
    if args.fee < 0:
        print("Error: --fee cannot be negative", file=sys.stderr)
        return 2
    params = ShopParams(order_fixed_cost=args.fee)
    mask = legal_mask(params)
    q_table = np.full(mask.shape, -np.inf, dtype=np.float64)
    q_table[mask] = 0.0
    rng = np.random.default_rng(args.seed)
    total_days, end_stock = _train_q_steps(params=params, gamma=args.gamma, q_table=q_table, rng=rng, start_day=0, extra_days=args.days, start_stock=params.start_stock, alpha=args.alpha, alpha_half_life=args.alpha_half_life, epsilon=args.epsilon)
    save_checkpoint(args.checkpoint, params=params, gamma=args.gamma, seed=args.seed, alpha=args.alpha, alpha_half_life=args.alpha_half_life, epsilon=args.epsilon, days_trained=total_days, current_stock=end_stock, q_table=q_table, rng_state=rng.bit_generator.state)
    print(f"Trained {total_days} days -> {args.checkpoint}")
    return 0

def cmd_resume(args: argparse.Namespace) -> int:
    if args.days <= 0:
        print("Error: --days must be positive", file=sys.stderr)
        return 2
    try:
        ckpt = load_checkpoint(args.checkpoint)
    except CheckpointError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    rng = np.random.default_rng(0)
    rng.bit_generator.state = ckpt["rng_state"]
    total_days, end_stock = _train_q_steps(params=ckpt["params"], gamma=ckpt["gamma"], q_table=ckpt["q_table"], rng=rng, start_day=ckpt["days_trained"], extra_days=args.days, start_stock=ckpt["current_stock"], alpha=ckpt["alpha"], alpha_half_life=ckpt["alpha_half_life"], epsilon=ckpt["epsilon"])
    save_checkpoint(args.checkpoint, params=ckpt["params"], gamma=ckpt["gamma"], seed=ckpt["seed"], alpha=ckpt["alpha"], alpha_half_life=ckpt["alpha_half_life"], epsilon=ckpt["epsilon"], days_trained=total_days, current_stock=end_stock, q_table=ckpt["q_table"], rng_state=rng.bit_generator.state)
    print(f"Resumed to {total_days} total days -> {args.checkpoint}")
    return 0

def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        ckpt = load_checkpoint(args.checkpoint)
    except CheckpointError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    params = ckpt["params"]
    gamma = ckpt["gamma"]
    mask = legal_mask(params)
    learned = greedy_policy(ckpt["q_table"], mask, "Q-learning")
    vi = run_value_iteration(params, gamma, bellman_backup)
    q_score = score_policy(params, learned, gamma)
    regret = vi.score - q_score
    print(f"Days trained : {ckpt['days_trained']}")
    print(f"Learned rule : {describe_policy(learned)}")
    print(f"Optimal rule : {describe_policy(vi.policy)}")
    print(f"Q-score      : {q_score:.2f} tenge")
    print(f"VI optimum   : {vi.score:.2f} tenge")
    print(f"Regret       : {regret:.2f} tenge")
    return 0

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shop-rl", description="Perishable inventory Q-learning CLI")
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--checkpoint", required=True)
    tr.add_argument("--days", type=int, default=2000)
    tr.add_argument("--fee", type=float, default=1.5)
    tr.add_argument("--gamma", type=float, default=0.95)
    tr.add_argument("--alpha", type=float, default=0.5)
    tr.add_argument("--alpha-half-life", type=float, default=200.0)
    tr.add_argument("--epsilon", type=float, default=0.2)
    tr.add_argument("--seed", type=int, default=42)
    tr.set_defaults(func=cmd_train)

    rs = sub.add_parser("resume")
    rs.add_argument("--checkpoint", required=True)
    rs.add_argument("--days", type=int, default=1000)
    rs.set_defaults(func=cmd_resume)

    ev = sub.add_parser("evaluate")
    ev.add_argument("--checkpoint", required=True)
    ev.set_defaults(func=cmd_evaluate)
    return p

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
