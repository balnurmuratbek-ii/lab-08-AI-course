from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from lab08_core import (
    ShopParams,
    legal_mask,
    transition_and_reward,
    check_bellman_backup,
    check_q_learning,
)


def bellman_backup(
    p_next: NDArray[np.float64],
    reward: NDArray[np.float64],
    mask: NDArray[np.bool_],
    v: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
    """Compute one-step lookahead Q(s, a) = R(s, a) + gamma * sum_{s'} P(s, a, s') V(s')."""
    expected_next_v = np.einsum("sas,s->sa", p_next, v, optimize=True)
    # Note: p_next has shape (S, A, S'), so contract axis 2 with v
    expected_next_v = np.tensordot(p_next, v, axes=([2], [0]))
    q = reward + gamma * expected_next_v
    q = np.where(mask, q, -np.inf)
    return q


def choose_action(
    q: NDArray[np.float64],
    state: int,
    epsilon: float,
    mask: NDArray[np.bool_],
    rng: np.random.Generator,
) -> int:
    """Epsilon-greedy legal action selection."""
    legal_actions = np.flatnonzero(mask[state])
    if legal_actions.size == 0:
        raise ValueError(f"No legal actions available for state {state}")
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    legal_q = q[state, legal_actions]
    best_idx = int(np.argmax(legal_q))
    return int(legal_actions[best_idx])


def q_update(
    q: NDArray[np.float64],
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: NDArray[np.bool_],
) -> None:
    """In-place off-policy TD(0) Q-learning update."""
    if not mask[state, action]:
        raise ValueError(f"Illegal action {action} in state {state}")
    next_legal = np.flatnonzero(mask[next_state])
    best_next_q = float(np.max(q[next_state, next_legal])) if next_legal.size > 0 else 0.0
    target = reward + gamma * best_next_q
    q[state, action] = q[state, action] + alpha * (target - q[state, action])


def verify_algorithms() -> None:
    """Run built-in lab08_core self-checks."""
    check_bellman_backup(bellman_backup)
    check_q_learning(choose_action, q_update)
