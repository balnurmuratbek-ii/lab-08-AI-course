from __future__ import annotations
import numpy as np

def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray, gamma: float) -> np.ndarray:
    q = reward + gamma * np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, q, -np.inf)

def choose_action(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray, rng: np.random.Generator) -> int:
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    best_val = np.max(q[state, legal])
    best_actions = legal[np.isclose(q[state, legal], best_val, atol=1e-12)]
    return int(best_actions[0])

def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int, alpha: float, gamma: float, mask: np.ndarray) -> None:
    best_next = float(np.max(q[next_state, mask[next_state]]))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
