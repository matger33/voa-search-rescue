"""Per-cell belief that a victim is in the cell. Cells are treated as independent."""

import numpy as np

P_MIN, P_MAX = 1e-4, 1.0 - 1e-4      # never fully certain, so later evidence can still change a cell


def bayes_update(p: np.ndarray, xs, ys, lik_victim, lik_empty) -> None:
    """In place: p(victim) of the cells (xs, ys) after a reading with these likelihoods."""
    q = p[xs, ys]
    num = lik_victim * q
    p[xs, ys] = np.clip(num / (num + lik_empty * (1.0 - q)), P_MIN, P_MAX)


def combine(p_a, p_b, prior):
    """Combine two independent pieces of evidence about the same cell(s): multiply their odds and divide by
    the prior's odds (so the prior is counted once). Works on numbers or arrays."""
    odds = lambda p: p / (1.0 - p)
    o = odds(np.clip(p_a, P_MIN, P_MAX)) * odds(np.clip(p_b, P_MIN, P_MAX)) / odds(prior)
    return np.clip(o / (1.0 + o), P_MIN, P_MAX)


def uncombine(p_ab, p_b, prior):
    """Undo combine(): take p_b's evidence back out of p_ab (divide its odds out, put the prior's back).
    uncombine(combine(a, b, prior), b, prior) == a, up to the P_MIN/P_MAX clipping."""
    odds = lambda p: p / (1.0 - p)
    o = odds(np.clip(p_ab, P_MIN, P_MAX)) / odds(np.clip(p_b, P_MIN, P_MAX)) * odds(prior)
    return np.clip(o / (1.0 + o), P_MIN, P_MAX)


class GridBelief:
    """A belief map p[i, j], starting at the prior everywhere."""

    def __init__(self, grid_w: int, grid_h: int, prior: float):
        self.p = np.full((grid_w, grid_h), float(prior))

    def copy(self) -> "GridBelief":
        b = GridBelief(*self.p.shape, 0.0)
        b.p = self.p.copy()
        return b

    def update(self, xs, ys, lik_victim, lik_empty) -> None:
        bayes_update(self.p, xs, ys, lik_victim, lik_empty)

    def set(self, i: int, j: int, value: float) -> None:
        self.p[i, j] = min(max(float(value), P_MIN), P_MAX)
