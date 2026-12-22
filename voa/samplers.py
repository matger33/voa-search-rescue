"""
Currently this file will contain our sampler based on a NxN grid with probabitlty for discs in each cell.

"""
import numpy as np

def sample_victims(belief : np.ndarray, n_remaining : int, rng ):
    """Draw n_remaining distinct victim cells.

    Each cell's weight is its ODDS p / (1 - p), not p. With p, a cell at 0.9 is drowned out by the ~400 cells
    at 0.0125 (they add up to ~5), so it appears in far fewer worlds than 90%. With odds, 0.9 -> 9 while
    0.0125 -> ~0.013, so strong cells keep their weight. (Cells at 0, e.g. rescued, stay at 0.)"""
    p = np.clip(belief.ravel(), 0.0, 1.0 - 1e-9)
    w = p / (1.0 - p)
    idx = rng.choice(belief.size, size=n_remaining, replace=False, p=w / w.sum())
    victims = np.stack(np.unravel_index(idx, belief.shape), axis=1)
    return victims


def sample_pose_error(mu, sigma, rng):
    """The car's position error (cells), per axis ~ N(mu, sigma).
    For drift: mu = 0, sigma = sigma_odo * sqrt(distance since the last LOC)."""
    if sigma <= 0:
        return np.full(2, float(mu))
    return rng.normal(mu, sigma, size=2)
