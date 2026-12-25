"""Homing: when the car's camera sees a victim right next to it, drive to it by what it SEES, not by its map.

The camera reports a victim as an offset from the car ("1 cell to the left"). That offset is exact whatever the
car's localization error, while the map position (estimate + offset) is shifted by the error. So instead of
writing the sighting into the map and later driving to the (shifted) map cell, the car steps straight toward
the offset: it aims at  its estimate + offset, which the drive turns into  true position + offset.

One rule, used by all three cars (switch: Config.car_homing):
    the benchmark car       voa/benchmark/episode.py   CarLite
    the imagined car        voa/car_planner.py         CarPlanner.simulate_macro (the car's planner and VOA)
    the real car            src/articubot_one/scripts/car_executor.py
"""

from typing import Iterable, Optional, Tuple

import numpy as np


def homing_offset(offsets: Iterable[Tuple[float, float]], min_dist: float = 0.5,
                  max_dist: float = 1.5) -> Optional[np.ndarray]:
    """The camera sighting to drive to: the nearest one, `min_dist` to `max_dist` away (closer = the car is already on
    it; the rescue happens there). Offsets in cells.
    Returns None when there is nothing to home in on. Ties go to the first sighting (deterministic)."""
    best, best_d = None, None
    for off in offsets:
        o = np.asarray(off, dtype=float)
        d = float(np.hypot(*o))
        if min_dist <= d <= max_dist and (best_d is None or d < best_d):
            best, best_d = o, d
    return best
