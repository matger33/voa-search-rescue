"""Did a help change anything the car's plan depends on? (Config.car_keep_plan_on_small_help)

The car re-decides on events (a new candidate, a rescue, ...). A help is an event only if it told the car
something: its estimate jumped at least car_replan_min_loc_jump cells (LOC), or some cell's belief rose by at
least car_replan_min_poi_rise (POI). Otherwise the car keeps driving its current plan.

Uses only what the car knows (how far its estimate jumped, its belief before and after), so the same rule runs
in the benchmark car (voa/benchmark/episode.py) and the real car (car_executor.py).
"""

from typing import Iterable


def help_is_no_op(cfg, loc_jump_cells: float, belief_rises: Iterable[float]) -> bool:
    """The help changed nothing: the estimate jumped less than car_replan_min_loc_jump cells and no cell's belief
    rose by car_replan_min_poi_rise. Also used by VOA (voa_skip_no_op_help) in its imagined worlds."""
    return loc_jump_cells < cfg.car_replan_min_loc_jump and all(r < cfg.car_replan_min_poi_rise for r in belief_rises)


def help_changes_plan(cfg, loc_jump_cells: float, belief_rises: Iterable[float]) -> bool:
    """True = re-decide. With car_keep_plan_on_small_help off, every help is an event (the behavior before 2026-12-10)."""
    if not cfg.car_keep_plan_on_small_help:
        return True
    return not help_is_no_op(cfg, loc_jump_cells, list(belief_rises))
