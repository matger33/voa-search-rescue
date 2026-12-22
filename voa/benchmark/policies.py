"""The drone policies an experiment can compare."""

from ..drone_task_planner import DroneTaskPlanner, NeverHelp, ThresholdHelpRule
from ..single_step_voa_drone import SingleStepVoa

# policy -> what it is
POLICIES = {
    "never": "search only, no help",
    "threshold": "help when the car's drift estimate > help_d0 or >= help_n0 unsent POIs",
    "voa": "single-step VOA around the search planner",
}


def make_drone_planner(cfg, policy: str, seed: int):
    if policy == "never":
        return DroneTaskPlanner(cfg, seed=seed, help_rule=NeverHelp())
    if policy == "threshold":
        return DroneTaskPlanner(cfg, seed=seed, help_rule=ThresholdHelpRule())
    if policy == "voa":
        return SingleStepVoa(DroneTaskPlanner(cfg, seed=seed, help_rule=NeverHelp()), cfg, seed=seed + 1000)
    raise ValueError(f"Unknown policy '{policy}' (choose from {sorted(POLICIES)})")
