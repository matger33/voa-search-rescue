"""The interface every drone planner has, so planners can wrap each other (VOA wraps a search planner)."""

from abc import ABC, abstractmethod
from typing import List, Tuple


class DronePlanner(ABC):
    last_info: dict

    @abstractmethod
    def decide(self, view):
        """view: DroneView -> DroneAction. Fills last_info (for logs and wrappers)."""

    @abstractmethod
    def macro_waypoints(self, action, pos, car_pos=None) -> List[Tuple[float, float]]:
        """Where an action flies, in cell coordinates."""

    @abstractmethod
    def unsent_pois(self, view) -> list:
        """POI cells the car hasn't been told about."""

    def value(self, view) -> float:
        """How good the drone's own task looks from this view (its planner's value). Leaves last_info as it was."""
        saved = self.last_info
        self.decide(view)
        v = float(self.last_info.get("action_value", 0.0))
        self.last_info = saved
        return v
