"""CoMATE: six agents per level with consolidated collective memory, on ARC-AGI-3."""

from .config import N6Config
from .models import RouteAttempt
from .pipeline import choose_winner

__all__ = ["N6Config", "RouteAttempt", "choose_winner"]
