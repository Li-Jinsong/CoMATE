from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class RouteAttempt:
    """Public outcome metadata from one route.

    The illustration keeps only visible outcome fields. Game source, hidden state,
    and solver transcripts are deliberately outside this repository.
    """

    slot: int
    success: bool
    actions: int | None = None
    finished_at: float | None = None
    levels_completed: int | None = None
    explored_actions: int | None = None
    checkpoint: str | None = None
    observations: tuple[str, ...] = ()
    failure_kind: Literal["search", "budget", "stall", "process", "timeout", "none"] = "none"
    rank: int | None = None
    evidence_selected: bool = False

    @property
    def route_id(self) -> str:
        return f"route-{self.slot:02d}"

    def with_rank(self, rank: int) -> RouteAttempt:
        return replace(self, rank=rank)

    def as_evidence(self) -> RouteAttempt:
        return replace(self, evidence_selected=True)
