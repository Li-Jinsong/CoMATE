from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class N6Config:
    """The protocol settings: agents per level, retries of a blocked level, harness topology."""

    candidate_width: int = 6
    max_retries: int = 1
    harness_topology: str = "orchestrated"

    def validate(self) -> None:
        # The standard setting is six agents; COMATE_ROUTE_WIDTH sets another width
        # (the paper also reports three and nine). A retry starts as many agents.
        if self.candidate_width < 1:
            raise ValueError("a level needs at least one agent.")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if self.harness_topology not in {"orchestrated", "direct", "consultative"}:
            raise ValueError("harness_topology must be orchestrated, direct or consultative.")

    @classmethod
    def from_env(cls) -> "N6Config":
        config = cls(
            candidate_width=int(os.getenv("COMATE_ROUTE_WIDTH", "6")),
            max_retries=int(os.getenv("COMATE_MAX_RETRIES", "1")),
        )
        config.validate()
        return config
