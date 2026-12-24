"""Cross-agent memory methods that can be plugged into the six-agent protocol.

A method sees the six agents of a level only through two calls the controller
makes:

* ``environment(level_index, attempt)`` -- before the six agents of a level
  (``attempt`` 0) or of its retry (``attempt`` 1) start: the harness memory
  settings every agent of that round runs with (``{}`` for the harness default);
* ``observe(level_index, attempt, trajectories)`` -- after those six agents end,
  with their observer-view trajectories, notes and outcomes;
* ``resume(level_index, attempt, trajectories)`` -- when an interrupted run is resumed,
  for every round already played, in order.

Everything else -- level-wise branching, checkpoint handoff, budgets, the retry
trigger and the agent-local Working Notes -- is the shared protocol and is the
same for every method.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from .trajectory import RouteTrajectory

METHODS = ("none", "comate")


class MemoryMethod(Protocol):
    name: str

    def environment(self, level_index: int, attempt: int) -> dict[str, str]: ...

    def observe(
        self, level_index: int, attempt: int, trajectories: Sequence[RouteTrajectory]
    ) -> None: ...

    def resume(
        self, level_index: int, attempt: int, trajectories: Sequence[RouteTrajectory]
    ) -> None: ...

    def state(self) -> dict[str, Any]: ...


class NoSharedMemory:
    """B6: every agent keeps only its own Working Notes; nothing is shared."""

    name = "none"

    def environment(self, level_index: int, attempt: int) -> dict[str, str]:
        return {}

    def observe(
        self, level_index: int, attempt: int, trajectories: Sequence[RouteTrajectory]
    ) -> None:
        return None

    def resume(
        self, level_index: int, attempt: int, trajectories: Sequence[RouteTrajectory]
    ) -> None:
        return None

    def state(self) -> dict[str, Any]:
        return {"method": self.name}


def make_memory_method(
    name: str, *, game: str, work_dir: str = "runs", width: int = 6, max_retries: int = 1,
    state_dir: str | None = None,
) -> MemoryMethod:
    """Build one memory method for one game run; each run starts from empty memory.

    ``state_dir`` keeps the method's state between an interrupted run and its resumption.
    """

    if name == "none":
        return NoSharedMemory()
    if name == "comate":
        from .comate import CoMATEMemory

        return CoMATEMemory(game=game, work_dir=work_dir, width=width, max_retries=max_retries,
                            state_dir=state_dir)
    raise ValueError(f"unknown memory method {name!r}; choose one of {METHODS}")


__all__ = ["METHODS", "MemoryMethod", "NoSharedMemory", "RouteTrajectory", "make_memory_method"]
