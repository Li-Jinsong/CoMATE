"""Which agent's state is handed to the next level."""

from __future__ import annotations

from .models import RouteAttempt


def choose_winner(candidates: tuple[RouteAttempt, ...]) -> RouteAttempt | None:
    """The agent that completed the level with the fewest actions (ties: earlier finish, lower slot)."""

    successes = [route for route in candidates if route.success]
    if not successes:
        return None
    return min(
        successes,
        key=lambda route: (
            route.actions if route.actions is not None else 10**9,
            route.finished_at if route.finished_at is not None else float("inf"),
            route.slot,
        ),
    )
