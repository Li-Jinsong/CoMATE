"""Observer-view trajectories of harness agents, for the memory methods.

A route records every step it plays in ``arc/steps.jsonl`` (see
``Arcgentica._log_step``): the action, its click coordinates, the level and
state it led to, and the visible grid after it. This module reads those rows
back and renders one route's attempt at one level as text. The rendering keeps
what an observer could see -- the frames, the actions, and the environment's
feedback -- and leaves out executed code and internal reasoning. The route's
own Working Notes are attached separately.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

Grid = Sequence[Sequence[int]]

HEX = "0123456789abcdef"


@dataclass(frozen=True)
class RouteTrajectory:
    """One route's attempt at one level, as the memory methods receive it."""

    game: str
    level_index: int
    attempt: int
    slot: int
    solved: bool
    initial_grid: Grid | None
    steps: tuple[dict[str, Any], ...]
    notes: tuple[dict[str, Any], ...] = ()
    failure_kind: str = "none"

    @property
    def route_id(self) -> str:
        return f"route-{self.slot:02d}"

    @property
    def action_count(self) -> int:
        return sum(1 for step in self.steps if step.get("action") != "RESET")

    @property
    def outcome(self) -> str:
        return "success" if self.solved else "failure"


def grid_text(grid: Grid | None) -> str:
    """One hex digit per cell, one line per row."""

    if not grid:
        return "(no frame recorded)"
    return "\n".join("".join(HEX[int(cell) % 16] for cell in row) for row in grid)


def _diff(before: Grid | None, after: Grid | None) -> str:
    if before is None or after is None:
        return "frame unavailable"
    if len(before) != len(after) or (before and len(before[0]) != len(after[0])):
        return f"frame size changed to {len(after[0]) if after else 0}x{len(after)}"
    cells: list[tuple[int, int]] = []
    transitions: Counter[tuple[int, int]] = Counter()
    for y, (row_before, row_after) in enumerate(zip(before, after)):
        for x, (a, b) in enumerate(zip(row_before, row_after)):
            if a != b:
                cells.append((x, y))
                transitions[(int(a), int(b))] += 1
    if not cells:
        return "no visible change"
    xs = [x for x, _ in cells]
    ys = [y for _, y in cells]
    colors = ", ".join(
        f"{HEX[a]}->{HEX[b]} x{count}" for (a, b), count in transitions.most_common(4)
    )
    if len(transitions) > 4:
        colors += ", ..."
    return (
        f"{len(cells)} cells changed in x {min(xs)}-{max(xs)}, y {min(ys)}-{max(ys)} "
        f"({colors})"
    )


def _action_label(step: dict[str, Any]) -> str:
    action = str(step.get("action", "?"))
    if step.get("x") is not None and step.get("y") is not None and action == "ACTION6":
        return f"{action} at (x={step['x']}, y={step['y']})"
    return action


def step_lines(trajectory: RouteTrajectory) -> list[str]:
    """One line per step, with runs of identical no-change steps folded together."""

    lines: list[str] = []
    previous = trajectory.initial_grid
    pending: tuple[str, int, int] | None = None  # (label, first, last) of a no-change run

    def flush() -> None:
        nonlocal pending
        if pending is None:
            return
        label, first, last = pending
        if first == last:
            lines.append(f"{first}. {label} -> no visible change")
        else:
            lines.append(f"{first}-{last}. {label} x{last - first + 1} -> no visible change")
        pending = None

    index = 0
    for step in trajectory.steps:
        action = step.get("action")
        if action == "RESET":
            flush()
            lines.append("RESET (level restarted)")
            previous = step.get("grid") or previous
            continue
        index += 1
        label = _action_label(step)
        level_before = step.get("level_before")
        level_after = step.get("level_after")
        completed = (
            level_before is not None and level_after is not None and level_after > level_before
        )
        state = str(step.get("state_after", ""))
        shown = step.get("solved_grid") if completed and step.get("solved_grid") else step.get("grid")
        change = _diff(previous, shown)
        if change == "no visible change" and not completed and state == "NOT_FINISHED":
            if pending is not None and pending[0] == label and pending[2] == index - 1:
                pending = (label, pending[1], index)
            else:
                flush()
                pending = (label, index, index)
        else:
            flush()
            feedback = change
            if completed:
                feedback += "; LEVEL COMPLETED"
            if state == "GAME_OVER":
                feedback += "; GAME OVER"
            elif state == "WIN":
                feedback += "; GAME WON"
            lines.append(f"{index}. {label} -> {feedback}")
        previous = step.get("grid") or previous
    flush()
    return lines


def notes_text(trajectory: RouteTrajectory, *, max_chars: int = 12_000) -> str:
    """The route's own Working Notes for this level."""

    if not trajectory.notes:
        return "(no notes)"
    lines: list[str] = []
    for note in trajectory.notes:
        summary = str(note.get("summary", "")).strip()
        details = str(note.get("details", "")).strip()
        lines.append(f"- {summary}: {details}" if details else f"- {summary}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[notes truncated]"
    return text


def render_trajectory(trajectory: RouteTrajectory, *, include_notes: bool = True) -> str:
    """Render one attempt: outcome, initial frame, steps with their visible effects, final frame."""

    last_grid = None
    for step in reversed(trajectory.steps):
        last_grid = step.get("solved_grid") or step.get("grid")
        if last_grid:
            break
    outcome = (
        f"solved the level in {trajectory.action_count} actions"
        if trajectory.solved
        else f"did not solve the level ({trajectory.action_count} actions)"
    )
    parts = [
        f"Game {trajectory.game}, level {trajectory.level_index + 1}, {trajectory.route_id}"
        f" (attempt {trajectory.attempt + 1}): {outcome}.",
        "Initial frame:",
        grid_text(trajectory.initial_grid),
        "Steps (action -> visible effect):",
        "\n".join(step_lines(trajectory)) or "(no actions)",
        "Final frame:",
        grid_text(last_grid),
    ]
    if include_notes:
        parts += ["Agent notes:", notes_text(trajectory)]
    return "\n".join(parts)


def own_notes(payload: dict[str, Any] | None) -> tuple[dict[str, Any], ...]:
    """The notes a route wrote itself, without the ones inherited from the checkpoint."""

    if not payload:
        return ()
    notes = payload.get("notes") or []
    inherited = int(payload.get("inherited_count") or 0)
    return tuple(note for note in notes[inherited:] if isinstance(note, dict))

