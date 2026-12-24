"""Read-only evidence over the recorded trajectories of a game, for consolidation.

Every trajectory an agent played is indexed once, and every claim the
consolidator writes must cite it through refs of the form

* ``l03_t07`` -- trajectory 7 of level 3 (level index, zero-based). The six
  agents of a level's first round are t01-t06, its retry round t07-t12, and so on;
* ``l03_t07:a15`` -- the 15th recorded step of that trajectory (RESET included);
* ``l03_t07:f15`` -- the frame visible after that step;
* ``l03_t07:entry_frame`` -- the frame the trajectory started from.

The tools answer the consolidator's evidence requests (``prompts/analysis_envelope.txt``)
from the recorded frames only: they never touch the game, and they show what an
observer saw -- frames, actions and feedback -- never executed code or reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Sequence

from .trajectory import RouteTrajectory, _action_label, _diff, grid_text

REF_RE = re.compile(r"^l(?P<level>\d{2})_t(?P<trajectory>\d{2}):(?P<kind>a|f)(?P<step>\d+)$")
ENTRY_RE = re.compile(r"^l(?P<level>\d{2})_t(?P<trajectory>\d{2}):entry(?:_frame)?$")
MAX_WINDOW = 60
MAX_SEARCH_HITS = 40


def trajectory_id(level_index: int, attempt: int, slot: int, width: int) -> str:
    return f"l{level_index:02d}_t{attempt * width + slot:02d}"


@dataclass(frozen=True)
class IndexedTrajectory:
    """One recorded attempt and the refs that cite it."""

    trajectory_id: str
    level_index: int
    attempt: int
    slot: int
    solved: bool
    action_count: int
    failure_kind: str
    initial_grid: Any
    steps: tuple[dict[str, Any], ...]
    notes: tuple[dict[str, Any], ...]

    def frame(self, index: int) -> Any:
        """The frame after step ``index`` (1-based); 0 is the entry frame."""

        if index <= 0:
            return self.initial_grid
        for step in reversed(self.steps[:index]):
            grid = step.get("solved_grid") if step is self.steps[index - 1] and _completed(step) else None
            grid = grid or step.get("grid")
            if grid:
                return grid
        return self.initial_grid

    def step_line(self, index: int) -> str:
        """One step with its ref, its action and its visible effect."""

        step = self.steps[index - 1]
        ref = f"{self.trajectory_id}:a{index}"
        if step.get("action") == "RESET":
            return f"{ref} RESET -> level restarted"
        feedback = _diff(self.frame(index - 1), self.frame(index))
        if _completed(step):
            feedback += "; LEVEL COMPLETED"
        state = str(step.get("state_after", step.get("state", "")))
        if state == "GAME_OVER":
            feedback += "; GAME OVER"
        elif state == "WIN":
            feedback += "; GAME WON"
        return f"{ref} {_action_label(step)} -> {feedback}"

    @property
    def completing_step(self) -> int | None:
        for index, step in enumerate(self.steps, start=1):
            if _completed(step):
                return index
        return None


def _completed(step: dict[str, Any]) -> bool:
    before, after = step.get("level_before"), step.get("level_after")
    return before is not None and after is not None and after > before


class EvidenceIndex:
    """Every trajectory recorded so far in one game, addressable by ref."""

    def __init__(self, width: int) -> None:
        self.width = width
        self.trajectories: dict[str, IndexedTrajectory] = {}

    def add(self, trajectory: RouteTrajectory) -> IndexedTrajectory:
        indexed = IndexedTrajectory(
            trajectory_id=trajectory_id(trajectory.level_index, trajectory.attempt, trajectory.slot, self.width),
            level_index=trajectory.level_index,
            attempt=trajectory.attempt,
            slot=trajectory.slot,
            solved=trajectory.solved,
            action_count=trajectory.action_count,
            failure_kind=trajectory.failure_kind,
            initial_grid=trajectory.initial_grid,
            steps=tuple(trajectory.steps),
            notes=tuple(trajectory.notes),
        )
        self.trajectories[indexed.trajectory_id] = indexed
        return indexed

    # -- refs ---------------------------------------------------------------------
    def resolve(self, ref: str) -> tuple[IndexedTrajectory, int] | None:
        """The trajectory and step a ref points at (step 0 is the entry frame), or None."""

        ref = str(ref).strip()
        entry = ENTRY_RE.match(ref)
        if entry:
            trajectory = self.trajectories.get(ref.split(":", 1)[0])
            return (trajectory, 0) if trajectory else None
        match = REF_RE.match(ref)
        if not match:
            return None
        trajectory = self.trajectories.get(ref.split(":", 1)[0])
        step = int(match.group("step"))
        if trajectory is None or not 1 <= step <= len(trajectory.steps):
            return None
        return trajectory, step

    def valid_refs(self, refs: Iterable[str], *, levels: set[int] | None = None) -> list[str]:
        """The refs that point at recorded evidence (optionally only on some levels)."""

        kept: list[str] = []
        for ref in refs:
            resolved = self.resolve(ref)
            if resolved is None:
                continue
            if levels is not None and resolved[0].level_index not in levels:
                continue
            if ref not in kept:
                kept.append(str(ref).strip())
        return kept

    # -- rendering ----------------------------------------------------------------
    def segments(self, trajectory: IndexedTrajectory, size: int) -> list[tuple[int, int]]:
        """Split a trajectory into consecutive step ranges of at most ``size`` steps."""

        count = len(trajectory.steps)
        if count == 0:
            return [(1, 0)]
        return [(start, min(start + size - 1, count)) for start in range(1, count + 1, size)]

    def render_segment(self, trajectory: IndexedTrajectory, start: int, end: int) -> str:
        """The steps ``start``..``end`` with refs, framed by the frames around them."""

        lines = [
            f"Trajectory {trajectory.trajectory_id}: "
            + ("completed the level" if trajectory.solved else f"did not complete the level ({trajectory.failure_kind})")
            + f" in {trajectory.action_count} actions; this segment shows steps {start}-{end}"
            f" of {len(trajectory.steps)}.",
            f"Frame before step {start} ({trajectory.trajectory_id}:"
            + ("entry_frame" if start <= 1 else f"f{start - 1}") + "):",
            grid_text(trajectory.frame(start - 1)),
            "Steps (ref action -> visible effect):",
        ]
        lines += [trajectory.step_line(index) for index in range(start, end + 1)] or ["(no actions)"]
        if end >= start:
            lines += [f"Frame after step {end} ({trajectory.trajectory_id}:f{end}):", grid_text(trajectory.frame(end))]
        return "\n".join(lines)

    # -- read-only evidence tools ---------------------------------------------------
    def run_request(self, request: dict[str, Any]) -> dict[str, Any]:
        tool = str(request.get("tool", ""))
        args = request.get("args") if isinstance(request.get("args"), dict) else {}
        handler = {
            "get_frame": self.get_frame,
            "compare_frames": self.compare_frames,
            "get_event_window": self.get_event_window,
            "search_trace": self.search_trace,
            "get_call_slice": self.get_call_slice,
        }.get(tool)
        if handler is None:
            result: Any = {"error": f"unknown tool {tool!r}"}
        else:
            try:
                result = handler(**args)
            except TypeError as exc:
                result = {"error": f"bad arguments for {tool}: {exc}"}
        return {"request_id": request.get("request_id"), "tool": tool, "result": result}

    def get_frame(self, ref: str) -> dict[str, Any]:
        resolved = self.resolve(ref)
        if resolved is None:
            return {"error": f"no recorded frame at {ref!r}"}
        trajectory, step = resolved
        return {"ref": ref, "frame": grid_text(trajectory.frame(step))}

    def compare_frames(self, ref_a: str, ref_b: str) -> dict[str, Any]:
        a, b = self.resolve(ref_a), self.resolve(ref_b)
        if a is None or b is None:
            return {"error": "both refs must point at recorded frames"}
        return {"ref_a": ref_a, "ref_b": ref_b, "difference": _diff(a[0].frame(a[1]), b[0].frame(b[1]))}

    def get_event_window(self, trajectory_id: str, start: int, end: int) -> dict[str, Any]:
        trajectory = self.trajectories.get(str(trajectory_id))
        if trajectory is None:
            return {"error": f"unknown trajectory {trajectory_id!r}"}
        start = max(1, int(start))
        end = min(len(trajectory.steps), int(end), start + MAX_WINDOW - 1)
        return {"trajectory_id": trajectory_id, "steps": [trajectory.step_line(i) for i in range(start, end + 1)]}

    def search_trace(self, query: str, trajectory_id: str | None = None) -> dict[str, Any]:
        """Steps whose rendered line contains every word of ``query`` (case-insensitive)."""

        words = [word for word in str(query).lower().split() if word]
        hits: list[str] = []
        for tid, trajectory in sorted(self.trajectories.items()):
            if trajectory_id is not None and tid != trajectory_id:
                continue
            for index in range(1, len(trajectory.steps) + 1):
                line = trajectory.step_line(index)
                if all(word in line.lower() for word in words):
                    hits.append(line)
                    if len(hits) >= MAX_SEARCH_HITS:
                        return {"query": query, "hits": hits, "truncated": True}
        return {"query": query, "hits": hits, "truncated": False}

    def get_call_slice(self, **_: Any) -> dict[str, Any]:
        return {"error": "call slices are not recorded; use get_event_window with a trajectory id and step range"}


def outcomes(trajectories: Sequence[IndexedTrajectory]) -> list[dict[str, Any]]:
    """Deterministic outcome metadata, best-performing first: the completing trajectory with the
    fewest actions, as the controller chooses the winner. Nobody is marked when none completed."""

    ranked = sorted(trajectories, key=lambda t: (not t.solved, t.action_count if t.solved else 0))
    return [
        {
            "trajectory_id": t.trajectory_id,
            "status": "completed" if t.solved else "not_completed",
            "failure_kind": t.failure_kind,
            "action_count": t.action_count,
            "best_performing": index == 0 and t.solved,
        }
        for index, t in enumerate(ranked)
    ]
