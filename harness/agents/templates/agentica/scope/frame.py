"""
Frame wrapper around arcengine.FrameData with grid inspection helpers.
"""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from arcengine import FrameData, GameState

__all__ = [
    "DiffRegion",
    "Frame",
    "ActionRecord",
    "snapshot_action_record",
    "snapshot_frame",
    "_make_frame_from_grid",
]

_DEFAULT_RENDER_KEYS = "0123456789abcdef"


class SnapshotDict(dict[str, object]):
    """Dict-like snapshot object that also supports attribute access."""

    __slots__ = ()

    def __getattr__(self, name: str) -> object:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _raw_grid_from(
    data: object,
) -> tuple[tuple[int, ...], ...]:
    """Convert a raw grid (list-of-lists, numpy, or tuple-of-tuples) into
    Frame's canonical tuple-of-tuples form."""
    if isinstance(data, tuple) and data and isinstance(data[0], tuple):
        return data  # type: ignore[return-value]
    return tuple(tuple(int(v) for v in row) for row in data)  # type: ignore[arg-type]


def _make_frame_from_grid(
    grid: object,
    *,
    state: GameState = GameState.NOT_FINISHED,
    levels_completed: int = 0,
    win_levels: int = 0,
    game_id: str = "",
    available_actions: tuple[int, ...] | None = None,
    level_non_reset_action_count: int | None = None,
    optional_memory_available: bool = False,
    runtime_notice: str | None = None,
) -> "Frame":
    """Build a Frame from a raw grid without a FrameData object.
    The resulting Frame has the same inspection helpers (render, diff, find,
    show_png, etc.).  Because there is no backing FrameData the
    *winning_frame* attribute is always None.  Use the normal Frame(FrameData)
    constructor for the final frame of an action so that level-transition
    winning_frame detection still works.
    """
    obj = object.__new__(Frame)
    object.__setattr__(obj, "_frozen", False)
    object.__setattr__(obj, "_data", None)
    canonical = _raw_grid_from(grid)
    object.__setattr__(obj, "grid", canonical)
    object.__setattr__(obj, "_grid_array", None)
    object.__setattr__(obj, "_state", state)
    object.__setattr__(obj, "_levels_completed", levels_completed)
    object.__setattr__(obj, "_win_levels", win_levels)
    object.__setattr__(obj, "_game_id", game_id)
    object.__setattr__(
        obj,
        "_raw_available_actions",
        tuple(available_actions) if available_actions else (),
    )
    object.__setattr__(
        obj, "_level_non_reset_action_count", level_non_reset_action_count
    )
    object.__setattr__(obj, "_optional_memory_available", optional_memory_available)
    object.__setattr__(obj, "_runtime_notice", runtime_notice)
    object.__setattr__(obj, "winning_frame", None)
    object.__setattr__(obj, "_frozen", True)
    return obj


def snapshot_frame(
    frame: "Frame",
    *,
    include_runtime_metadata: bool = True,
) -> dict[str, object]:
    """Return a plain-data snapshot of a Frame suitable for cross-agent handoff."""
    winning_frame = (
        snapshot_frame(
            frame.winning_frame,
            include_runtime_metadata=include_runtime_metadata,
        )
        if frame.winning_frame is not None
        else None
    )
    snapshot: dict[str, object] = {
        "grid": frame.grid,
        "state": frame.state.name,
        "levels_completed": frame.levels_completed,
        "win_levels": frame.win_levels,
        "game_id": frame.game_id,
        "available_actions": tuple(frame.available_actions),
        "width": frame.width,
        "height": frame.height,
        "winning_frame": winning_frame,
    }
    if include_runtime_metadata:
        snapshot.update(
            {
                "level_non_reset_action_count": frame.level_non_reset_action_count,
                "optional_memory_available": frame.optional_memory_available,
                "runtime_notice": frame.runtime_notice,
            }
        )
    return SnapshotDict(snapshot)


def snapshot_action_record(
    record: "ActionRecord",
    *,
    include_frames: bool = True,
) -> dict[str, object]:
    """Return a plain-data snapshot of an ActionRecord."""
    if include_frames:
        if record.frames:
            frames = [snapshot_frame(frame) for frame in record.frames]
        elif record.frame is not None:
            frames = [snapshot_frame(record.frame)]
        else:
            frames = []
        frame = snapshot_frame(record.frame) if record.frame is not None else None
    else:
        frames = None
        frame = None

    has_winning_frame = (
        record.frame is not None and record.frame.winning_frame is not None
    )
    return SnapshotDict(
        {
            "step_id": record.step_id,
            "action_name": record.action_name,
            "x": record.x,
            "y": record.y,
            "level_before": record.level_before,
            "level_after": record.level_after,
            "state_after": record.state_after,
            "auto_reset": record.auto_reset,
            "frame_count": record.frame_count,
            "extra_grid_count": record.extra_grid_count,
            "has_winning_frame": has_winning_frame,
            "frames_included": include_frames,
            "frame": frame,
            "frames": frames,
        }
    )


def _validate_render_keys(keys: object, *, func_name: str) -> str:
    if isinstance(keys, bool):
        raise TypeError(
            f"{func_name}(keys=...) expects a 16-character string, not bool. "
            f"If you meant to enable tick labels or crop the view, use keyword "
            f"arguments like {func_name}(crop=(x1, y1, x2, y2), y_ticks=True, x_ticks=True)."
        )
    if not isinstance(keys, str):
        raise TypeError(
            f"{func_name}(keys=...) expects a 16-character string, got "
            f"{type(keys).__name__}."
        )
    if len(keys) != 16:
        raise ValueError(
            f"{func_name}(keys=...) expects exactly 16 characters, got {len(keys)}."
        )
    return keys


def _validate_render_gap(gap: object, *, func_name: str) -> str:
    if isinstance(gap, bool):
        raise TypeError(
            f"{func_name}(gap=...) expects a string separator, not bool. "
            f"You may have passed tick flags positionally; prefer keyword "
            f"arguments like {func_name}(y_ticks=True, x_ticks=True)."
        )
    if not isinstance(gap, str):
        raise TypeError(
            f"{func_name}(gap=...) expects a string separator, got "
            f"{type(gap).__name__}."
        )
    return gap


def _validate_bool_flag(value: object, *, name: str, func_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(
            f"{func_name}({name}=...) expects a bool, got {type(value).__name__}."
        )
    return value


def _validate_crop(
    crop: object,
    *,
    func_name: str,
    allow_auto: bool = False,
) -> tuple[int, int, int, int] | Literal["auto"] | None:
    if crop is None:
        return None
    if allow_auto and crop == "auto":
        return "auto"
    if (
        not isinstance(crop, tuple)
        or len(crop) != 4
        or not all(isinstance(v, int) for v in crop)
    ):
        expected = "'auto' or (x1, y1, x2, y2)" if allow_auto else "(x1, y1, x2, y2)"
        raise TypeError(f"{func_name}(crop=...) expects {expected}, got {crop!r}.")
    return crop


@dataclass(slots=True, frozen=True)
class ActionRecord:
    """Structured record of a single game action / step.

    Attributes:
        step_id: Monotonic counter (one per real action; NOOP excluded).
        action_name: e.g. ``"ACTION3"``, ``"RESET"``.
        x, y: Click coordinates, only meaningful for ACTION6.
        level_before, level_after: ``levels_completed`` before/after.
        state_after: ``GameState`` name after this action.
        auto_reset: True if the bounded wrapper auto-RESET after GAME_OVER.
        frame: The main Frame for this step (has ``winning_frame`` if a
            level transition occurred).
        frames: All visible frames for this step, in order.
        extra_grid_count: Number of intermediate animation grids (action
            produced multiple visible frames).

    Notes:
        Snapshot dicts produced by :func:`snapshot_action_record` include a
        ``has_winning_frame`` boolean. Live :class:`ActionRecord` objects do
        not; inspect ``record.frame.winning_frame`` instead.
    """

    step_id: int
    action_name: str
    x: int | None = None
    y: int | None = None
    level_before: int = 0
    level_after: int = 0
    state_after: str = "NOT_FINISHED"
    auto_reset: bool = False
    frame: "Frame | None" = None
    frames: tuple["Frame", ...] = ()
    extra_grid_count: int = 0

    @property
    def frame_count(self) -> int:
        if self.frames:
            return len(self.frames)
        return 1 if self.frame is not None else 0

    def __repr__(self) -> str:
        return (
            f"ActionRecord(step={self.step_id}, {self.action_name}, "
            f"L{self.level_before}->L{self.level_after}, "
            f"{self.state_after}, frames={self.frame_count})"
        )


@dataclass(slots=True)
class DiffRegion:
    """
    A contiguous region of changed cells between two frames.

    Attributes:
        x0, y0, x1, y1: Bounding box (inclusive start, exclusive end).
        changes: [(x, y, old_val, new_val), ...] within this region.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    changes: list[tuple[int, int, int, int]]

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def count(self) -> int:
        return len(self.changes)

    def __repr__(self) -> str:
        return (
            f"DiffRegion(x=[{self.x0},{self.x1}) y=[{self.y0},{self.y1}), "
            f"{self.count} changes)"
        )


def _cluster_changes(
    changes: list[tuple[int, int, int, int]],
    margin: int = 2,
) -> list[DiffRegion]:
    """
    Group changes into contiguous regions.

    Two changes belong to the same region if their bounding boxes
    (expanded by *margin* pixels) overlap.
    """
    if not changes:
        return []

    # Sort by (y, x) for spatial locality
    sorted_changes = sorted(changes, key=lambda c: (c[1], c[0]))

    regions: list[list[tuple[int, int, int, int]]] = []
    boxes: list[list[int]] = []  # [min_x, min_y, max_x, max_y] per region

    for change in sorted_changes:
        x, y = change[0], change[1]
        merged = False
        for i, box in enumerate(boxes):
            if (
                x >= box[0] - margin
                and x <= box[2] + margin
                and y >= box[1] - margin
                and y <= box[3] + margin
            ):
                regions[i].append(change)
                box[0] = min(box[0], x)
                box[1] = min(box[1], y)
                box[2] = max(box[2], x)
                box[3] = max(box[3], y)
                merged = True
                break
        if not merged:
            regions.append([change])
            boxes.append([x, y, x, y])

    # Merge any regions whose expanded boxes now overlap
    merged_any = True
    while merged_any:
        merged_any = False
        i = 0
        while i < len(boxes):
            j = i + 1
            while j < len(boxes):
                bi, bj = boxes[i], boxes[j]
                if (
                    bi[0] - margin <= bj[2] + margin
                    and bi[2] + margin >= bj[0] - margin
                    and bi[1] - margin <= bj[3] + margin
                    and bi[3] + margin >= bj[1] - margin
                ):
                    # Merge j into i
                    regions[i].extend(regions[j])
                    bi[0] = min(bi[0], bj[0])
                    bi[1] = min(bi[1], bj[1])
                    bi[2] = max(bi[2], bj[2])
                    bi[3] = max(bi[3], bj[3])
                    regions.pop(j)
                    boxes.pop(j)
                    merged_any = True
                else:
                    j += 1
            i += 1

    return [
        DiffRegion(x0=box[0], y0=box[1], x1=box[2] + 1, y1=box[3] + 1, changes=region)
        for region, box in zip(regions, boxes)
    ]


class Frame:
    """
    Wrapper around FrameData with grid inspection helpers.

    Attributes:
        grid: Immutable 2D tuple of ints — the current level's grid.
        grid_np: Read-only numpy int8 array view of the grid (cached on first access).
        winning_frame: A full Frame of the just-completed level when a level
            transition occurred on this action, otherwise None. Has all the
            same helpers (render, diff, find, etc.) so you can inspect what
            the winning state looked like.
        state: Current GameState (NOT_FINISHED, WIN, GAME_OVER).
        levels_completed: Levels beaten so far.
        win_levels: Total levels required to win the game.
        game_id: Game identifier string.
        available_actions: Action name strings that can be passed to submit_action.
        width, height: Grid dimensions.
        level_non_reset_action_count: Accepted non-RESET actions taken on the
            current level in this run.
        optional_memory_available: Whether delayed cross-trajectory Memory Cards
            are currently unlocked.
        runtime_notice: One-time runtime notice emitted when optional memory unlocks.
    """

    grid: tuple[tuple[int, ...], ...]
    winning_frame: "Frame | None"
    state: GameState
    levels_completed: int
    win_levels: int
    game_id: str

    _data: FrameData
    _grid_array: np.ndarray | None
    _frozen: bool
    _state: GameState
    _levels_completed: int
    _win_levels: int
    _game_id: str
    _raw_available_actions: tuple[int, ...]
    _level_non_reset_action_count: int | None
    _optional_memory_available: bool
    _runtime_notice: str | None

    __slots__ = (
        "grid",
        "winning_frame",
        "_data",
        "_grid_array",
        "_frozen",
        "_state",
        "_levels_completed",
        "_win_levels",
        "_game_id",
        "_raw_available_actions",
        "_level_non_reset_action_count",
        "_optional_memory_available",
        "_runtime_notice",
    )

    def __init__(
        self,
        data: FrameData,
        *,
        prev_levels_completed: int | None = None,
        level_non_reset_action_count: int | None = None,
        optional_memory_available: bool = False,
        runtime_notice: str | None = None,
    ) -> None:
        object.__setattr__(self, "_frozen", False)
        self._data = data
        self._raw_available_actions = (
            tuple(data.available_actions) if data.available_actions else ()
        )
        object.__setattr__(self, "_grid_array", None)
        self.grid = _raw_grid_from(data.frame[-1])
        object.__setattr__(self, "_state", data.state)
        object.__setattr__(self, "_levels_completed", data.levels_completed)
        object.__setattr__(self, "_win_levels", data.win_levels)
        object.__setattr__(self, "_game_id", data.game_id)
        object.__setattr__(
            self, "_level_non_reset_action_count", level_non_reset_action_count
        )
        object.__setattr__(
            self, "_optional_memory_available", optional_memory_available
        )
        object.__setattr__(self, "_runtime_notice", runtime_notice)
        level_transition = (
            prev_levels_completed is not None
            and data.levels_completed > prev_levels_completed
            and len(data.frame) > 1
        )
        if level_transition:
            win: Frame = object.__new__(Frame)
            object.__setattr__(win, "_frozen", False)
            object.__setattr__(
                win, "_raw_available_actions", self._raw_available_actions
            )
            win._data = data
            win_grid = data.frame[0]
            object.__setattr__(win, "_grid_array", None)
            object.__setattr__(win, "_state", GameState.WIN)
            object.__setattr__(win, "_levels_completed", prev_levels_completed)
            object.__setattr__(win, "_win_levels", data.win_levels)
            object.__setattr__(win, "_game_id", data.game_id)
            object.__setattr__(win, "_level_non_reset_action_count", None)
            object.__setattr__(win, "_optional_memory_available", False)
            object.__setattr__(win, "_runtime_notice", None)
            win.grid = _raw_grid_from(win_grid)
            win.winning_frame = None
            object.__setattr__(win, "_frozen", True)
            self.winning_frame = win
        else:
            self.winning_frame = None
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: object) -> None:
        if self._frozen:
            raise AttributeError(f"Frame is immutable, cannot set '{name}'")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Frame is immutable, cannot delete '{name}'")

    @property
    def state(self) -> GameState:
        return self._state

    @property
    def levels_completed(self) -> int:
        return self._levels_completed

    @property
    def win_levels(self) -> int:
        return self._win_levels

    @property
    def game_id(self) -> str:
        return self._game_id

    @property
    def level_non_reset_action_count(self) -> int | None:
        return self._level_non_reset_action_count

    @property
    def optional_memory_available(self) -> bool:
        return self._optional_memory_available

    @property
    def runtime_notice(self) -> str | None:
        return self._runtime_notice

    @property
    def grid_np(self) -> np.ndarray:
        """Cached numpy view of the grid (int8, read-only)."""
        if self._grid_array is not None:
            return self._grid_array
        if self._grid_array is None:
            arr = np.array(self.grid, dtype=np.int8)
            arr.flags.writeable = False
            object.__setattr__(self, "_grid_array", arr)
        assert self._grid_array is not None
        return self._grid_array

    @property
    def width(self) -> int:
        """Number of columns in the grid."""
        return len(self.grid[0]) if self.grid else 0

    @property
    def height(self) -> int:
        """Number of rows in the grid."""
        return len(self.grid)

    @property
    def available_actions(self) -> list[str]:
        """
        Action names (e.g. 'ACTION1') that can be passed to submit_action.
        """
        from arcengine import GameAction

        if self._state is GameState.GAME_OVER:
            return ["RESET"]
        if self._raw_available_actions:
            actions = [GameAction.from_id(a).name for a in self._raw_available_actions]
        elif self._data is not None and self._data.available_actions:
            actions = [GameAction.from_id(a).name for a in self._data.available_actions]
        else:
            return ["RESET"]
        if "RESET" not in actions:
            actions.append("RESET")
        return actions

    def get_pil(self, cell_size: int = 4):
        """Return this frame as a Pillow image for further Python-side processing.

        This is equivalent to:

            get_pil(frame, cell_size=cell_size)

        In other words, use `frame.get_pil()` when you are starting from a Frame object,
        and use the global `get_pil(obj, ...)` helper after you have transformed the grid
        or are working with an intermediate image object.
        """
        from .vision import get_pil

        return get_pil(self, cell_size=cell_size)

    def show_png(self, cell_size: int = 4, *, detail: str = "auto") -> str:
        """Show this frame to the model as a PNG image.

        This is equivalent to:

            show_png(frame, cell_size=cell_size, detail=detail)

        Use `frame.show_png()` when you want to display the current frame directly.
        Use the global `show_png(obj, ...)` helper when you want to display a processed
        matrix or Pillow image instead.
        """
        from .vision import show_png

        return show_png(self, cell_size=cell_size, detail=detail)

    def render(
        self,
        keys: str = _DEFAULT_RENDER_KEYS,
        gap: str = " ",
        y_ticks: bool = False,
        x_ticks: bool = False,
        crop: tuple[int, int, int, int] | None = None,
    ) -> str:
        """
        Render the grid as a text string.

        Args:
            keys: 16-char string mapping each int 0-15 to a display character.
            gap: Separator between cells horizontally; default is " " (no gap might reduce legibility).
            y_ticks: Prefix each row with its y coordinate.
            x_ticks: Add column-number header lines.
            crop: (x1, y1, x2, y2) sub-region with exclusive end. None = full grid.
        """
        keys = _validate_render_keys(keys, func_name="frame.render")
        gap = _validate_render_gap(gap, func_name="frame.render")
        y_ticks = _validate_bool_flag(y_ticks, name="y_ticks", func_name="frame.render")
        x_ticks = _validate_bool_flag(x_ticks, name="x_ticks", func_name="frame.render")
        crop = _validate_crop(crop, func_name="frame.render")
        x1, y1, x2, y2 = crop or (0, 0, self.width, self.height)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.width, x2), min(self.height, y2)

        lines: list[str] = []
        pad = "       " if y_ticks else ""

        if x_ticks:
            lines.append(pad + gap.join(str(c // 10) for c in range(x1, x2)))
            lines.append(pad + gap.join(str(c % 10) for c in range(x1, x2)))
            data_width = len(gap.join("x" for _ in range(x1, x2)))
            lines.append(pad + "-" * data_width)

        for y in range(y1, y2):
            row = gap.join(keys[self.grid[y][x]] for x in range(x1, x2))
            if y_ticks:
                lines.append(f"y={y:>2d} | {row}")
            else:
                lines.append(row)

        return "\n".join(lines)

    def diff(self, other: Self, margin: int = 2) -> list[DiffRegion]:
        """
        Cells that changed between ``old_frame`` (``other``) and ``new_frame`` (``self``).

        Call as ``new_frame.diff(old_frame)``.  Returns a list of DiffRegions,
        each with a bounding box and individual cell changes
        ``(x, y, old_val, new_val)``.  Changes within *margin* pixels of each
        other are merged into the same region.

        Tip: use region bounds to zoom in:
        ``new_frame.render_diff(old_frame, crop=(r.x0, r.y0, r.x1, r.y1))``.
        """
        changes: list[tuple[int, int, int, int]] = []
        for y in range(min(self.height, other.height)):
            self_row, other_row = self.grid[y], other.grid[y]
            for x in range(min(len(self_row), len(other_row))):
                if self_row[x] != other_row[x]:
                    changes.append((x, y, other_row[x], self_row[x]))
        return _cluster_changes(changes, margin=margin)

    def render_diff(
        self,
        other: Self,
        keys: str = _DEFAULT_RENDER_KEYS,
        gap: str = " ",
        crop: tuple[int, int, int, int] | Literal["auto"] | None = None,
    ) -> str:
        """
        Render a visual diff.  Call as ``new_frame.render_diff(old_frame)``.

        Args:
            keys: Character map for color values 0-15.
            gap: Separator between cells.
            crop: Region to render.
                - None: show all changes (no crop, full grid bounds).
                - 'auto': auto-crop to the bounding box of all changes.
                - (x1, y1, x2, y2): explicit crop with exclusive end.

        Changed cells show their new value; unchanged cells show as ".".
        Includes a summary header and y/x tick marks.

        Tip: call ``diff()`` first to get DiffRegions, then pass a region's
        bounds as ``crop=(r.x0, r.y0, r.x1, r.y1)`` to zoom into it.
        """
        keys = _validate_render_keys(keys, func_name="frame.render_diff")
        gap = _validate_render_gap(gap, func_name="frame.render_diff")
        crop = _validate_crop(crop, func_name="frame.render_diff", allow_auto=True)
        regions = self.diff(other)
        if not regions:
            return "No changes."

        all_changes: dict[tuple[int, int], int] = {}
        total = 0
        for region in regions:
            for x, y, _, new_val in region.changes:
                all_changes[(x, y)] = new_val
            total += region.count

        if crop == "auto":
            min_x = min(r.x0 for r in regions)
            min_y = min(r.y0 for r in regions)
            max_x = max(r.x1 for r in regions)
            max_y = max(r.y1 for r in regions)
        elif crop is not None:
            min_x, min_y, max_x, max_y = crop
        else:
            min_x, min_y = 0, 0
            max_x, max_y = self.width, self.height

        header = f"{total} changes in {len(regions)} region{'s' if len(regions) != 1 else ''}"
        if len(regions) > 1:
            region_strs = [
                f"  [{r.x0},{r.y0})-[{r.x1},{r.y1}): {r.count} changes" for r in regions
            ]
            header += "\n" + "\n".join(region_strs)

        lines: list[str] = [header]

        pad = "       "
        lines.append(pad + gap.join(str(c // 10) for c in range(min_x, max_x)))
        lines.append(pad + gap.join(str(c % 10) for c in range(min_x, max_x)))
        data_width = len(gap.join("x" for _ in range(min_x, max_x)))
        lines.append(pad + "-" * data_width)

        for y in range(min_y, max_y):
            cells: list[str] = []
            for x in range(min_x, max_x):
                if (x, y) in all_changes:
                    cells.append(keys[all_changes[(x, y)]])
                else:
                    cells.append(".")
            lines.append(f"y={y:>2d} | {gap.join(cells)}")

        return "\n".join(lines)

    def change_summary(self, other: Self, margin: int = 2) -> str:
        """
        One-line-per-region summary.  Call as ``new_frame.change_summary(old_frame)``.

        Returns region bounding boxes, cell counts, and color transitions.
        Example output::

            24 cells changed across 3 region(s):
              [10,5)-[15,10): 8 cells -- 0→5 ×6, 3→5 ×2
              [30,40)-[32,42): 4 cells -- 3→0 ×4
              [55,60)-[60,64): 12 cells -- 0→7 ×10, 0→2 ×2

        Returns "No changes." when the grids are identical.
        Returns a short notice when a level transition occurred (the grids
        belong to different levels so a full diff is not meaningful).
        """
        if self.levels_completed != other.levels_completed:
            return (
                f"Level changed ({other.levels_completed} → {self.levels_completed}). "
                f"Inspect the new grid directly."
            )
        regions = self.diff(other, margin=margin)
        if not regions:
            return "No changes."
        total = sum(r.count for r in regions)
        lines = [f"{total} cells changed across {len(regions)} region(s):"]
        for r in regions:
            counts: dict[tuple[int, int], int] = {}
            for _, _, old, new in r.changes:
                key = (old, new)
                counts[key] = counts.get(key, 0) + 1
            transitions = sorted(counts.items(), key=lambda kv: -kv[1])
            parts = ", ".join(f"{o}→{n} ×{c}" for (o, n), c in transitions)
            lines.append(
                f"  [{r.x0},{r.y0})-[{r.x1},{r.y1}): {r.count} cells -- {parts}"
            )
        return "\n".join(lines)

    def find(self, *colors: int) -> list[tuple[int, int, int]]:
        """
        All pixels matching any of the given color values.

        Returns:
            [(x, y, value), ...] sorted by (y, x).
        """
        g = self.grid_np
        mask = np.isin(g, colors)
        ys, xs = np.where(mask)
        vals = g[ys, xs]
        return [(int(x), int(y), int(v)) for y, x, v in zip(ys, xs, vals)]

    def color_counts(self) -> dict[int, int]:
        """
        Count of each color value present in the grid.
        """
        bins = np.bincount(self.grid_np.ravel(), minlength=16)
        return {int(c): int(n) for c, n in enumerate(bins) if n}

    def connected_components(
        self, color: int
    ) -> list[tuple[int, tuple[int, int, int, int]]]:
        """
        4-connected components for a single color as ``(size, bbox)`` pairs.

        ``bbox`` is ``(x1, y1, x2, y2)`` with exclusive end coordinates.
        Results are sorted largest-first. Prefer this over hand-written
        pixel loops when inspecting many history frames.
        """
        g = self.grid_np
        h, w = g.shape
        seen = np.zeros((h, w), dtype=bool)
        out: list[tuple[int, tuple[int, int, int, int]]] = []

        for y in range(h):
            for x in range(w):
                if g[y, x] != color or seen[y, x]:
                    continue

                stack = [(x, y)]
                seen[y, x] = True
                size = 0
                min_x = max_x = x
                min_y = max_y = y

                while stack:
                    cx, cy = stack.pop()
                    size += 1
                    min_x = min(min_x, cx)
                    min_y = min(min_y, cy)
                    max_x = max(max_x, cx)
                    max_y = max(max_y, cy)

                    for nx, ny in (
                        (cx + 1, cy),
                        (cx - 1, cy),
                        (cx, cy + 1),
                        (cx, cy - 1),
                    ):
                        if (
                            0 <= nx < w
                            and 0 <= ny < h
                            and not seen[ny, nx]
                            and g[ny, nx] == color
                        ):
                            seen[ny, nx] = True
                            stack.append((nx, ny))

                out.append((size, (min_x, min_y, max_x + 1, max_y + 1)))

        out.sort(reverse=True)
        return out

    def bounding_box(self, *colors: int) -> tuple[int, int, int, int] | None:
        """
        Tight bounding box of matching pixels: (x1, y1, x2, y2), exclusive end.

        At least one color must be specified.
        Returns None if no pixels match.
        """
        mask = np.isin(self.grid_np, colors)
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    def __repr__(self) -> str:
        actions = ", ".join(self.available_actions)
        base = (
            f"Frame(level={self.levels_completed}/{self.win_levels}, "
            f"state={self.state.name}, "
            f"grid={self.width}x{self.height}, "
            f"actions=[{actions}])"
        )
        if not self.optional_memory_available:
            return base
        return (
            base[:-1]
            + ", optional_memory_available=True"
            + (
                f", level_non_reset_actions={self.level_non_reset_action_count}"
                if self.level_non_reset_action_count is not None
                else ""
            )
            + ")"
        )
