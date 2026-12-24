from dataclasses import dataclass
from typing import Literal

from .experience import ExperienceStore
from .frame import (
    ActionRecord,
    DiffRegion,
    Frame,
    _make_frame_from_grid,
    snapshot_action_record,
    snapshot_frame,
)
from .memories import Memories, Memory, MemoryQueryError, SharedMemories
from .transcript import SessionTranscript, SharedSessionTranscript, TranscriptCall
from .vision import get_pil, show_png

__all__ = [
    "ActionRecord",
    "BatchActionResult",
    "FinishStatus",
    "Frame",
    "ExperienceStore",
    "DiffRegion",
    "_make_frame_from_grid",
    "snapshot_action_record",
    "snapshot_frame",
    "Memories",
    "Memory",
    "SharedMemories",
    "MemoryQueryError",
    "SessionTranscript",
    "SharedSessionTranscript",
    "TranscriptCall",
    "get_pil",
    "show_png",
]


@dataclass(slots=True)
class BatchActionResult:
    """
    Result of a helper that repeats the same action multiple times safely.

    Properties:
        action_name: Repeated action.
        requested_repetitions: How many repetitions were requested.
        completed_repetitions: How many actually ran.
        stop_reason: Why execution stopped.
        start_level: Level before the first repetition.
        end_level: Level after the last repetition.
        step_ids: Step ids created by the repeated actions.
        frames: Returned frames, one per completed repetition.
        optional_memory_available: Whether delayed Memory Cards are unlocked after
            the batch.
        runtime_notice: One-time unlock notice if the threshold was crossed.
    """

    action_name: str
    requested_repetitions: int
    completed_repetitions: int
    stop_reason: Literal[
        "completed",
        "level_changed",
        "win",
        "game_over",
        "budget_exhausted",
    ]
    start_level: int
    end_level: int
    step_ids: list[int]
    frames: list[Frame]
    optional_memory_available: bool = False
    runtime_notice: str | None = None


@dataclass(slots=True)
class FinishStatus:
    """
    Status of the game when you are done playing.

    Properties:
        status: Did you win or lose?
        reason: Reason for the status.
        levels_completed: Tuple of levels completed and total levels.
    """

    status: Literal["win", "lose"]
    reason: str
    levels_completed: tuple[int, int]


@dataclass(slots=True)
class AdvisorReport:
    """Structured output from a read-only consultative advisor."""

    hypotheses: list[str]
    contradictions: list[str]
    discriminating_tests: list[str]
    recommended_focus: str
    confidence: Literal["low", "medium", "high"]
