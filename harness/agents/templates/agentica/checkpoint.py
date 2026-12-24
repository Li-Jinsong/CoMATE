from __future__ import annotations

import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence

from .scope import (
    ActionRecord,
    Frame,
    Memories,
    SessionTranscript,
    snapshot_action_record,
    snapshot_frame,
)

CHECKPOINT_SCHEMA_VERSION = 1


def _iso_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _json_hash(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return sha256(canonical).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(payload), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_replay_step(record: ActionRecord) -> dict[str, Any]:
    payload = dict(snapshot_action_record(record, include_frames=False))
    # The restore flow only needs action name and coordinates, but the extra
    # metadata is cheap and useful for audits.
    return payload


def _manifest_dir(path: Path) -> Path:
    return path if path.is_dir() else path.parent


@dataclass(slots=True, frozen=True)
class CheckpointRestoreSpec:
    checkpoint_path: Path
    memory_policy: str = "snapshot"
    verify: bool = True

    @classmethod
    def from_env(cls) -> "CheckpointRestoreSpec | None":
        raw = os.environ.get("COMATE_RESTORE_CHECKPOINT_PATH", "").strip()
        if not raw:
            return None
        memory_policy = os.environ.get("COMATE_RESTORE_MEMORY_POLICY", "snapshot")
        verify_raw = os.environ.get("COMATE_RESTORE_VERIFY", "1").strip().lower()
        verify = verify_raw not in {"0", "false", "no", "off"}
        return cls(
            Path(raw), memory_policy=memory_policy.strip().lower(), verify=verify
        )


@dataclass(slots=True)
class CheckpointBundle:
    checkpoint_path: Path
    manifest: dict[str, Any]
    replay_prefix: list[dict[str, Any]]
    memory_snapshot: list[dict[str, Any]] | None
    transcript_snapshot: dict[str, Any] | None

    @property
    def checkpoint_dir(self) -> Path:
        return _manifest_dir(self.checkpoint_path)

    @property
    def checkpoint_id(self) -> str:
        value = self.manifest.get("checkpoint_id")
        return str(value) if value is not None else self.checkpoint_dir.name

    @property
    def current_frame_snapshot(self) -> dict[str, Any]:
        return dict(self.manifest["current_frame_snapshot"])

    @property
    def current_frame_hash(self) -> str | None:
        value = self.manifest.get("current_frame_hash")
        return str(value) if value is not None else None

    @property
    def solved_frame_snapshot(self) -> dict[str, Any] | None:
        value = self.manifest.get("solved_frame_snapshot")
        return dict(value) if isinstance(value, dict) else None

    @property
    def solved_frame_hash(self) -> str | None:
        value = self.manifest.get("solved_frame_hash")
        return str(value) if value is not None else None

    @property
    def replay_prefix_path(self) -> Path | None:
        value = self.manifest.get("replay_prefix_file")
        if not isinstance(value, str) or not value:
            return None
        return self.checkpoint_dir / value

    @property
    def memory_snapshot_path(self) -> Path | None:
        value = self.manifest.get("memory_snapshot_file")
        if not isinstance(value, str) or not value:
            return None
        return self.checkpoint_dir / value

    @property
    def transcript_snapshot_path(self) -> Path | None:
        value = self.manifest.get("transcript_snapshot_file")
        if not isinstance(value, str) or not value:
            return None
        return self.checkpoint_dir / value

    def verify_frame(self, frame: Frame) -> None:
        expected = self.current_frame_snapshot
        actual = snapshot_frame(frame, include_runtime_metadata=False)
        expected_hash = self.current_frame_hash or _json_hash(expected)
        actual_hash = _json_hash(actual)
        if expected_hash != actual_hash:
            raise ValueError(
                "Restored frame does not match checkpoint snapshot.\n"
                f"Expected hash={expected_hash}, actual hash={actual_hash}"
            )


def load_checkpoint_bundle(checkpoint_path: str | Path) -> CheckpointBundle:
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "checkpoint.json"
    manifest = _read_json(checkpoint_path)
    if not isinstance(manifest, dict):
        raise TypeError(f"Invalid checkpoint manifest: {checkpoint_path}")

    replay_prefix: list[dict[str, Any]] = []
    replay_file = manifest.get("replay_prefix_file")
    if isinstance(replay_file, str) and replay_file:
        replay_path = checkpoint_path.parent / replay_file
        if replay_path.is_file():
            with replay_path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if isinstance(item, dict):
                        replay_prefix.append(item)

    memory_snapshot: list[dict[str, Any]] | None = None
    memory_file = manifest.get("memory_snapshot_file")
    if isinstance(memory_file, str) and memory_file:
        memory_path = checkpoint_path.parent / memory_file
        if memory_path.is_file():
            payload = _read_json(memory_path)
            if isinstance(payload, dict) and isinstance(payload.get("memories"), list):
                memory_snapshot = [
                    item for item in payload["memories"] if isinstance(item, dict)
                ]
    expected_memory_count = manifest.get("memory_snapshot_count")
    expected_memory_hash = manifest.get("memory_snapshot_hash")
    if expected_memory_count is not None or expected_memory_hash is not None:
        if (
            isinstance(expected_memory_count, bool)
            or not isinstance(expected_memory_count, int)
            or expected_memory_count < 0
        ):
            raise ValueError("Checkpoint memory_snapshot_count must be non-negative.")
        if (
            not isinstance(expected_memory_hash, str)
            or len(expected_memory_hash) != 64
            or any(char not in "0123456789abcdef" for char in expected_memory_hash)
        ):
            raise ValueError(
                "Checkpoint memory_snapshot_hash must be a SHA-256 digest."
            )
        if memory_snapshot is None:
            raise ValueError(
                f"Checkpoint memory snapshot is missing or invalid: {checkpoint_path}"
            )
        if len(memory_snapshot) != expected_memory_count:
            raise ValueError(
                "Checkpoint memory snapshot count mismatch: "
                f"expected {expected_memory_count}, got {len(memory_snapshot)}"
            )
        if _json_hash(memory_snapshot) != expected_memory_hash:
            raise ValueError("Checkpoint memory snapshot hash mismatch.")

    transcript_snapshot: dict[str, Any] | None = None
    transcript_file = manifest.get("transcript_snapshot_file")
    if isinstance(transcript_file, str) and transcript_file:
        transcript_path = checkpoint_path.parent / transcript_file
        if transcript_path.is_file():
            payload = _read_json(transcript_path)
            if isinstance(payload, dict):
                transcript_snapshot = payload

    return CheckpointBundle(
        checkpoint_path=checkpoint_path,
        manifest=manifest,
        replay_prefix=replay_prefix,
        memory_snapshot=memory_snapshot,
        transcript_snapshot=transcript_snapshot,
    )


class CheckpointManager:
    """Writes semantic checkpoints for a single run."""

    def __init__(
        self,
        checkpoint_root: str | Path,
        *,
        memory_policy: str = "snapshot",
        index_path: str | Path | None = None,
    ) -> None:
        self.checkpoint_root = Path(checkpoint_root)
        self.memory_policy = memory_policy.strip().lower() or "snapshot"
        self.index_path = (
            Path(index_path)
            if index_path is not None
            else self.checkpoint_root / "index.jsonl"
        )

    def _checkpoint_dir(self, checkpoint_id: str) -> Path:
        return self.checkpoint_root / checkpoint_id

    def _append_index(self, payload: dict[str, Any]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(_json_text(payload))

    def write_entry_level_checkpoint(
        self,
        *,
        checkpoint_id: str,
        level_index: int,
        step_id: int,
        current_frame: Frame,
        replay_records: Sequence[ActionRecord],
        memory_store: Memories | None = None,
        transcript_store: SessionTranscript | None = None,
        solved_frame: Frame | None = None,
        run_context: dict[str, Any] | None = None,
    ) -> Path:
        checkpoint_dir = self._checkpoint_dir(checkpoint_id)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        replay_path = checkpoint_dir / "replay_prefix.jsonl"
        replay_payloads = [_coerce_replay_step(record) for record in replay_records]
        with replay_path.open("w", encoding="utf-8") as fh:
            for payload in replay_payloads:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        memory_path: Path | None = None
        memory_snapshot: list[dict[str, str]] | None = None
        if self.memory_policy == "snapshot" and memory_store is not None:
            memory_snapshot = memory_store.snapshot()
            memory_path = checkpoint_dir / "memories.json"
            _write_json(memory_path, {"memories": memory_snapshot})

        transcript_path: Path | None = None
        if transcript_store is not None:
            transcript_path = checkpoint_dir / "session_transcript.json"
            _write_json(transcript_path, transcript_store.snapshot())

        current_frame_snapshot = snapshot_frame(
            current_frame,
            include_runtime_metadata=False,
        )
        solved_frame_snapshot = (
            snapshot_frame(solved_frame, include_runtime_metadata=False)
            if solved_frame is not None
            else None
        )

        manifest: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "kind": "entry_level",
            "checkpoint_id": checkpoint_id,
            "created_at": _iso_now(),
            "memory_policy": self.memory_policy,
            "level_index": level_index,
            "step_id": step_id,
            "levels_completed": current_frame.levels_completed,
            "win_levels": current_frame.win_levels,
            "game_id": current_frame.game_id,
            "replay_prefix_count": len(replay_payloads),
            "replay_prefix_file": replay_path.name,
            "replay_prefix_hash": _json_hash(replay_payloads),
            "current_frame_snapshot": current_frame_snapshot,
            "current_frame_hash": _json_hash(current_frame_snapshot),
            "solved_frame_snapshot": solved_frame_snapshot,
            "solved_frame_hash": _json_hash(solved_frame_snapshot)
            if solved_frame_snapshot is not None
            else None,
            "memory_snapshot_file": memory_path.name
            if memory_path is not None
            else None,
            "memory_snapshot_count": (
                len(memory_snapshot) if memory_snapshot is not None else None
            ),
            "memory_snapshot_hash": (
                _json_hash(memory_snapshot) if memory_snapshot is not None else None
            ),
            "transcript_snapshot_file": transcript_path.name
            if transcript_path is not None
            else None,
            "transcript_call_count": transcript_store.count
            if transcript_store is not None
            else 0,
            "run_context": run_context or {},
            "source_transcripts": {
                "run_dir": run_context.get("run_dir") if run_context else None,
                "arc_logs_dir": run_context.get("arc_logs_dir")
                if run_context
                else None,
                "arc_actions_dir": run_context.get("arc_actions_dir")
                if run_context
                else None,
                "arc_visualizer_dir": run_context.get("arc_visualizer_dir")
                if run_context
                else None,
                "arc_recordings_dir": run_context.get("arc_recordings_dir")
                if run_context
                else None,
                "session_transcript_file": transcript_path.name
                if transcript_path is not None
                else None,
            },
            "restore_policy": {
                "replay_prefix_excludes_initial_reset": True,
                "verify_current_frame": True,
                "memory_policy": self.memory_policy,
                "transcript_policy": "snapshot"
                if transcript_path is not None
                else "none",
            },
        }

        manifest_path = checkpoint_dir / "checkpoint.json"
        _write_json(manifest_path, manifest)

        index_entry = {
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": str(manifest_path),
            "level_index": level_index,
            "step_id": step_id,
            "levels_completed": current_frame.levels_completed,
            "win_levels": current_frame.win_levels,
            "game_id": current_frame.game_id,
            "created_at": manifest["created_at"],
        }
        self._append_index(index_entry)
        return manifest_path
