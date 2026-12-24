from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "TranscriptCall",
    "SessionTranscript",
    "SharedSessionTranscript",
    "strip_injected_blocks",
]

_SCHEMA_VERSION = 1

_HISTORY_BLOCK_HEADER = "<<<PRIOR HISTORY>>>"
_HISTORY_BLOCK_FOOTER = "<<<END PRIOR HISTORY>>>"
_HISTORY_TURN_MARKERS = {
    "user": "<<<You were asked>>>",
    "assistant": "<<<You replied>>>",
}

# Large structured blocks that the harness itself injected into a prompt. They are
# reproducible from their own artifacts, so a transcript only needs to remember that
# they were there. Keeping them inline is what made restored prompts grow into MB-sized
# recursive copies of earlier knowledge.
#
# Delimiters use ``<<<`` / ``>>>`` rather than markdown headings because the text being
# wrapped is model output. Measured over the orchestrator messages of 25 games, ``<<<``
# and ``>>>`` never occur, while a line starting with ``#`` occurs 121 times across 28%
# of messages (Python comments in generated code), which puts a heading delimiter one
# character away from a collision.
#
# Every block written by current code is explicitly delimited, so its pattern is exact.
# ``recovered_transcript`` is the one legacy shape without a footer; it is matched first,
# while the delimiters that follow it are still present to bound it.
_INJECTED_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "recovered_transcript",
        re.compile(
            r"Recovered session transcript[^\n]*\n.*?"
            r"(?=\n[ \t]*##[ \t]|\n[ \t]*<<<|\n[ \t]*\[\w+ superseded|\Z)",
            re.S,
        ),
    ),
    (
        "orchestrator_history",
        re.compile(
            rf"{re.escape(_HISTORY_BLOCK_HEADER)}.*?{re.escape(_HISTORY_BLOCK_FOOTER)}",
            re.S,
        ),
    ),
    (
        "game_knowledge",
        re.compile(
            r"<<<PRIOR GAME KNOWLEDGE>>>.*?<<<END PRIOR GAME KNOWLEDGE>>>",
            re.S,
        ),
    ),
    (
        "canonical_lineage",
        re.compile(
            r"## PRIOR-LEVEL CANONICAL LINEAGE.*?## END PRIOR-LEVEL CANONICAL LINEAGE",
            re.S,
        ),
    ),
    (
        "failure_delta",
        re.compile(
            r"## CURRENT-LEVEL FAILURE DELTA.*?## END CURRENT-LEVEL FAILURE DELTA",
            re.S,
        ),
    ),
)


def strip_injected_blocks(text: str) -> tuple[str, list[dict[str, object]]]:
    """Replace harness-injected blocks with one-line references.

    Returns the rewritten text plus a reference per removed block, carrying the kind,
    byte size and sha256 so the original can still be identified and audited.
    """
    refs: list[dict[str, object]] = []
    rewritten = text
    for kind, pattern in _INJECTED_BLOCK_PATTERNS:
        def _replace(match: re.Match[str], kind: str = kind) -> str:
            body = match.group(0)
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            refs.append(
                {
                    "kind": kind,
                    "bytes": len(body.encode("utf-8")),
                    "sha256": digest,
                }
            )
            return f"[{kind} superseded by current version - omitted, sha256={digest[:12]}]"

        rewritten = pattern.sub(_replace, rewritten)
    return rewritten, refs


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _compact_text(value: object, limit: int) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


@dataclass(slots=True)
class TranscriptCall:
    sequence: int
    agent_id: int
    parent_id: int | None
    prompt: str
    started_at: str = field(default_factory=_now_iso)
    reasoning_text: str = ""
    output_text: str = ""
    extra_chunks: list[dict[str, object]] = field(default_factory=list)
    reasoning_chunks: int = 0
    output_chunks: int = 0
    other_chunks: int = 0
    result: str | None = None
    ended_at: str | None = None

    def append_chunk(
        self,
        *,
        role: str,
        chunk_type: str | None,
        content: object,
    ) -> None:
        text = "" if content is None else str(content)
        normalized_type = (chunk_type or "").strip()
        if normalized_type == "reasoning":
            self.reasoning_text += text
            self.reasoning_chunks += 1
            return
        if normalized_type == "output_text":
            self.output_text += text
            self.output_chunks += 1
            return
        if normalized_type == "usage" or not normalized_type:
            return
        self.other_chunks += 1
        self.extra_chunks.append(
            {
                "role": role,
                "chunk_type": normalized_type,
                "content": text,
            }
        )

    def finalize(self, result: object) -> None:
        self.result = str(result)
        self.ended_at = _now_iso()

    def to_snapshot(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "agent_id": self.agent_id,
            "parent_id": self.parent_id,
            "prompt": self.prompt,
            "started_at": self.started_at,
            "reasoning_text": self.reasoning_text,
            "output_text": self.output_text,
            "extra_chunks": [dict(chunk) for chunk in self.extra_chunks],
            "reasoning_chunks": self.reasoning_chunks,
            "output_chunks": self.output_chunks,
            "other_chunks": self.other_chunks,
            "result": self.result,
            "ended_at": self.ended_at,
        }

    @classmethod
    def from_snapshot(cls, payload: dict[str, Any]) -> "TranscriptCall":
        extra_chunks_raw = payload.get("extra_chunks", [])
        extra_chunks: list[dict[str, object]] = []
        if isinstance(extra_chunks_raw, list):
            for chunk in extra_chunks_raw:
                if isinstance(chunk, dict):
                    extra_chunks.append(dict(chunk))
        call = cls(
            sequence=int(payload.get("sequence", 0) or 0),
            agent_id=int(payload.get("agent_id", 0) or 0),
            parent_id=(
                int(payload["parent_id"])
                if payload.get("parent_id") is not None
                else None
            ),
            prompt=str(payload.get("prompt", "")),
            started_at=str(payload.get("started_at", _now_iso())),
            reasoning_text=str(payload.get("reasoning_text", "")),
            output_text=str(payload.get("output_text", "")),
            extra_chunks=extra_chunks,
            reasoning_chunks=int(payload.get("reasoning_chunks", 0) or 0),
            output_chunks=int(payload.get("output_chunks", 0) or 0),
            other_chunks=int(payload.get("other_chunks", 0) or 0),
            result=(
                str(payload["result"])
                if payload.get("result") is not None
                else None
            ),
            ended_at=(
                str(payload["ended_at"])
                if payload.get("ended_at") is not None
                else None
            ),
        )
        return call


class SessionTranscript:
    """
    Shared record of agent dialogue for a run.

    The store keeps one structured record per agent call. Each record captures
    the prompt, streamed reasoning/output text, and the final result. This is
    intentionally lighter-weight than a full hidden-model-state restore, but it
    gives checkpoint restarts a faithful dialogue trail to continue from.
    """

    calls: list[TranscriptCall]
    _open_calls: dict[int, TranscriptCall]
    _next_sequence: int

    def __init__(self) -> None:
        self.calls = []
        self._open_calls = {}
        self._next_sequence = 1

    @property
    def count(self) -> int:
        return len(self.calls)

    def record_call_enter(
        self,
        *,
        agent_id: int,
        parent_id: int | None,
        prompt: object,
    ) -> TranscriptCall:
        call = TranscriptCall(
            sequence=self._next_sequence,
            agent_id=agent_id,
            parent_id=parent_id,
            prompt=str(prompt),
        )
        self._next_sequence += 1
        self.calls.append(call)
        self._open_calls[agent_id] = call
        return call

    def record_chunk(
        self,
        *,
        agent_id: int,
        role: str,
        content: object,
        chunk_type: str | None,
    ) -> None:
        call = self._open_calls.get(agent_id)
        if call is None:
            return
        call.append_chunk(role=role, chunk_type=chunk_type, content=content)

    def record_call_exit(self, *, agent_id: int, result: object) -> None:
        call = self._open_calls.pop(agent_id, None)
        if call is None:
            return
        call.finalize(result)

    @staticmethod
    def _call_snapshot_payload(call: TranscriptCall) -> dict[str, object]:
        return call.to_snapshot()

    def snapshot(self) -> dict[str, object]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "calls": [self._call_snapshot_payload(call) for call in self.calls],
        }

    def load_snapshot(
        self,
        snapshot: dict[str, Any] | list[dict[str, Any]] | None,
        *,
        clear: bool = True,
    ) -> None:
        if clear:
            self.calls = []
            self._open_calls = {}
            self._next_sequence = 1
        if snapshot is None:
            return
        if isinstance(snapshot, dict):
            raw_calls = snapshot.get("calls", [])
        else:
            raw_calls = snapshot
        if not isinstance(raw_calls, list):
            return
        max_sequence = 0
        for raw in raw_calls:
            if not isinstance(raw, dict):
                continue
            call = TranscriptCall.from_snapshot(raw)
            self.calls.append(call)
            max_sequence = max(max_sequence, call.sequence)
        self._open_calls = {}
        self._next_sequence = max_sequence + 1 if max_sequence > 0 else len(self.calls) + 1

    def get(self, i: int, *, snapshot: bool = False) -> TranscriptCall | dict[str, object]:
        call = self.calls[i]
        return call.to_snapshot() if snapshot else call

    def recent(
        self,
        n: int = 10,
        *,
        snapshot: bool = False,
    ) -> list[TranscriptCall] | list[dict[str, object]]:
        selected = self.calls[-n:] if n < len(self.calls) else list(self.calls)
        if snapshot:
            return [call.to_snapshot() for call in selected]
        return list(selected)

    def summaries(self) -> list[str]:
        return [
            f"[{call.sequence}] agent {call.agent_id}"
            f"{'' if call.parent_id is None else f' <- {call.parent_id}'}"
            f": prompt={_compact_text(call.prompt, 72)}"
            f" | output={_compact_text(call.output_text or call.result or '', 72)}"
            for call in self.calls
        ]

    def agent_messages(
        self, *, agent_id: int = 0
    ) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
        """Rebuild one agent's own conversation as a real message sequence.

        Only ``agent_id`` is included, so the result is that agent's own history rather
        than a flattened blob spanning every agent and every level. Harness-injected
        knowledge blocks are replaced by references: the current version is injected
        separately, so re-expanding superseded copies would just nest old knowledge.

        Returns the message list plus the references that were stripped out.
        """
        messages: list[dict[str, str]] = []
        all_refs: list[dict[str, object]] = []
        for call in self.calls:
            if call.agent_id != agent_id:
                continue
            prompt, refs = strip_injected_blocks(call.prompt)
            all_refs.extend(refs)
            if prompt.strip():
                messages.append({"role": "user", "content": prompt})
            reply = call.output_text or (call.result or "")
            if reply.strip():
                messages.append({"role": "assistant", "content": reply})
        return messages, all_refs

    def render_agent_history(self, *, agent_id: int = 0) -> tuple[str, dict[str, object]]:
        """Render one agent's own conversation as a faithful, uncapped transcript.

        The agentica SDK has no API for seeding an agent's message history, so this is
        rendered into the first prompt rather than replayed as native turns. What it
        does guarantee is that the content is that agent's complete own sequence with
        superseded knowledge blocks replaced by references, instead of a tail slice of
        every agent's calls with each field truncated.
        """
        messages, refs = self.agent_messages(agent_id=agent_id)
        stats: dict[str, object] = {
            "agent_id": agent_id,
            "messages": len(messages),
            "stripped_blocks": len(refs),
            "stripped_bytes": sum(int(ref.get("bytes", 0) or 0) for ref in refs),
            "block_refs": refs,
        }
        if not messages:
            stats["rendered_chars"] = 0
            return "", stats
        lines = [
            _HISTORY_BLOCK_HEADER,
            "",
            "Your own messages from the previous levels of this run, "
            "oldest to newest, complete.",
        ]
        for message in messages:
            lines.append(f"\n{_HISTORY_TURN_MARKERS[message['role']]}\n{message['content']}")
        lines.append(f"\n{_HISTORY_BLOCK_FOOTER}")
        rendered = "\n".join(lines)
        stats["rendered_chars"] = len(rendered)
        return rendered, stats

    def retain_selected_history(self, mode: str, *, agent_id: int = 0) -> None:
        """Discard restored raw calls that are outside the selected history input.

        ``clean-full`` keeps only the orchestrator user/assistant content after
        harness-injected blocks are stripped. ``legacy-brief`` is already embedded in
        the current user prompt as one bounded text block, so prior raw calls are
        dropped; the current level's newly recorded calls carry that block forward in
        the same recursive way as B. ``none`` drops all restored calls.
        """
        if mode in {"none", "legacy-brief"}:
            self.load_snapshot(None)
            return
        if mode != "clean-full":
            raise ValueError(f"Unsupported history retention mode: {mode!r}")

        retained: list[dict[str, object]] = []
        for call in self.calls:
            if call.agent_id != agent_id:
                continue
            prompt, _refs = strip_injected_blocks(call.prompt)
            reply = call.output_text or (call.result or "")
            payload = call.to_snapshot()
            payload["prompt"] = prompt
            payload["reasoning_text"] = ""
            payload["output_text"] = reply
            payload["extra_chunks"] = []
            payload["reasoning_chunks"] = 0
            payload["output_chunks"] = 1 if reply else 0
            payload["other_chunks"] = 0
            payload["result"] = reply or None
            retained.append(payload)
        self.load_snapshot({"schema_version": _SCHEMA_VERSION, "calls": retained})

    def brief(self, *, max_calls: int = 12, max_chars: int = 12_000) -> str:
        calls = self.recent(max_calls, snapshot=True)
        if not calls:
            return ""

        lines = [
            "Recovered session transcript (oldest to newest, truncated):",
        ]
        for call in calls:
            agent_id = call["agent_id"]
            parent_id = call["parent_id"]
            header = f"- call {call['sequence']} | agent {agent_id}"
            if parent_id is not None:
                header += f" <- {parent_id}"
            lines.append(header)
            lines.append(f"  prompt: {_compact_text(call['prompt'], 800)}")
            if call.get("reasoning_text"):
                lines.append(
                    f"  reasoning: {_compact_text(call['reasoning_text'], 1200)}"
                )
            if call.get("output_text"):
                lines.append(f"  output: {_compact_text(call['output_text'], 1200)}")
            if call.get("extra_chunks"):
                lines.append(
                    f"  extra_chunks: {len(call['extra_chunks'])}"
                )
            if call.get("result") is not None:
                lines.append(f"  result: {_compact_text(call['result'], 400)}")

        text = "\n".join(lines)
        if len(text) <= max_chars:
            return text

        tail = text[-max_chars:]
        return "Recovered session transcript (truncated):\n..." + tail

    def __repr__(self) -> str:
        return f"SessionTranscript(<{len(self.calls)} calls>)"


class SharedSessionTranscript:
    """Read-only agent-facing view over the shared transcript store."""

    _store: SessionTranscript

    def __init__(self, store: SessionTranscript) -> None:
        self._store = store

    @property
    def count(self) -> int:
        return self._store.count

    def get(self, i: int, *, snapshot: bool = False) -> TranscriptCall | dict[str, object]:
        return self._store.get(i, snapshot=snapshot)

    def recent(
        self,
        n: int = 10,
        *,
        snapshot: bool = False,
    ) -> list[TranscriptCall] | list[dict[str, object]]:
        return self._store.recent(n, snapshot=snapshot)

    def summaries(self) -> list[str]:
        return self._store.summaries()

    def snapshot(self) -> dict[str, object]:
        return self._store.snapshot()

    def agent_messages(
        self, *, agent_id: int = 0
    ) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
        return self._store.agent_messages(agent_id=agent_id)

    def render_agent_history(self, *, agent_id: int = 0) -> tuple[str, dict[str, object]]:
        return self._store.render_agent_history(agent_id=agent_id)

    def brief(self, *, max_calls: int = 12, max_chars: int = 12_000) -> str:
        return self._store.brief(max_calls=max_calls, max_chars=max_chars)

    def __repr__(self) -> str:
        return f"SharedSessionTranscript(<{self.count} calls>)"
