"""
Implementation of agentica.logging.AgentListener that pushes all agent lifecycle
events to the EventServer over WebSocket.
"""

from typing import override

from agentica.common import Chunk
from agentica.logging.agent_logger import AgentLogger, DefaultLogId, LogId

from .events import (
    AgentCallEnterEvent,
    AgentCallExitEvent,
    AgentChunkEvent,
    AgentSpawnEvent,
)
from .server import EventServer
from .tracker import UsageTracker
from ..scope.transcript import SessionTranscript


def _log_id_int(lid: LogId) -> int:
    """
    Extract the integer id from a LogId, working around the DefaultLogId.lid typo.
    """
    return lid.id  # type: ignore[union-attr]


class WsLogger(AgentLogger):
    """
    AgentLogger that serialises lifecycle and chunk events to an EventServer.
    """

    local_id: LogId | None
    parent_local_id: LogId | None

    def __init__(
        self,
        server: EventServer | None = None,
        tracker: UsageTracker | None = None,
        transcript_store: SessionTranscript | None = None,
    ) -> None:
        self.local_id = None
        self.parent_local_id = None
        self._server = server
        self._tracker = tracker
        self._transcript_store = transcript_store

    @override
    def should_stream(self) -> bool:
        return True

    @override
    def on_spawn(self) -> None:
        if self.local_id is None:
            self.local_id = DefaultLogId()
        if self._server is not None:
            self._server.push(
                AgentSpawnEvent(
                    agent_id=_log_id_int(self.local_id),
                    parent_id=_log_id_int(self.parent_local_id)
                    if self.parent_local_id is not None
                    else None,
                )
            )

    @override
    def on_call_enter(
        self, user_prompt: str, parent_local_id: LogId | None = None
    ) -> None:
        self.parent_local_id = parent_local_id
        assert self.local_id is not None
        if self._transcript_store is not None:
            self._transcript_store.record_call_enter(
                agent_id=_log_id_int(self.local_id),
                parent_id=_log_id_int(parent_local_id)
                if parent_local_id is not None
                else None,
                prompt=user_prompt,
            )
        if self._server is not None:
            self._server.push(
                AgentCallEnterEvent(
                    agent_id=_log_id_int(self.local_id),
                    parent_id=_log_id_int(parent_local_id)
                    if parent_local_id is not None
                    else None,
                    prompt=user_prompt,
                )
            )

    @override
    def on_call_exit(self, result: object) -> None:
        assert self.local_id is not None
        if self._transcript_store is not None:
            self._transcript_store.record_call_exit(
                agent_id=_log_id_int(self.local_id),
                result=result,
            )
        if self._server is not None:
            self._server.push(
                AgentCallExitEvent(
                    agent_id=_log_id_int(self.local_id),
                    result=str(result),
                )
            )

    @override
    async def on_chunk(self, chunk: Chunk) -> None:
        assert self.local_id is not None
        import sys, time
        if not hasattr(self, '_chunk_count'):
            self._chunk_count = 0
            self._last_chunk_type = None
        
        if chunk.type != self._last_chunk_type and chunk.type not in ('usage', None):
            aid = _log_id_int(self.local_id)
            sys.stdout.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S,%03d')} | INFO | Agent {aid} streaming: {chunk.type} ")
            sys.stdout.flush()
            self._last_chunk_type = chunk.type
            self._chunk_count = 0
            
        if chunk.type in ("reasoning", "output_text"):
            if self._chunk_count % 100 == 0:
                sys.stdout.write(".")
                sys.stdout.flush()
            self._chunk_count += 1
        aid = _log_id_int(self.local_id)
        if self._server is not None:
            self._server.push(
                AgentChunkEvent(
                    agent_id=aid,
                    role=chunk.role.role,
                    content=chunk.content,
                    chunk_type=chunk.type,
                )
            )
        if self._tracker is not None:
            if chunk.type == "usage":
                self._tracker.record_usage(aid, chunk.content)
            else:
                self._tracker.append_reasoning(aid, chunk.type, chunk.content)
        if self._transcript_store is not None:
            self._transcript_store.record_chunk(
                agent_id=aid,
                role=chunk.role.role,
                content=chunk.content,
                chunk_type=chunk.type,
            )
