"""The consolidator's model calls.

The consolidator is a separate, fresh-context instance of the gameplay backbone
(the model in ``ARCGENTICA_MODEL``, through the same Agentica endpoint). Every
turn spawns a new agent, so nothing carries over between turns except what the
controller puts in the next message.

Analysis prompts end with ``prompts/analysis_envelope.txt``: the model either
finishes with a report or asks for read-only evidence, which the controller looks
up in the recorded trajectories and sends back in the next turn.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import os
import re
import threading
from typing import Any, Callable, Protocol


def use_local_agentica_server() -> None:
    """Send the Agentica SDK to the local server when ``S_M_BASE_URL`` is set.

    The SDK prefers the hosted platform whenever ``AGENTICA_API_KEY`` exists, even as an
    empty string (as a copied ``.env.example`` leaves it), and then sends an empty bearer
    token. The harness drops the key in the same case (``harness/agents/__init__.py``).
    """

    if os.environ.get("S_M_BASE_URL", "").strip():
        os.environ.pop("AGENTICA_API_KEY", None)
        os.environ.pop("AGENTICA_BASE_URL", None)
    elif not os.environ.get("AGENTICA_API_KEY", "").strip():
        os.environ.pop("AGENTICA_API_KEY", None)


class Chat(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass
class AgenticaChat:
    """One fresh Agentica agent per turn, on the gameplay backbone.

    Calls may come from several threads at once (segments are analysed in
    parallel); they all run on one background event loop.
    """

    model: str = field(default_factory=lambda: os.getenv("ARCGENTICA_MODEL", "openai/gpt-5.5"))
    reasoning_effort: str = field(default_factory=lambda: os.getenv("COMATE_CONSOLIDATION_EFFORT", "high"))
    calls: int = 0
    _loop: asyncio.AbstractEventLoop | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _event_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(target=self._loop.run_forever, daemon=True).start()
            return self._loop

    def complete(self, system: str, user: str) -> str:
        with self._lock:
            self.calls += 1
        future = asyncio.run_coroutine_threadsafe(self._complete(system, user), self._event_loop())
        return future.result()

    async def _complete(self, system: str, user: str) -> str:
        from agentica import spawn

        use_local_agentica_server()

        agent = await spawn(premise=system, model=self.model, reasoning_effort=self.reasoning_effort)
        try:
            answer = await agent.call(str, user)
        finally:
            await agent.close()
        return str(answer)


class ConsolidationError(RuntimeError):
    """The consolidator did not return a usable report."""


def parse_json(text: str) -> dict[str, Any]:
    """The first JSON object in a model answer (fences and surrounding prose allowed)."""

    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise ConsolidationError("the answer contains no JSON object")
    try:
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ConsolidationError(f"the answer is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConsolidationError("the answer is not a JSON object")
    return payload


def render_input(payload: dict[str, Any]) -> str:
    """The input as titled sections: text verbatim, everything else as JSON."""

    parts = []
    for key, value in payload.items():
        body = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=1)
        parts.append(f"## {key}\n{body}")
    return "Input:\n\n" + "\n\n".join(parts)


def run_analysis(
    chat: Chat,
    system: str,
    payload: dict[str, Any],
    *,
    lookup: Callable[[dict[str, Any]], dict[str, Any]] | None,
    max_evidence_rounds: int = 3,
    max_requests: int = 4,
    max_repairs: int = 2,
) -> dict[str, Any]:
    """Run one analysis prompt to its final report, answering evidence requests.

    ``lookup`` answers one evidence request; ``None`` means the prompt may not ask for
    evidence. An answer that is not one of the two documented forms is sent back with
    what was wrong, up to ``max_repairs`` times.
    """

    evidence: list[dict[str, Any]] = []
    repair: str | None = None
    repairs = rounds = 0
    finish_now = False
    while True:
        message = render_input(payload)
        if evidence:
            message += "\n\nEvidence returned for your earlier requests:\n" + json.dumps(
                evidence, ensure_ascii=False, indent=1
            )
        if finish_now:
            message += "\n\nNo further evidence requests are possible; finish now."
        if repair:
            message += (f"\n\nYour previous answer could not be used: {repair}. Return JSON only, "
                        'either {"status": "final", "report": {...}} or '
                        '{"status": "request_evidence", "requests": [...]}.')
        text = chat.complete(system, message)
        try:
            answer = parse_json(text)
            status = answer.get("status")
            if status is None and isinstance(answer.get("report"), dict):
                status = "final"
            if status is None and isinstance(answer.get("requests"), list):
                status = "request_evidence"
            if status == "final" and isinstance(answer.get("report"), dict):
                return answer["report"]
            if status != "request_evidence":
                raise ConsolidationError(f"the answer has status {status!r} and no report object")
            if finish_now:
                raise ConsolidationError("it asked for evidence after being told to finish")
        except ConsolidationError as exc:
            if repairs >= max_repairs:
                raise ConsolidationError(f"{exc}; last answer began: {text.strip()[:240]!r}") from None
            repairs += 1
            repair = str(exc)
            continue
        repair = None
        requests = [r for r in answer.get("requests") or [] if isinstance(r, dict)][:max_requests]
        if lookup is None or rounds >= max_evidence_rounds:
            evidence.append({"error": "no further evidence requests are possible"})
            finish_now = True
            continue
        rounds += 1
        evidence.extend(lookup(request) for request in requests)
        if not requests:
            evidence.append({"error": "the request list was empty"})
        if rounds >= max_evidence_rounds:
            finish_now = True
