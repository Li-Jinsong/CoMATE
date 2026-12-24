"""
Arcgentica agent — ARC-AGI-3 harness built on the Agentica SDK.
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any, Literal

import numpy as np
from arcengine import FrameData, GameAction, GameState

from agentica import spawn
from agentica.logging import AgentListener
from agents.agent import Agent
from agents.tracing import trace_agent_session
from run_layout import get_run_context, register_exit_hook

from .checkpoint import (
    CheckpointBundle,
    CheckpointManager,
    CheckpointRestoreSpec,
    load_checkpoint_bundle,
)
from .logging.events import UsageSummaryEvent
from .logging.logger import EventServer, WsLogger
from .logging.tracker import UsageTracker
from .model import OPUS_4_6, ModelConfig, resolve_model_config
from .prompts import (
    GAME_REFERENCE,
    consultative_actor_premise,
    consultative_advisor_premise,
    direct_actor_premise,
    premise,
)
from .scope import (
    ActionRecord,
    AdvisorReport,
    BatchActionResult,
    ExperienceStore,
    FinishStatus,
    Frame,
    Memories,
    Memory,
    SessionTranscript,
    SharedMemories,
    SharedSessionTranscript,
    _make_frame_from_grid,
    get_pil,
    show_png,
    snapshot_action_record,
    snapshot_frame,
)


def _get_default_model() -> ModelConfig:
    """Get the default model config from ARCGENTICA_MODEL env var, or OPUS_4_6."""
    name = os.environ.get("ARCGENTICA_MODEL", "")
    resolved = resolve_model_config(name)
    if resolved is not None:
        return resolved
    if name.strip():
        logger.warning(
            "Unknown ARCGENTICA_MODEL=%r; falling back to %s",
            name,
            OPUS_4_6.main_agent_model,
        )
    return OPUS_4_6


logger = logging.getLogger()

_MAX_ENV_REASONING_BYTES = 8_000
_MAX_RETRY_BRIEF_BYTES = 32_000
_MAX_LINEAGE_CONTEXT_BYTES = 128 * 1024
_CUMULATIVE_LINEAGE_CONTEXT_SCHEMA = "arc3.cumulative_lineage_context.v1"
_COMATE_EXPERIENCE_STORE_SCHEMA = "arc3.comate_experience_store.v1"
_KNOWLEDGE_MEMORY_SUMMARY = (
    "Prior-level observations: controls, mechanics, state changes, completion "
    "conditions, and insufficient states"
)
_AGENT_TOPOLOGIES = frozenset({"orchestrated", "direct", "consultative"})
_MAX_CONSULTATIONS_PER_LEVEL = 2


def _validate_consultation_request(
    *,
    uncertainty: str,
    evidence: str,
    rejected_hypotheses: list[str],
    decision_if_resolved: str,
) -> None:
    fields = {
        "uncertainty": uncertainty,
        "evidence": evidence,
        "decision_if_resolved": decision_if_resolved,
    }
    for name, value in fields.items():
        if not isinstance(value, str) or len(value.strip()) < 12:
            raise ValueError(
                f"consult_agent {name} must be a concrete description of at least 12 characters"
            )
        if len(value) > 4000:
            raise ValueError(f"consult_agent {name} must not exceed 4000 characters")
    if not isinstance(rejected_hypotheses, list) or not rejected_hypotheses:
        raise ValueError(
            "consult_agent rejected_hypotheses must name at least one tested or rejected hypothesis"
        )
    if len(rejected_hypotheses) > 8:
        raise ValueError("consult_agent accepts at most 8 rejected hypotheses")
    if any(
        not isinstance(item, str) or len(item.strip()) < 4 or len(item) > 1000
        for item in rejected_hypotheses
    ):
        raise ValueError(
            "consult_agent rejected_hypotheses entries must be concrete strings of 4-1000 characters"
        )


def _reserve_consultation(
    counts_by_level: dict[int, int],
    *,
    level_index: int,
) -> int:
    used = counts_by_level.get(level_index, 0)
    if used >= _MAX_CONSULTATIONS_PER_LEVEL:
        raise ValueError(
            f"consult_agent limit reached: at most "
            f"{_MAX_CONSULTATIONS_PER_LEVEL} consultations per level"
        )
    consultation_index = used + 1
    counts_by_level[level_index] = consultation_index
    return consultation_index


def _agent_topology_from_env() -> str:
    topology = os.environ.get("COMATE_AGENT_TOPOLOGY", "orchestrated").strip().lower()
    if topology not in _AGENT_TOPOLOGIES:
        raise ValueError(
            "COMATE_AGENT_TOPOLOGY must be one of "
            f"{sorted(_AGENT_TOPOLOGIES)}, got {topology!r}"
        )
    return topology


_HISTORY_MODES = frozenset({"none", "legacy-brief", "clean-full"})
_DELAYED_CARD_MEMORY_MODE = "unified-v4-delayed-cards"
_SELF_GATED_CARD_MEMORY_MODE = "unified-v5-self-gated-cards"
_CONTINUITY_MEMORY_MODES = frozenset(
    {
        "unified-v2-continuity",
        "unified-v3-anchors",
        _DELAYED_CARD_MEMORY_MODE,
        _SELF_GATED_CARD_MEMORY_MODE,
    }
)
_DELAYED_CARD_RECALL_NOTICE = (
    "OPTIONAL MEMORY AVAILABLE: Historical cross-trajectory Memory Cards from "
    "earlier levels are now available. They may be incomplete, wrong, or fail to "
    "transfer to the current level. You may inspect the lightweight "
    "memories.card_catalog() for reference, alternative ideas, or inspiration, "
    "then use subject-scoped memories.query_observations(...) when useful. "
    "Prioritize the current frame, your own observations, and your current plan; "
    "you do not need to change course."
)
_GAME_KNOWLEDGE_MEMORY_SCHEMAS = frozenset(
    {
        "arc3.game_knowledge_memory.v1",
        "arc3.game_knowledge_memory.v2",
    }
)
_SUPPORTED_RETRY_BRIEF_SCHEMAS = frozenset(
    {
        "arc3.all_fail_shared_brief.v1",
        "arc3.all_fail_shared_brief.v2",
        "arc3.inherited_prior_brief.v1",
        _CUMULATIVE_LINEAGE_CONTEXT_SCHEMA,
    }
)
_REQUIRED_V2_ANALYZER_CONTRACT = {
    "source_blind": True,
    "inherited_rules_candidate_bound": True,
    "analyzer_game_identity_redacted": True,
    "injected_brief_game_identity_redacted": True,
    "benchmark_specific_mechanism_hints": False,
}
# A direct cumulative-lineage injection context injects the whole canonical lineage, so
# it is not inherited-rule-candidate bound; it must assert direct canonical-lineage
# injection instead. Identity redaction and no-benchmark-hints guarantees are shared.
_REQUIRED_LINEAGE_ANALYZER_CONTRACT = {
    "source_blind": True,
    "analyzer_game_identity_redacted": True,
    "injected_brief_game_identity_redacted": True,
    "benchmark_specific_mechanism_hints": False,
    "direct_canonical_lineage_injection": True,
}
_REQUIRED_KNOWLEDGE_ANALYZER_CONTRACT = {
    "source_blind": True,
    "analyzer_game_identity_redacted": True,
    "injected_brief_game_identity_redacted": True,
    "benchmark_specific_mechanism_hints": False,
    "semantic_knowledge_memory_injection": True,
}
_SHUFFLED_RETRY_BRIEF_FIELDS = (
    "supported",
    "contradictions",
    "encountered_problems",
    "failed_approaches",
    "progress_signals",
    "coverage_gaps",
    "open_questions",
    "do_not_repeat",
    "next_tests",
)


def _apply_route_local_brief_order(injected: dict[str, Any]) -> None:
    order = os.environ.get("COMATE_RETRY_BRIEF_ORDER", "stable").strip().lower()
    if order == "stable":
        return
    if order != "route-shuffled":
        raise RuntimeError(f"Unsupported retry brief order: {order!r}")

    run_version = os.environ.get("COMATE_RUN_VERSION", "").strip()
    seed_material = f"{injected.get('brief_id', '')}:{run_version}"
    seed_digest = hashlib.sha256(seed_material.encode("utf-8")).hexdigest()
    rng = random.Random(int(seed_digest[:16], 16))
    permutations: dict[str, list[int]] = {}

    shared = injected.get("shared_brief")
    if isinstance(shared, dict):
        for field_name in _SHUFFLED_RETRY_BRIEF_FIELDS:
            values = shared.get(field_name)
            if not isinstance(values, list) or len(values) < 2:
                continue
            indexed = list(enumerate(values))
            rng.shuffle(indexed)
            shared[field_name] = [value for _, value in indexed]
            permutations[field_name] = [index for index, _ in indexed]

    abstentions = injected.get("abstentions")
    if isinstance(abstentions, list) and len(abstentions) > 1:
        indexed = list(enumerate(abstentions))
        rng.shuffle(indexed)
        injected["abstentions"] = [value for _, value in indexed]
        permutations["abstentions"] = [index for index, _ in indexed]

    injected["presentation"] = {
        "order": order,
        "seed_fingerprint": seed_digest[:12],
        "permutations": permutations,
    }


_MODEL_HIDDEN_CONTEXT_KEYS = frozenset(
    {
        "schema_version",
        "bundle_id",
        "brief_id",
        "rule_id",
        "trajectory_id",
        "action_id",
        "frame_id",
        "call_id",
        "chunk_id",
        "source_checkpoint",
        "source_lineage_hash",
        "source_knowledge_hash",
        "analyzer_contract",
        "presentation",
    }
)


def _semantic_context_view(value: Any) -> Any:
    """Project an audit artifact into the semantic view exposed to gameplay.

    Evidence references and infrastructure identity stay in the artifact and logs; the
    model receives only the semantic fields. This is a structural projection, not
    content truncation or regex-based rewriting.
    """
    if isinstance(value, dict):
        return {
            key: _semantic_context_view(nested)
            for key, nested in value.items()
            if key not in _MODEL_HIDDEN_CONTEXT_KEYS
            and "evidence_ref" not in key
            and not key.endswith("_refs")
        }
    if isinstance(value, list):
        return [_semantic_context_view(item) for item in value]
    return value


def _history_mode_from_env() -> str:
    mode = os.environ.get("COMATE_HISTORY_MODE", "none").strip().lower() or "none"
    if mode not in _HISTORY_MODES:
        raise RuntimeError(
            f"Unsupported COMATE_HISTORY_MODE={mode!r}; "
            f"expected one of {sorted(_HISTORY_MODES)}."
        )
    return mode


def _knowledge_memory_snapshot_entry(
    payload: dict[str, Any],
    *,
    path: Path,
    game_id: str,
    level_index: int,
) -> dict[str, str]:
    schema = payload.get("schema_version")
    if schema not in _GAME_KNOWLEDGE_MEMORY_SCHEMAS:
        raise RuntimeError(
            f"Knowledge memory has an unexpected schema {schema!r}: {path}"
        )
    game_prefix = game_id.split("-", 1)[0].lower()
    memory_game = payload.get("game")
    if not isinstance(memory_game, str) or memory_game.strip().lower() != game_prefix:
        raise RuntimeError(
            f"Knowledge memory game {memory_game!r} does not match runtime "
            f"game {game_id!r}: {path}"
        )
    through_level = payload.get("through_level")
    expected_through_level = level_index - 1
    if through_level != expected_through_level:
        raise RuntimeError(
            f"Knowledge memory through_level {through_level!r} does not match "
            f"runtime level {level_index} (expected {expected_through_level}): {path}"
        )
    knowledge = payload.get("knowledge")
    if not isinstance(knowledge, dict):
        raise RuntimeError(f"Knowledge memory has no knowledge object: {path}")
    generated_at = payload.get("generated_at")
    if not isinstance(generated_at, str) or not generated_at.strip():
        raise RuntimeError(f"Knowledge memory has no generated_at timestamp: {path}")
    try:
        datetime.fromisoformat(generated_at)
    except ValueError as exc:
        raise RuntimeError(
            f"Knowledge memory generated_at is not an ISO timestamp: {path}"
        ) from exc
    return {
        "summary": _KNOWLEDGE_MEMORY_SUMMARY,
        "details": json.dumps(
            knowledge,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        "timestamp": generated_at,
    }


def _load_knowledge_memory_entry_from_env(
    game_id: str,
    level_index: int,
) -> tuple[dict[str, str] | None, dict[str, Any] | None]:
    raw_path = os.environ.get("COMATE_KNOWLEDGE_MEMORY_PATH", "").strip()
    if not raw_path:
        return None, None
    path = Path(raw_path).expanduser().resolve()
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Could not read knowledge memory {path}: {exc}") from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Knowledge memory is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Knowledge memory must be a JSON object: {path}")
    entry = _knowledge_memory_snapshot_entry(
        payload,
        path=path,
        game_id=game_id,
        level_index=level_index,
    )
    entry_body = json.dumps(entry, ensure_ascii=False, sort_keys=True)
    audit = {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "through_level": payload.get("through_level"),
        "summary": entry["summary"],
        "timestamp": entry["timestamp"],
        "details_bytes": len(entry["details"].encode("utf-8")),
        "entry_sha256": hashlib.sha256(entry_body.encode("utf-8")).hexdigest(),
    }
    return entry, audit


def _load_experience_store_from_env(
    game_id: str,
    level_index: int,
) -> tuple[ExperienceStore | None, dict[str, Any] | None]:
    raw_path = os.environ.get("COMATE_EXPERIENCE_STORE_PATH", "").strip()
    if not raw_path:
        return None, None
    path = Path(raw_path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not load CoMATE experience store {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"CoMATE experience store must be a JSON object: {path}")
    if payload.get("schema_version") != _COMATE_EXPERIENCE_STORE_SCHEMA:
        raise RuntimeError(
            f"Unexpected CoMATE experience schema {payload.get('schema_version')!r}: {path}"
        )
    game_prefix = game_id.split("-", 1)[0].lower()
    if str(payload.get("game", "")).strip().lower() != game_prefix:
        raise RuntimeError(
            f"CoMATE experience game {payload.get('game')!r} does not match "
            f"runtime game {game_id!r}: {path}"
        )
    expected_through_level = level_index - 1
    if payload.get("through_level") != expected_through_level:
        raise RuntimeError(
            f"CoMATE experience through_level {payload.get('through_level')!r} "
            f"does not match runtime level {level_index} "
            f"(expected {expected_through_level}): {path}"
        )
    store = ExperienceStore.from_path(path)
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return store, {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "through_level": payload.get("through_level"),
        "records": len(payload.get("records") or []),
        "bytes": len(body.encode("utf-8")),
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }


def _merge_knowledge_memory_snapshot(
    snapshot: list[dict[str, Any]] | None,
    entry: dict[str, str] | None,
) -> list[dict[str, Any]]:
    merged = [
        dict(item)
        for item in (snapshot or [])
        if isinstance(item, dict) and item.get("summary") != _KNOWLEDGE_MEMORY_SUMMARY
    ]
    if entry is not None:
        merged.append(dict(entry))
    return merged


def _load_retry_brief(
    game_id: str,
    level_index: int,
    *,
    lineage_present: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Load a benchmark-visible retry brief supplied by the outer controller.

    ``COMATE_RETRY_BRIEF_PATH`` carries the current-level FAILURE DELTA
    (``arc3.all_fail_shared_brief.v2``). For legacy artifacts it may still carry a
    canonical-lineage injection context, which the caller re-routes to the lineage
    channel. ``lineage_present`` only affects the delta prompt wording so the delta
    reads as a supplement to (never a replacement for) a separately injected lineage.
    """
    raw_path = os.environ.get("COMATE_RETRY_BRIEF_PATH", "").strip()
    if not raw_path:
        return None, ""

    path = Path(raw_path).expanduser().resolve()
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Could not read retry brief {path}: {exc}") from exc
    if len(raw) > _MAX_LINEAGE_CONTEXT_BYTES:
        raise RuntimeError(
            f"Injected context {path} is {len(raw)} bytes; "
            f"limit is {_MAX_LINEAGE_CONTEXT_BYTES}."
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Retry brief is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Retry brief must be a JSON object: {path}")
    schema_version = payload.get("schema_version")
    if schema_version not in _SUPPORTED_RETRY_BRIEF_SCHEMAS:
        raise RuntimeError(f"Retry brief has an unexpected schema: {path}")
    if schema_version == _CUMULATIVE_LINEAGE_CONTEXT_SCHEMA:
        return _load_lineage_context(payload, path, len(raw), game_id, level_index)
    # Current-failure and prior-only briefs stay under the 32 KB runtime cap.
    if len(raw) > _MAX_RETRY_BRIEF_BYTES:
        raise RuntimeError(
            f"Retry brief {path} is {len(raw)} bytes; limit is {_MAX_RETRY_BRIEF_BYTES}."
        )
    if schema_version in {
        "arc3.all_fail_shared_brief.v2",
        "arc3.inherited_prior_brief.v1",
    } and not isinstance(payload.get("inherited_core_rules"), list):
        raise RuntimeError(f"Retry brief has no inherited_core_rules list: {path}")
    contract = payload.get("analyzer_contract")
    if not isinstance(contract, dict) or contract.get("source_blind") is not True:
        raise RuntimeError(f"Retry brief is not marked source-blind: {path}")
    if schema_version in {
        "arc3.all_fail_shared_brief.v2",
        "arc3.inherited_prior_brief.v1",
    }:
        for key, expected in _REQUIRED_V2_ANALYZER_CONTRACT.items():
            if contract.get(key) != expected:
                raise RuntimeError(
                    f"Retry brief analyzer_contract.{key} must equal {expected!r}: {path}"
                )
    if not isinstance(payload.get("source_checkpoint"), dict):
        raise RuntimeError(f"Retry brief has no source_checkpoint identity: {path}")

    brief_game = payload.get("game")
    game_prefix = game_id.split("-", 1)[0].lower()
    if isinstance(brief_game, str) and brief_game.strip().lower() != game_prefix:
        raise RuntimeError(
            f"Retry brief game {brief_game!r} does not match runtime game {game_id!r}."
        )
    brief_level = payload.get("level_index")
    if not isinstance(brief_level, int) or brief_level != level_index:
        raise RuntimeError(
            f"Retry brief level {brief_level!r} does not match runtime level {level_index}."
        )

    audit_bound = {
        "schema_version": payload.get("schema_version"),
        "brief_kind": payload.get("brief_kind", "current_failure"),
        "level_index": payload.get("level_index"),
        "brief_id": hashlib.sha256(
            str(payload.get("bundle_id", "")).encode("utf-8")
        ).hexdigest()[:16],
        "inherited_core_rules": payload.get("inherited_core_rules", []),
        "shared_brief": payload.get("shared_brief", {}),
        "abstentions": payload.get("abstentions", []),
    }
    injected = _semantic_context_view(audit_bound)
    _apply_route_local_brief_order(injected)
    presentation_note = ""
    if injected.get("presentation"):
        presentation_note = (
            "Peer items in this copy are independently reordered for this route. "
            "Their order does not encode priority; choose using live evidence.\n"
        )
    prior_only = injected.get("brief_kind") == "prior_only"
    rendered = json.dumps(injected, ensure_ascii=False, indent=2)
    if prior_only:
        prompt = dedent(
            f"""
            ## CROSS-TRAJECTORY RETRY BRIEF

            The JSON below summarizes source-blind benchmark-visible experience for the
            current level. This is a fresh-level prior-only brief. It contains
            accumulated prior-level experience plus the current checkpoint-entry view,
            but no current-level failed attempts. Treat current-level action effects and
            completion conditions as untested.
            Treat every statement as fallible evidence, not ground truth. Verify
            it against the live frame, preserve contradictions and abstentions, and do not
            blindly replay a failed sequence. Decide which workers, if any, need it.
            `inherited_core_rules` contains mechanics or completion constraints validated on
            earlier successful levels. Use actionable inherited rules as default constraints
            unless live evidence contradicts them; do not discard them merely because the
            current failed attempts did not re-demonstrate them.
            A structured copy is also available as `retry_brief`.
            {presentation_note}

            {rendered}

            ## END CROSS-TRAJECTORY RETRY BRIEF
            """
        ).strip()
        return injected, prompt + "\n\n"
    # Current-level FAILURE DELTA. It supplements game knowledge (when one is
    # separately injected) rather than replacing it.
    supplement_note = (
        "It supplements the prior-level game knowledge injected above; it does not "
        "replace it. Game knowledge stays the long-term prior context, "
        "and this delta only adds what this level's current attempts learned and the "
        "problems they hit."
        if lineage_present
        else (
            "There is no separately injected prior-level prompt block at this level, "
            "so this delta is the only extra prompt context."
        )
    )
    prompt = dedent(
        f"""
        ## CURRENT-LEVEL FAILURE DELTA

        The JSON below is a source-blind, benchmark-visible FAILURE DELTA for the current
        level. Its shared_brief summarizes separately sampled failed attempts from this
        same level-entry checkpoint: both what they learned and the problems they hit
        (`shared_brief.encountered_problems`). {supplement_note}
        Treat every statement as fallible evidence, not ground truth. Verify it against
        the live frame, preserve contradictions and abstentions, and do not blindly
        replay a failed sequence. Decide which workers, if any, need it.
        `inherited_core_rules` holds targeted assessments of mechanics or completion
        constraints from earlier successful levels. Use them as fallible constraints
        unless live evidence contradicts them.
        A structured copy is also available as `failure_delta` (aliased as `retry_brief`).
        {presentation_note}

        {rendered}

        ## END CURRENT-LEVEL FAILURE DELTA
        """
    ).strip()
    return injected, prompt + "\n\n"


def _load_lineage_context(
    payload: dict[str, Any],
    path: Path,
    size_bytes: int,
    game_id: str,
    level_index: int,
) -> tuple[dict[str, Any], str]:
    """Load a direct canonical-lineage injection context.

    This is accumulated source-blind prior-level knowledge for the level the agent is
    entering. It never contains current-level attempts. It stays below a 128 KiB cap;
    the 32 KB retry-brief cap is reserved for current-failure briefs.
    """
    if size_bytes > _MAX_LINEAGE_CONTEXT_BYTES:
        raise RuntimeError(
            f"Lineage context {path} is {size_bytes} bytes; "
            f"limit is {_MAX_LINEAGE_CONTEXT_BYTES}."
        )
    if not isinstance(payload.get("canonical_lineage"), dict):
        raise RuntimeError(f"Lineage context has no canonical_lineage object: {path}")
    contract = payload.get("analyzer_contract")
    if not isinstance(contract, dict) or contract.get("source_blind") is not True:
        raise RuntimeError(f"Lineage context is not marked source-blind: {path}")
    for key, expected in _REQUIRED_LINEAGE_ANALYZER_CONTRACT.items():
        if contract.get(key) != expected:
            raise RuntimeError(
                f"Lineage context analyzer_contract.{key} must equal {expected!r}: {path}"
            )
    if not isinstance(payload.get("source_checkpoint"), dict):
        raise RuntimeError(f"Lineage context has no source_checkpoint identity: {path}")

    brief_game = payload.get("game")
    game_prefix = game_id.split("-", 1)[0].lower()
    if isinstance(brief_game, str) and brief_game.strip().lower() != game_prefix:
        raise RuntimeError(
            f"Lineage context game {brief_game!r} does not match runtime game {game_id!r}."
        )
    brief_level = payload.get("level_index")
    if not isinstance(brief_level, int) or brief_level != level_index:
        raise RuntimeError(
            f"Lineage context level {brief_level!r} does not match runtime level {level_index}."
        )

    injected = {
        "schema_version": payload.get("schema_version"),
        "brief_kind": "cumulative_lineage",
        "level_index": payload.get("level_index"),
        "target_level": payload.get("target_level", payload.get("level_index")),
        "brief_id": hashlib.sha256(
            str(payload.get("bundle_id", "")).encode("utf-8")
        ).hexdigest()[:16],
        "canonical_lineage": payload.get("canonical_lineage", {}),
        "lineage_trim": payload.get("lineage_trim", {}),
    }
    rendered = json.dumps(injected, ensure_ascii=False, indent=2)
    prompt = dedent(
        f"""
        ## PRIOR-LEVEL CANONICAL LINEAGE

        The JSON below is accumulated source-blind prior-level knowledge distilled from
        every completed prior level of this game. It contains no current-level attempts
        and no current-level outcomes. Every statement is fallible prior evidence, not
        ground truth: verify it against the live frame before relying on it, preserve
        contradictions and abstentions, and never replay a prior route blindly.
        A structured copy is also available as `lineage_context`.

        {rendered}

        ## END PRIOR-LEVEL CANONICAL LINEAGE
        """
    ).strip()
    return injected, prompt + "\n\n"


def _load_knowledge_context(
    payload: dict[str, Any],
    path: Path,
    game_id: str,
    level_index: int,
) -> tuple[dict[str, Any], str]:
    """Load the compact semantic knowledge memory for the level being entered.

    This is the online channel. The full evidence lineage keeps accumulating offline and
    is never injected; only this distilled memory reaches gameplay.
    """
    memory = payload.get("knowledge_memory")
    if not isinstance(memory, dict):
        raise RuntimeError(f"Knowledge context has no knowledge_memory object: {path}")
    contract = payload.get("analyzer_contract")
    if not isinstance(contract, dict) or contract.get("source_blind") is not True:
        raise RuntimeError(f"Knowledge context is not marked source-blind: {path}")
    for key, expected in _REQUIRED_KNOWLEDGE_ANALYZER_CONTRACT.items():
        if contract.get(key) != expected:
            raise RuntimeError(
                f"Knowledge context analyzer_contract.{key} must equal {expected!r}: {path}"
            )
    if not isinstance(payload.get("source_checkpoint"), dict):
        raise RuntimeError(
            f"Knowledge context has no source_checkpoint identity: {path}"
        )

    brief_game = payload.get("game")
    game_prefix = game_id.split("-", 1)[0].lower()
    if isinstance(brief_game, str) and brief_game.strip().lower() != game_prefix:
        raise RuntimeError(
            f"Knowledge context game {brief_game!r} does not match runtime game {game_id!r}."
        )
    brief_level = payload.get("level_index")
    if not isinstance(brief_level, int) or brief_level != level_index:
        raise RuntimeError(
            f"Knowledge context level {brief_level!r} does not match runtime "
            f"level {level_index}."
        )

    knowledge = (
        memory.get("knowledge") if isinstance(memory.get("knowledge"), dict) else memory
    )
    rendered = json.dumps(knowledge, ensure_ascii=False, indent=2)
    prompt = dedent(
        f"""
        Knowledge learned from completed prior levels:

        {rendered}

        Treat this as fallible prior knowledge. The current frame and current
        interactions are authoritative when they disagree with it. A structured copy is
        available as `game_knowledge`; decide which workers, if any, need to receive it.
        """
    ).strip()
    return knowledge, prompt + "\n\n"


def _load_lineage_context_from_env(
    game_id: str,
    level_index: int,
) -> tuple[dict[str, Any] | None, str]:
    """Load the online prior-level knowledge from ``COMATE_LINEAGE_CONTEXT_PATH``.

    This is the dedicated knowledge channel, independent from the current-level failure
    delta in ``COMATE_RETRY_BRIEF_PATH``. It accepts either the compact knowledge
    memory (current online form) or the older full canonical-lineage context.
    """
    raw_path = os.environ.get("COMATE_LINEAGE_CONTEXT_PATH", "").strip()
    if not raw_path:
        return None, ""
    path = Path(raw_path).expanduser().resolve()
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Could not read lineage context {path}: {exc}") from exc
    if len(raw) > _MAX_LINEAGE_CONTEXT_BYTES:
        raise RuntimeError(
            f"Lineage context {path} is {len(raw)} bytes; "
            f"limit is {_MAX_LINEAGE_CONTEXT_BYTES}."
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Lineage context is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Lineage context must be a JSON object: {path}")
    schema = payload.get("schema_version")
    if schema in _GAME_KNOWLEDGE_MEMORY_SCHEMAS:
        return _load_knowledge_context(payload, path, game_id, level_index)
    if schema != _CUMULATIVE_LINEAGE_CONTEXT_SCHEMA:
        raise RuntimeError(
            f"COMATE_LINEAGE_CONTEXT_PATH accepts only "
            f"{sorted(_GAME_KNOWLEDGE_MEMORY_SCHEMAS)} or "
            f"{_CUMULATIVE_LINEAGE_CONTEXT_SCHEMA}: {path}"
        )
    return _load_lineage_context(payload, path, len(raw), game_id, level_index)


def _load_injected_contexts(
    game_id: str,
    level_index: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Load the lineage context and current-level failure delta independently.

    Returns ``(lineage_context, failure_delta, prompt)``. The canonical lineage prompt
    is always placed before the failure-delta prompt so the delta reads as a supplement,
    not a replacement. ``COMATE_LINEAGE_CONTEXT_PATH`` carries the lineage;
    ``COMATE_RETRY_BRIEF_PATH`` carries the current-level failure delta. For legacy
    single-path artifacts, a lineage schema arriving through the retry-brief path is
    re-routed to the lineage channel when no dedicated lineage context was supplied.
    """
    lineage_context, lineage_prompt = _load_lineage_context_from_env(
        game_id, level_index
    )
    brief_payload, brief_prompt = _load_retry_brief(
        game_id, level_index, lineage_present=lineage_context is not None
    )
    failure_delta: dict[str, Any] | None = None
    if brief_payload is not None:
        if brief_payload.get("brief_kind") == "cumulative_lineage":
            # Legacy single-path: a canonical-lineage context came through the
            # retry-brief channel. Treat it as the lineage when none was injected
            # separately; otherwise drop the duplicate copy.
            if lineage_context is None:
                lineage_context, lineage_prompt = brief_payload, brief_prompt
            brief_prompt = ""
        else:
            failure_delta = brief_payload
    prompt = lineage_prompt + brief_prompt
    return lineage_context, failure_delta, prompt


class StopAfterLevelReached(SystemExit):
    # Use SystemExit so agentica does not treat this as a recoverable tool failure.
    def __init__(self, level_index: int) -> None:
        super().__init__(0)
        self.level_index = level_index


def _sanitize_action_reasoning(
    reasoning: dict[str, object] | None,
) -> dict[str, object]:
    if not reasoning:
        return {}
    cleaned = dict(reasoning)
    text = cleaned.get("text")
    if isinstance(text, str):
        encoded = text.encode("utf-8")
        if len(encoded) > _MAX_ENV_REASONING_BYTES:
            cleaned["text"] = encoded[-_MAX_ENV_REASONING_BYTES:].decode(
                "utf-8", errors="ignore"
            )
    else:
        cleaned.pop("text", None)
    return cleaned


ActionName = Literal[
    "RESET",
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION6",
    "ACTION7",
]


class Arcgentica(Agent):
    """ARC-AGI-3 agent harness built on the Agentica SDK."""

    MAX_ACTIONS: int = (
        10_000  # arbitrary override to let agents play for longer (see superclass)
    )

    def __init__(
        self,
        *args: Any,
        model: ModelConfig | None = None,
        visualize: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.model = model if model is not None else _get_default_model()
        self.visualize = visualize or os.environ.get("VISUALIZE", "") == "1"
        self._server: EventServer | None = None
        self._tracker: UsageTracker | None = None
        self._session_transcript_store: SessionTranscript | None = None
        self._session_transcript: SharedSessionTranscript | None = None
        self._history_mode = "none"
        self._knowledge_memory_audit: dict[str, Any] | None = None
        self._experience_store: ExperienceStore | None = None
        self._experience_store_audit: dict[str, Any] | None = None
        self._stop_after_level: int | None = self._load_stop_after_level()
        self._level_action_limit: int | None = self._load_level_action_limit()
        self._route_memory_store: Memories | None = None
        self._step_log_file: Any = None
        self._pending_reasoning: dict[str, object] | None = None
        self._action_log_dir: Path | None = (
            Path(os.environ.get("COMATE_ACTIONS_DIR"))
            if os.environ.get("COMATE_ACTIONS_DIR")
            else None
        )
        self._visualizer_log_dir: Path = Path(
            os.environ.get("COMATE_VISUALIZER_DIR", "visualizer_logs")
        )
        self._memory_log_dir: str = os.environ.get("COMATE_MEMORY_LOG_DIR", "logs/")
        self._action_log_file: Any = None
        self._logged_level: int = -1

    def _log_action(self, action: GameAction, frame: Frame) -> None:
        """
        Append one JSONL line per action. Rotates file on level change.
        """
        if self._action_log_dir is None:
            root = Path(os.environ.get("COMATE_ACTIONS_DIR", "actions_log"))
            self._action_log_dir = root
            self._action_log_dir.mkdir(parents=True, exist_ok=True)

        level = frame.levels_completed
        if level != self._logged_level:
            if self._action_log_file is not None:
                self._action_log_file.close()
            path = self._action_log_dir / f"level_{level}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._action_log_file = open(path, "a")
            self._logged_level = level

        entry = {
            "action": action.name,
            "count": self.action_counter,
            "level": level,
            "state": frame.state.name,
            "level_non_reset_action_count": frame.level_non_reset_action_count,
            "optional_memory_available": frame.optional_memory_available,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if action.is_complex():
            entry["x"] = action.action_data.x
            entry["y"] = action.action_data.y

        self._action_log_file.write(json.dumps(entry) + "\n")
        self._action_log_file.flush()

    def _close_action_log(self) -> None:
        if self._action_log_file is not None:
            self._action_log_file.close()
            self._action_log_file = None

    def do_action_request(self, action: GameAction) -> FrameData:
        data = action.action_data.model_dump()
        reasoning = _sanitize_action_reasoning(self._pending_reasoning)
        self._pending_reasoning = None
        raw = self.arc_env.step(action, data=data, reasoning=reasoning)
        return self._convert_raw_frame_data(raw)

    # Required abstract methods (not used since we override main)
    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        raise NotImplementedError("Arcgentica agent overrides main()")

    def _make_submit_action(
        self,
        server: EventServer | None = None,
        *,
        checkpoint_manager: CheckpointManager | None = None,
        memory_store: Memories | None = None,
        session_transcript_store: SessionTranscript | None = None,
        run_context_payload: dict[str, object] | None = None,
    ):
        """
        Create the submit_action tool function for the agentica agent.
        Returns:
            (
                submit_action,
                history,
                get_step,
                step_frames,
                history_records,
                steps_for_level,
                current_frame,
                current_step_id,
                safe_batch_action,
            )
        """

        _MAX_HISTORY = 2000

        last_available: list[int] = []
        has_moves_since_reset: bool = False
        last_frame: Frame | None = None
        _step_counter: int = 0
        _step_records: list[ActionRecord] = []
        _action_history: deque[tuple[str, Frame]] = deque(maxlen=_MAX_HISTORY)
        _win_history: list[tuple[str, Frame]] = []
        _level_non_reset_actions: dict[int, int] = {}

        def _make_visible_frames(
            raw: FrameData,
            main_frame: Frame,
            prev_levels_completed: int | None,
        ) -> tuple[Frame, ...]:
            if len(raw.frame) <= 1:
                return (main_frame,)

            level_transition = (
                prev_levels_completed is not None
                and raw.levels_completed > prev_levels_completed
            )
            last_index = len(raw.frame) - 1
            frames: list[Frame] = []
            for index, grid in enumerate(raw.frame):
                if index == last_index:
                    frames.append(main_frame)
                    continue
                if (
                    index == 0
                    and level_transition
                    and main_frame.winning_frame is not None
                ):
                    frames.append(main_frame.winning_frame)
                    continue
                frame_levels_completed = (
                    prev_levels_completed
                    if level_transition and prev_levels_completed is not None
                    else raw.levels_completed
                )
                frame_state = GameState.NOT_FINISHED if level_transition else raw.state
                frames.append(
                    _make_frame_from_grid(
                        grid,
                        state=frame_state,
                        levels_completed=frame_levels_completed,
                        win_levels=raw.win_levels,
                        game_id=raw.game_id,
                    )
                )
            return tuple(frames)

        def _build_record(
            action: GameAction,
            raw: FrameData,
            *,
            auto_reset: bool = False,
            replay: bool = False,
            x: int | None = None,
            y: int | None = None,
        ) -> Frame:
            nonlocal _step_counter, last_available, has_moves_since_reset, last_frame
            _step_counter += 1
            step_id = _step_counter
            prev_lc = last_frame.levels_completed if last_frame is not None else None
            level_before = prev_lc if prev_lc is not None else raw.levels_completed
            if action is not GameAction.RESET and not replay:
                _level_non_reset_actions[level_before] = (
                    _level_non_reset_actions.get(level_before, 0) + 1
                )
            transition_happened = step_id == 1 or (
                prev_lc is not None and raw.levels_completed > prev_lc
            )
            runtime_notice: str | None = None
            optional_memory_available = False
            recall_unlocked_on_transition = False
            if (
                memory_store is not None
                and memory_store.card_recall_enabled
                and memory_store.card_recall_level_index == level_before
                and not replay
            ):
                level_action_count = _level_non_reset_actions.get(level_before, 0)
                if action is not GameAction.RESET and memory_store.unlock_card_recall(
                    level_action_count=level_action_count,
                    step_id=step_id,
                ):
                    runtime_notice = _DELAYED_CARD_RECALL_NOTICE
                    recall_unlocked_on_transition = transition_happened
                    print(f"\n[{runtime_notice}]\n", flush=True)
                optional_memory_available = memory_store.card_recall_available and (
                    not transition_happened or recall_unlocked_on_transition
                )
            frame_level_action_count = (
                _level_non_reset_actions.get(level_before, 0)
                if not transition_happened or recall_unlocked_on_transition
                else 0
            )
            last_available = raw.available_actions
            self.append_frame(raw)
            if action is not GameAction.RESET:
                self.action_counter += 1
            if action is GameAction.RESET:
                has_moves_since_reset = False
            elif (
                last_frame is not None
                and raw.levels_completed > last_frame.levels_completed
            ):
                has_moves_since_reset = False
            else:
                has_moves_since_reset = True
            logger.info(
                f"{self.game_id} - {action.name} (#{step_id}): "
                f"count {self.action_counter}, "
                f"level {raw.levels_completed}/{raw.win_levels}"
            )
            frame = Frame(
                raw,
                prev_levels_completed=prev_lc,
                level_non_reset_action_count=frame_level_action_count,
                optional_memory_available=optional_memory_available,
                runtime_notice=runtime_notice,
            )
            last_frame = frame
            visible_frames = _make_visible_frames(raw, frame, prev_lc)
            extra_count = max(0, len(visible_frames) - 1)
            rec = ActionRecord(
                step_id=step_id,
                action_name=action.name,
                x=x,
                y=y,
                level_before=level_before,
                level_after=raw.levels_completed,
                state_after=raw.state.name,
                auto_reset=auto_reset,
                frame=frame,
                frames=visible_frames,
                extra_grid_count=extra_count,
            )
            _step_records.append(rec)
            _action_history.append((action.name, frame))
            if frame.winning_frame is not None:
                _win_history.append((action.name, frame))
            self._log_action(action, frame)
            if not replay:
                self._log_step(rec)
            if checkpoint_manager is not None and transition_happened:
                try:
                    checkpoint_manager.write_entry_level_checkpoint(
                        checkpoint_id=f"entry_level_{raw.levels_completed}",
                        level_index=raw.levels_completed,
                        step_id=step_id,
                        current_frame=frame,
                        replay_records=[
                            record for record in _step_records if record.step_id > 1
                        ],
                        memory_store=memory_store,
                        transcript_store=session_transcript_store,
                        solved_frame=frame.winning_frame,
                        run_context=run_context_payload,
                    )
                except Exception:
                    logger.exception(
                        "Failed to write checkpoint for level %s step %s",
                        raw.levels_completed,
                        step_id,
                    )
            if server is not None:
                cx = action.action_data.x if action.is_complex() else None
                cy = action.action_data.y if action.is_complex() else None
                server.push_game_action(
                    action.name,
                    frame,
                    step_id,
                    click_x=cx,
                    click_y=cy,
                )
                if self._tracker is not None:
                    t = self._tracker.total_usage()
                    server.push(
                        UsageSummaryEvent(
                            input_tokens=t.input_tokens,
                            output_tokens=t.output_tokens,
                            cached_tokens=t.cached_tokens,
                            reasoning_tokens=t.reasoning_tokens,
                            total_tokens=t.total_tokens,
                        )
                    )
            if (
                self._stop_after_level is not None
                and transition_happened
                and raw.levels_completed >= self._stop_after_level
            ):
                logger.info(
                    "%s - stopping after reaching level %s due to COMATE_STOP_AFTER_LEVEL=%s",
                    self.game_id,
                    raw.levels_completed,
                    self._stop_after_level,
                )
                self._hard_stop_after_level(raw.levels_completed)
            if (
                self._level_action_limit is not None
                and not replay
                and action is not GameAction.RESET
                and raw.levels_completed == level_before
                and _level_non_reset_actions.get(level_before, 0)
                >= self._level_action_limit
            ):
                logger.info(
                    "%s - stopping on level %s after %s actions due to "
                    "COMATE_LEVEL_ACTION_LIMIT",
                    self.game_id,
                    level_before,
                    self._level_action_limit,
                )
                self._hard_stop_on_budget(level_before)
            return frame

        def _submit_action_core(
            action_name: ActionName | Literal["NOOP"],
            x: int = 0,
            y: int = 0,
            *,
            auto_reset: bool = False,
            replay: bool = False,
        ) -> Frame:
            if action_name.upper() == "NOOP":
                assert last_frame is not None, "NOOP before any RESET"
                return last_frame

            action = GameAction.from_name(action_name)

            if (
                last_frame is not None
                and last_frame.state is GameState.GAME_OVER
                and action is not GameAction.RESET
            ):
                raise ValueError(
                    "Current state is GAME_OVER. "
                    "Only RESET is allowed to replay the current level. "
                    f"{action.name} was not executed."
                )

            if (
                last_available
                and action is not GameAction.RESET
                and action.value not in last_available
            ):
                allowed = [GameAction.from_id(a).name for a in last_available]
                raise ValueError(
                    f"{action.name} is not available. Available actions: {allowed}"
                )

            if action is GameAction.RESET and not has_moves_since_reset:
                if (
                    last_frame is not None
                    and last_frame.state is not GameState.GAME_OVER
                ):
                    logger.info(f"{self.game_id} - RESET skipped (level already clean)")
                    return last_frame

            if action.is_complex():
                action.set_data({"x": x, "y": y})

            if self._tracker is not None:
                reasoning = self._tracker.drain_reasoning()
                if reasoning is not None:
                    reasoning["level"] = (
                        last_frame.levels_completed if last_frame else 0
                    )
                    reasoning["action_count"] = self.action_counter
                self._pending_reasoning = reasoning

            raw = self.take_action(action)
            if raw is None:
                raise RuntimeError(
                    f"{action.name} returned no frame data. "
                    "The server may have rejected the action."
                )
            click_x = x if action.is_complex() else None
            click_y = y if action.is_complex() else None
            return _build_record(
                action,
                raw,
                auto_reset=auto_reset,
                replay=replay,
                x=click_x,
                y=click_y,
            )

        def _submit_action_sync(
            action_name: ActionName | Literal["NOOP"],
            x: int = 0,
            y: int = 0,
            *,
            auto_reset: bool = False,
        ) -> Frame:
            return _submit_action_core(
                action_name,
                x,
                y,
                auto_reset=auto_reset,
                replay=False,
            )

        async def submit_action(
            action_name: ActionName | Literal["NOOP"], x: int = 0, y: int = 0
        ) -> Frame:
            """
            Submit a game action and receive the new frame.

            This is an asynchronous tool. Call it as `await submit_action(...)`.
            `history()` remains synchronous and should not be awaited.
            """
            return _submit_action_sync(action_name, x, y)

        submit_action._sync_impl = _submit_action_sync  # type: ignore[attr-defined]

        def _submit_replay_action(
            action_name: ActionName,
            x: int = 0,
            y: int = 0,
        ) -> Frame:
            return _submit_action_core(action_name, x, y, replay=True)

        self._checkpoint_replay_action = _submit_replay_action

        def history(
            n: int = 50,
            wins_only: bool = False,
            *,
            snapshot: bool = False,
        ) -> list[tuple[str, Frame]] | list[dict[str, object]]:
            """
            Return the last n (action_name, Frame) pairs, oldest first.
            Synchronous -- do NOT await.
            """
            if wins_only:
                entries = _win_history
            else:
                entries = list(_action_history)
            selected = entries[-n:] if n < len(entries) else list(entries)
            if snapshot:
                return [
                    {"action_name": action_name, "frame": snapshot_frame(frame)}
                    for action_name, frame in selected
                ]
            return list(selected)

        def get_step(
            step_id: int,
            *,
            snapshot: bool = False,
            include_frames: bool = True,
        ) -> ActionRecord | dict[str, object] | None:
            """Return the ActionRecord for the given step_id, or None.

            Use snapshot=True when you want plain data for handoff. Snapshot
            dicts include `has_winning_frame`; live ActionRecord objects do not.
            """
            idx = step_id - 1
            if 0 <= idx < len(_step_records):
                record = _step_records[idx]
                if snapshot:
                    return snapshot_action_record(record, include_frames=include_frames)
                return record
            return None

        def step_frames_fn(
            step_id: int,
            *,
            snapshot: bool = False,
        ) -> list[Frame] | list[dict[str, object]] | None:
            """Return all visible Frames for a step, or None if unknown."""
            rec = get_step(step_id)
            if rec is None:
                return None
            assert isinstance(rec, ActionRecord)
            if rec.frames:
                frames = list(rec.frames)
            else:
                frames = [rec.frame] if rec.frame is not None else []
            if snapshot:
                return [snapshot_frame(frame) for frame in frames]
            return frames

        def history_records_fn(
            n: int = 50,
            wins_only: bool = False,
            *,
            snapshot: bool = False,
            include_frames: bool = False,
        ) -> list[ActionRecord] | list[dict[str, object]]:
            """Return the last n ActionRecords, oldest first.

            Snapshot dicts include `has_winning_frame`; live ActionRecord
            objects do not.
            """
            if wins_only:
                entries = [
                    r
                    for r in _step_records
                    if r.frame is not None and r.frame.winning_frame is not None
                ]
            else:
                entries = list(_step_records)
            selected = entries[-n:] if n < len(entries) else list(entries)
            if snapshot:
                return [
                    snapshot_action_record(record, include_frames=include_frames)
                    for record in selected
                ]
            return list(selected)

        def steps_for_level_fn(
            level: int,
            n: int | None = None,
            wins_only: bool = False,
            *,
            snapshot: bool = False,
            include_frames: bool = False,
        ) -> list[ActionRecord] | list[dict[str, object]]:
            """
            Return ActionRecords for actions taken while playing `level`.

            This filters on `record.level_before`, i.e. the level the action
            was taken on. For a winning transition, the solving action belongs
            to the old level even though `level_after` has already advanced.
            Snapshot dicts include `has_winning_frame`; live ActionRecord
            objects do not.
            """
            if wins_only:
                entries = [
                    r
                    for r in _step_records
                    if r.level_before == level
                    and r.frame is not None
                    and r.frame.winning_frame is not None
                ]
            else:
                entries = [r for r in _step_records if r.level_before == level]
            if n is not None and n < len(entries):
                selected = entries[-n:]
            else:
                selected = entries
            if snapshot:
                return [
                    snapshot_action_record(record, include_frames=include_frames)
                    for record in selected
                ]
            return selected

        def current_frame_fn(*, snapshot: bool = False) -> Frame | dict[str, object]:
            """Return the latest Frame. Synchronous -- do NOT await."""
            assert last_frame is not None, "current_frame() before any RESET"
            if snapshot:
                return snapshot_frame(last_frame)
            return last_frame

        def current_step_id_fn() -> int:
            """Return the latest real step id. Synchronous -- do NOT await."""
            return _step_counter

        async def safe_batch_action(
            submit_action_fn,
            action_name: ActionName,
            n: int,
            *,
            x: int = 0,
            y: int = 0,
            stop_on_level_change: bool = True,
            stop_on_win: bool = True,
            stop_on_game_over: bool = True,
        ) -> BatchActionResult:
            """
            Repeat the same action up to `n` times and stop cleanly on important
            state transitions such as level changes, WIN, or GAME_OVER.
            """
            if n < 0:
                raise ValueError("safe_batch_action(n=...) expects n >= 0.")
            if action_name.upper() == "NOOP":
                raise ValueError("safe_batch_action does not accept NOOP.")

            start = current_frame_fn()
            frames: list[Frame] = []
            step_ids: list[int] = []
            stop_reason = "completed"
            for _ in range(n):
                prev_level = current_frame_fn().levels_completed
                try:
                    frame = await submit_action_fn(action_name, x=x, y=y)
                except ValueError as exc:
                    if "Action budget exhausted" in str(exc):
                        stop_reason = "budget_exhausted"
                        break
                    raise
                frames.append(frame)
                step_ids.append(current_step_id_fn())
                if stop_on_win and frame.state is GameState.WIN:
                    stop_reason = "win"
                    break
                if stop_on_game_over and frame.state is GameState.GAME_OVER:
                    stop_reason = "game_over"
                    break
                if stop_on_level_change and frame.levels_completed != prev_level:
                    stop_reason = "level_changed"
                    break
            end_level = current_frame_fn().levels_completed
            return BatchActionResult(
                action_name=action_name,
                requested_repetitions=n,
                completed_repetitions=len(frames),
                stop_reason=stop_reason,
                start_level=start.levels_completed,
                end_level=end_level,
                step_ids=step_ids,
                frames=frames,
                optional_memory_available=(
                    any(frame.optional_memory_available for frame in frames)
                ),
                runtime_notice=next(
                    (
                        frame.runtime_notice
                        for frame in frames
                        if frame.runtime_notice is not None
                    ),
                    None,
                ),
            )

        return (
            submit_action,
            history,
            get_step,
            step_frames_fn,
            history_records_fn,
            steps_for_level_fn,
            current_frame_fn,
            current_step_id_fn,
            safe_batch_action,
        )

    class bounded_submit_action:
        """Awaitable ``submit_action`` wrapper with an action budget.

        Attributes:
            remaining: how many game actions are left.
            used: how many game actions have been spent.
            limit: the total budget this was created with.
        """

        remaining: int
        used: int
        limit: int

        def __init__(self, inner, limit: int) -> None:
            self._inner = inner
            self._limit = limit
            self._used = 0
            self.__class__.__doc__ = dedent(inner.__doc__ or "")

        def _spend_budget(self) -> None:
            if self._used >= self._limit:
                raise ValueError(
                    f"Action budget exhausted: all {self._limit} actions have been used."
                )
            self._used += 1

        def _current_frame_or_none(self) -> Frame | None:
            try:
                return self._inner("NOOP")
            except AssertionError:
                return None

        async def __call__(
            self, action_name: ActionName | Literal["NOOP"], x: int = 0, y: int = 0
        ) -> Frame:
            upper = action_name.upper()
            if upper == "NOOP":
                return self._inner(action_name, x, y)

            if upper == "RESET":
                current = self._current_frame_or_none()
                free_game_over_recovery = (
                    current is not None and current.state is GameState.GAME_OVER
                )
                if not free_game_over_recovery:
                    self._spend_budget()
                return self._inner(action_name, x, y)

            self._spend_budget()
            frame = self._inner(action_name, x, y)
            if frame.state is GameState.GAME_OVER:
                self._inner("RESET", auto_reset=True)
            return frame

        @property
        def remaining(self) -> int:
            """How many game actions are left in this budget."""
            return self._limit - self._used

        @property
        def used(self) -> int:
            """How many game actions have been spent so far."""
            return self._used

        @property
        def limit(self) -> int:
            """The total action budget this was created with."""
            return self._limit

        def __repr__(self) -> str:
            return f"bounded_submit_action({self.used}/{self.limit} used, {self.remaining} remaining)"

    @staticmethod
    def _make_bounded_submit_action(inner, limit: int | None):
        """
        Wrap an existing submit_action, optionally with a hard action budget.

        The returned callable delegates to `inner` for all calls. It shares
        inner's closure state (last_frame, has_moves_since_reset, etc.) so
        RESET guards and NOOP work correctly.

        Args:
            inner: The submit_action to wrap.
            limit: Maximum non-NOOP actions allowed, or None for unlimited.
                RESET normally counts toward the limit. RESET after GAME_OVER is
                allowed without spending budget so the shared game state is left
                playable for the caller.
        """
        if limit is None:
            return inner
        inner_sync = getattr(inner, "_sync_impl", inner)
        return Arcgentica.bounded_submit_action(inner_sync, limit)

    def _make_listener(self):
        """Build a listener constructor, or None if no server is active."""
        server = self._server
        tracker = self._tracker
        transcript_store = self._session_transcript_store
        if server is None and tracker is None and transcript_store is None:
            return None
        return lambda: AgentListener(
            WsLogger(
                server,
                tracker=tracker,
                transcript_store=transcript_store,
            )
        )

    def _scope_metadata(self) -> dict[str, object]:
        hidden = ["COMATE_RUN_ID", "COMATE_RUN_DIR", "COMATE_AGENT_ID"]
        return {
            "COMATE_RUN_ID": os.environ.get("COMATE_RUN_ID", ""),
            "COMATE_RUN_DIR": os.environ.get("COMATE_RUN_DIR", ""),
            "COMATE_AGENT_ID": self.agent_id
            or os.environ.get("COMATE_AGENT_ID", ""),
            "__hidden_names": hidden,
        }

    def _log_injected_knowledge(
        self,
        lineage_context: dict[str, Any] | None,
        failure_delta: dict[str, Any] | None,
    ) -> None:
        """Record what knowledge this route was given, so six-route parity is checkable.

        Writes ``injected_knowledge.json`` next to the run's other artifacts. Comparing
        the hashes across the six routes of a level is what turns "all routes got the
        same knowledge" from an assumption into a verifiable fact.
        """

        def _digest(payload: dict[str, Any] | None) -> dict[str, Any] | None:
            if not payload:
                return None
            body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            is_v2_knowledge = {
                "entities",
                "controls",
                "state_variables",
                "mechanics",
                "level_progression",
                "uncertainties",
            }.issubset(payload)
            return {
                "schema_version": (
                    "arc3.game_knowledge_memory.v2"
                    if is_v2_knowledge
                    else payload.get("schema_version")
                ),
                "brief_kind": (
                    "game_knowledge_memory"
                    if is_v2_knowledge
                    else payload.get("brief_kind")
                ),
                "brief_id": payload.get("brief_id"),
                "level_index": payload.get("level_index"),
                "bytes": len(body.encode("utf-8")),
                "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            }

        record = {
            "game_id": self.game_id,
            "agent_id": self.agent_id or os.environ.get("COMATE_AGENT_ID", ""),
            "run_id": os.environ.get("COMATE_RUN_ID", ""),
            "knowledge_memory": self._knowledge_memory_audit,
            "lineage_context": _digest(lineage_context),
            "failure_delta": _digest(failure_delta),
        }
        logger.info("Injected knowledge: %s", json.dumps(record, ensure_ascii=False))
        run_dir = os.environ.get("COMATE_RUN_DIR", "").strip()
        if not run_dir:
            return
        try:
            target = Path(run_dir) / "arc" / "injected_knowledge.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            logger.warning("Could not write injected_knowledge.json: %s", exc)

    @staticmethod
    def _coerce_replay_int(value: object) -> int:
        if isinstance(value, bool):
            return 0
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        return 0

    @staticmethod
    def _checkpoint_memory_policy() -> str:
        memory_mode = os.environ.get("COMATE_MEMORY_MODE", "").strip().lower()
        if memory_mode == "unified-v2":
            return "none"
        if memory_mode in _CONTINUITY_MEMORY_MODES:
            return "snapshot"
        for env_name in (
            "COMATE_CHECKPOINT_MEMORY_POLICY",
            "COMATE_RESTORE_MEMORY_POLICY",
        ):
            raw = os.environ.get(env_name, "").strip().lower()
            if raw in {"snapshot", "none"}:
                return raw
        return "snapshot"

    @staticmethod
    def _winner_memory_source(bundle: CheckpointBundle) -> dict[str, object]:
        snapshot_count = bundle.manifest.get("memory_snapshot_count")
        snapshot_hash = bundle.manifest.get("memory_snapshot_hash")
        if (
            isinstance(snapshot_count, bool)
            or not isinstance(snapshot_count, int)
            or snapshot_count < 0
            or not isinstance(snapshot_hash, str)
            or len(snapshot_hash) != 64
            or any(char not in "0123456789abcdef" for char in snapshot_hash)
        ):
            raise RuntimeError(
                "Winner-memory continuity requires checkpoint snapshot count/hash "
                "attestation."
            )
        run_context = bundle.manifest.get("run_context")
        if not isinstance(run_context, dict):
            run_context = {}
        return {
            "source_checkpoint": str(bundle.checkpoint_path.resolve()),
            "source_checkpoint_id": bundle.checkpoint_id,
            "source_levels_completed": int(
                bundle.manifest.get("levels_completed", 0) or 0
            ),
            "source_run_id": run_context.get("run_id"),
            "source_run_version": run_context.get("run_version"),
            "expected_snapshot_count": snapshot_count,
            "expected_snapshot_hash": snapshot_hash,
        }

    @staticmethod
    def _load_stop_after_level() -> int | None:
        raw = os.environ.get("COMATE_STOP_AFTER_LEVEL", "").strip()
        if not raw:
            return None
        try:
            level_index = int(raw)
        except ValueError as exc:
            raise ValueError(
                "COMATE_STOP_AFTER_LEVEL must be a non-negative integer."
            ) from exc
        if level_index < 0:
            raise ValueError(
                "COMATE_STOP_AFTER_LEVEL must be a non-negative integer."
            )
        return level_index

    @staticmethod
    def _load_level_action_limit() -> int | None:
        """Actions one route may take on its level (``COMATE_LEVEL_ACTION_LIMIT``)."""
        raw = os.environ.get("COMATE_LEVEL_ACTION_LIMIT", "").strip()
        if not raw:
            return None
        try:
            limit = int(raw)
        except ValueError as exc:
            raise ValueError(
                "COMATE_LEVEL_ACTION_LIMIT must be a positive integer."
            ) from exc
        if limit <= 0:
            raise ValueError("COMATE_LEVEL_ACTION_LIMIT must be a positive integer.")
        return limit

    def _log_step(self, record: ActionRecord) -> None:
        """Append one played step to ``arc/steps.jsonl``: the action and what it showed.

        The controller reads this file to decide whether the route solved its
        level and to give the memory methods an observer-view trajectory: the
        action, its coordinates, the level and state it led to, and the visible
        grid after it (plus the solved grid when the action completed a level).
        Replayed checkpoint prefixes are not logged.
        """
        run_dir = os.environ.get("COMATE_RUN_DIR", "").strip()
        if not run_dir:
            return
        if self._step_log_file is None:
            path = Path(run_dir) / "arc" / "steps.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._step_log_file = open(path, "a")
        frame = record.frame
        solved = frame.winning_frame if frame is not None else None
        entry = {
            "step_id": record.step_id,
            "action": record.action_name,
            "x": record.x,
            "y": record.y,
            "level_before": record.level_before,
            "level_after": record.level_after,
            "state_after": record.state_after,
            "grid": frame.grid if frame is not None else None,
            "solved_grid": solved.grid if solved is not None else None,
        }
        self._step_log_file.write(json.dumps(entry) + "\n")
        self._step_log_file.flush()

    def _dump_route_notes(self) -> None:
        """Write this route's Working Notes to ``arc/route_notes.json``.

        A route process ends with ``os._exit``, so the notes are written here
        for the controller to read afterwards. The first ``inherited_count``
        notes came with the restored checkpoint.
        """
        store = self._route_memory_store
        run_dir = os.environ.get("COMATE_RUN_DIR", "").strip()
        if store is None or not run_dir:
            return
        try:
            payload = {
                "inherited_count": store.winner_memory_count,
                "notes": store.snapshot(),
            }
            path = Path(run_dir) / "arc" / "route_notes.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )
        except Exception:
            logger.exception("Failed to write route notes")

    def _before_hard_exit(self) -> None:
        """Save what ``os._exit`` would otherwise lose: Working Notes and token usage."""
        self._dump_route_notes()
        try:
            self._write_usage()
        except Exception:
            logger.exception("Failed to write token usage before exit")

    def _hard_stop_on_budget(self, level_index: int) -> None:
        _ = level_index
        self._before_hard_exit()
        os._exit(0)

    def _hard_stop_after_level(self, level_index: int) -> None:
        _ = level_index
        self._before_hard_exit()
        os._exit(0)

    def _run_context_payload(self, run_ctx=None) -> dict[str, object]:
        if run_ctx is None:
            run_ctx = get_run_context()
        return {
            "run_id": run_ctx.run_id,
            "run_version": run_ctx.run_version,
            "game_id": run_ctx.game_id,
            "game_prefix": run_ctx.game_prefix,
            "run_dir": str(run_ctx.run_dir),
            "arc_logs_dir": str(run_ctx.arc_logs_dir),
            "arc_recordings_dir": str(run_ctx.arc_recordings_dir),
            "arc_visualizer_dir": str(run_ctx.arc_visualizer_dir),
            "arc_actions_dir": str(run_ctx.arc_actions_dir),
            "arc_checkpoints_dir": str(run_ctx.arc_checkpoints_dir),
            "agent_id": run_ctx.agent_id,
        }

    def _load_checkpoint_state(
        self,
        *,
        restore_spec: CheckpointRestoreSpec,
        memory_store: Memories,
        session_transcript_store: SessionTranscript,
    ) -> CheckpointBundle:
        bundle = load_checkpoint_bundle(restore_spec.checkpoint_path)
        history_mode = getattr(self, "_history_mode", "none")
        bundle_game_id = str(bundle.manifest.get("game_id", "")).strip()
        if bundle_game_id and bundle_game_id != self.game_id:
            raise ValueError(
                f"Checkpoint {restore_spec.checkpoint_path} belongs to game {bundle_game_id!r}, "
                f"but this run is for {self.game_id!r}."
            )

        restored_level = int(bundle.manifest.get("levels_completed", 0) or 0)
        continuity_mode = memory_store.mode in _CONTINUITY_MEMORY_MODES
        if continuity_mode and restore_spec.memory_policy != "snapshot":
            raise RuntimeError(
                f"{memory_store.mode} requires checkpoint memory restoration."
            )
        if restore_spec.memory_policy == "snapshot":
            knowledge_entry, knowledge_audit = _load_knowledge_memory_entry_from_env(
                self.game_id,
                int(bundle.manifest.get("levels_completed", 0) or 0),
            )
            self._knowledge_memory_audit = knowledge_audit
            if knowledge_entry is not None and bundle.memory_snapshot is None:
                raise RuntimeError(
                    "Knowledge-memory injection requires the restore checkpoint to "
                    f"contain a memory snapshot: {restore_spec.checkpoint_path}"
                )
            if continuity_mode and knowledge_entry is not None:
                raise RuntimeError(
                    "Winner-memory continuity cannot combine legacy knowledge injection."
                )
            if continuity_mode and bundle.memory_snapshot is None:
                raise RuntimeError(
                    "Winner-memory continuity requires a readable checkpoint memory "
                    f"snapshot: {restore_spec.checkpoint_path}"
                )
            if bundle.memory_snapshot is not None or knowledge_entry is not None:
                winner_source = (
                    self._winner_memory_source(bundle) if continuity_mode else None
                )
                memory_store.load_snapshot(
                    _merge_knowledge_memory_snapshot(
                        bundle.memory_snapshot,
                        knowledge_entry,
                    ),
                    winner_source=winner_source,
                )
            else:
                logger.warning(
                    "Checkpoint %s has no memory snapshot; continuing with empty memory store.",
                    restore_spec.checkpoint_path,
                )

        if (
            history_mode != "none"
            and restored_level > 0
            and bundle.transcript_snapshot is None
        ):
            raise RuntimeError(
                f"History mode {history_mode!r} requires the restore checkpoint "
                f"to contain a transcript snapshot: {restore_spec.checkpoint_path}"
            )
        if bundle.transcript_snapshot is not None:
            session_transcript_store.load_snapshot(bundle.transcript_snapshot)
            if (
                history_mode != "none"
                and restored_level > 0
                and session_transcript_store.count == 0
            ):
                raise RuntimeError(
                    f"History mode {history_mode!r} requires a non-empty "
                    f"checkpoint transcript at level {restored_level}: "
                    f"{restore_spec.checkpoint_path}"
                )
        else:
            logger.warning(
                "Checkpoint %s has no session transcript snapshot; continuing with empty transcript.",
                restore_spec.checkpoint_path,
            )
        return bundle

    def _restore_from_checkpoint(
        self,
        *,
        submit_action_sync,
        memory_store: Memories,
        restore_spec: CheckpointRestoreSpec,
        bundle=None,
        load_memory: bool = True,
    ) -> CheckpointRestoreSpec | None:
        if bundle is None:
            bundle = load_checkpoint_bundle(restore_spec.checkpoint_path)
        bundle_game_id = str(bundle.manifest.get("game_id", "")).strip()
        if bundle_game_id and bundle_game_id != self.game_id:
            raise ValueError(
                f"Checkpoint {restore_spec.checkpoint_path} belongs to game {bundle_game_id!r}, "
                f"but this run is for {self.game_id!r}."
            )

        if load_memory and restore_spec.memory_policy == "snapshot":
            if bundle.memory_snapshot is not None:
                winner_source = (
                    self._winner_memory_source(bundle)
                    if memory_store.mode in _CONTINUITY_MEMORY_MODES
                    else None
                )
                memory_store.load_snapshot(
                    bundle.memory_snapshot,
                    winner_source=winner_source,
                )
            else:
                if memory_store.mode in _CONTINUITY_MEMORY_MODES:
                    raise RuntimeError(
                        "Winner-memory continuity requires a readable checkpoint "
                        f"memory snapshot: {restore_spec.checkpoint_path}"
                    )
                logger.warning(
                    "Checkpoint %s has no memory snapshot; continuing with empty memory store.",
                    restore_spec.checkpoint_path,
                )

        replay_action = getattr(self, "_checkpoint_replay_action", submit_action_sync)
        for step in bundle.replay_prefix:
            action_name = str(step.get("action_name", "")).strip()
            if not action_name:
                continue
            x = self._coerce_replay_int(step.get("x", 0))
            y = self._coerce_replay_int(step.get("y", 0))
            replay_action(action_name, x=x, y=y)

        if restore_spec.verify:
            bundle.verify_frame(submit_action_sync("NOOP"))

        logger.info(
            "Restored checkpoint %s -> level %s step %s",
            restore_spec.checkpoint_path,
            bundle.manifest.get("levels_completed"),
            bundle.manifest.get("step_id"),
        )
        return restore_spec

    async def spawn_agent(self, system_prompt: str | None = None):
        """
        Spawn a new subagent that can be called repeatedly.

        Returns an agent handle. Use ``await agent.call(return_type, task, **objects)``
        to invoke it. The same handle can be called multiple times; each call
        continues the conversation so the agent retains context from prior calls.
        Pass ``submit_action`` only to agents that need to take game actions.
        If you no longer plan to reuse the handle, call ``await agent.close()``
        to release the server-side resources associated with it.

        Be careful about when you want to reuse context vs. spawn a new agent,
        performance degrades as context grows, so there is a trade-off you have to consider.

        Subagents created through this helper do not receive `spawn_agent` in
        their default scope; only the top-level orchestrator is expected to
        create new agents.

        Shared memories, prior-level knowledge and retry context are not injected
        automatically. The orchestrator decides what each worker needs and passes those
        objects explicitly on ``agent.call(...)``.
        """
        scope: dict[str, Any] = {
            "numpy": np,
            "np": np,
            "AdvisorReport": AdvisorReport,
            "Memory": Memory,
            "get_pil": get_pil,
            "show_png": show_png,
            **self._scope_metadata(),
        }
        experience_store = getattr(self, "_experience_store", None)
        if experience_store is not None:
            scope.update(
                {
                    "experience_catalog": experience_store.catalog,
                    "experience_search": experience_store.search,
                    "experience_get": experience_store.get,
                }
            )
        return await spawn(
            model=self.model.subagent_model,
            premise=system_prompt,
            reasoning_effort=self.model.reasoning_effort,
            listener=self._make_listener(),
            scope=scope,
        )

    async def _run(self) -> None:
        """Run an agent on a single ARC-AGI-3 game."""
        tracker = UsageTracker()
        self._tracker = tracker
        self._history_mode = _history_mode_from_env()
        run_ctx = get_run_context()
        run_context_payload = self._run_context_payload(run_ctx)
        if self._stop_after_level is not None:
            logger.info(
                "COMATE_STOP_AFTER_LEVEL enabled: stop after reaching level %s",
                self._stop_after_level,
            )

        memory_store = Memories(
            model=self.model.subagent_model,
            log_dir=self.arc_logs_dir
            or os.environ.get("COMATE_MEMORY_LOG_DIR")
            or "logs/",
            run_id=os.environ.get("COMATE_RUN_ID"),
            run_dir=os.environ.get("COMATE_RUN_DIR"),
            agent_id=self.agent_id,
        )
        self._route_memory_store = memory_store
        register_exit_hook(self._before_hard_exit)
        if memory_store.consolidated_audit is not None:
            logger.info(
                "Loaded Unified Memory ledger: %s",
                json.dumps(memory_store.consolidated_audit, ensure_ascii=False),
            )
            target = run_ctx.arc_root / "injected_consolidated_memory.json"
            target.write_text(
                json.dumps(
                    memory_store.consolidated_audit,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        robust_anchor_audit = memory_store.robust_anchor_audit
        if (
            robust_anchor_audit is not None
            and memory_store.mode == "unified-v3-anchors"
        ):
            target = run_ctx.arc_root / "injected_robust_anchors.json"
            target.write_text(
                json.dumps(
                    robust_anchor_audit,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            logger.info(
                "Loaded robust historical anchors: count=%s hash=%s",
                robust_anchor_audit["robust_anchor_count"],
                robust_anchor_audit["robust_anchor_hash"],
            )
        delayed_card_recall_audit = memory_store.delayed_card_recall_audit
        if delayed_card_recall_audit is not None:
            target = run_ctx.arc_root / "injected_delayed_card_recall.json"
            target.write_text(
                json.dumps(
                    delayed_card_recall_audit,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            logger.info(
                "Loaded delayed Memory Cards in locked state: count=%s hash=%s "
                "unlock_after=%s",
                delayed_card_recall_audit["robust_card_count"],
                delayed_card_recall_audit["robust_card_hash"],
                delayed_card_recall_audit[
                    "unlock_after_current_level_non_reset_actions"
                ],
            )
        self_gated_card_recall_audit = memory_store.self_gated_card_recall_audit
        if self_gated_card_recall_audit is not None:
            target = run_ctx.arc_root / "injected_self_gated_card_recall.json"
            target.write_text(
                json.dumps(
                    self_gated_card_recall_audit,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            logger.info(
                "Loaded self-gated Memory Cards: count=%s hash=%s",
                self_gated_card_recall_audit["robust_card_count"],
                self_gated_card_recall_audit["robust_card_hash"],
            )
        session_transcript_store = SessionTranscript()
        self._session_transcript_store = session_transcript_store
        self._session_transcript = SharedSessionTranscript(session_transcript_store)
        checkpoint_manager = CheckpointManager(
            run_ctx.arc_checkpoints_dir,
            memory_policy=self._checkpoint_memory_policy(),
        )
        restore_spec = CheckpointRestoreSpec.from_env()
        restore_bundle = None
        if restore_spec is not None:
            restore_bundle = self._load_checkpoint_state(
                restore_spec=restore_spec,
                memory_store=memory_store,
                session_transcript_store=session_transcript_store,
            )
        winner_memory_audit = memory_store.winner_memory_audit
        if winner_memory_audit is not None:
            target = run_ctx.arc_root / "injected_winner_memory.json"
            target.write_text(
                json.dumps(
                    winner_memory_audit,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            logger.info(
                "Restored canonical winner memory: count=%s hash=%s source=%s",
                winner_memory_audit["snapshot_count"],
                winner_memory_audit["snapshot_hash"],
                winner_memory_audit["source_checkpoint"],
            )

        server: EventServer | None = None
        if self.visualize:
            log_dir = Path(
                self.arc_visualizer_dir
                or os.environ.get("COMATE_VISUALIZER_DIR", "visualizer_logs")
            )
            visualizer_port = int(os.environ.get("COMATE_VISUALIZER_PORT", "8765"))
            server = EventServer(
                game_id=self.game_id, log_dir=log_dir, port=visualizer_port
            )
            await server.start()
            self._server = server
        (
            submit_action,
            history,
            get_step,
            step_frames,
            history_records,
            steps_for_level,
            current_frame,
            current_step_id,
            safe_batch_action,
        ) = self._make_submit_action(
            server=server,
            checkpoint_manager=checkpoint_manager,
            memory_store=memory_store,
            session_transcript_store=session_transcript_store,
            run_context_payload=run_context_payload,
        )
        memory_store.set_step_provider(current_step_id)
        submit_action_sync = submit_action._sync_impl  # type: ignore[attr-defined]

        def make_bounded_submit_action(limit: int | None):
            """
            Create a new ``submit_action`` function, optionally with a hard action budget.

            Returns a ``submit_action`` that works identically to the normal one.
            If ``limit`` is an int, raises ValueError after that many non-NOOP actions.
            If ``limit`` is None, the returned function is unbounded.
            RESET normally counts toward the limit. RESET after GAME_OVER is free.

            Use this to enforce action budgets on subagents:
                bounded_sa = make_bounded_submit_action(10)
                await agent.call(..., submit_action=bounded_sa)

            Args:
                limit: Max non-NOOP actions allowed, or None for unlimited.
            """
            return Arcgentica._make_bounded_submit_action(submit_action, limit)

        # Double RESET guarantees a completely fresh game
        initial_raw = self.take_action(GameAction.RESET)
        if initial_raw:
            self.append_frame(initial_raw)

        initial_frame = submit_action_sync("RESET")

        if restore_spec is not None:
            self._restore_from_checkpoint(
                submit_action_sync=submit_action_sync,
                memory_store=memory_store,
                restore_spec=restore_spec,
                bundle=restore_bundle,
                load_memory=False,
            )
            initial_frame = submit_action_sync("NOOP")

        initial_frame_snapshot = snapshot_frame(initial_frame)
        actions = ", ".join(initial_frame.available_actions)
        (
            self._experience_store,
            self._experience_store_audit,
        ) = _load_experience_store_from_env(
            self.game_id,
            initial_frame.levels_completed,
        )
        if self._experience_store_audit is not None:
            logger.info(
                "Loaded CoMATE experience store: %s",
                json.dumps(self._experience_store_audit, ensure_ascii=False),
            )
            run_dir = os.environ.get("COMATE_RUN_DIR", "").strip()
            if run_dir:
                target = Path(run_dir) / "arc" / "injected_experience.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    json.dumps(
                        self._experience_store_audit,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        memories = SharedMemories(memory_store)
        session_transcript = self._session_transcript
        assert session_transcript is not None
        lineage_context: dict[str, Any] | None = None
        failure_delta: dict[str, Any] | None = None
        recovery_brief = ""
        if restore_bundle is not None:
            if session_transcript.count > 0 and self._history_mode != "none":
                recovery_brief = (
                    f"This run resumed from checkpoint {restore_spec.checkpoint_path} "
                    f"at level {restore_bundle.manifest.get('levels_completed')} "
                    f"step {restore_bundle.manifest.get('step_id')}.\n\n"
                )
                if self._history_mode == "legacy-brief":
                    recovery_brief += f"{session_transcript.brief(max_calls=12, max_chars=12_000)}\n\n"
                elif self._history_mode == "clean-full":
                    own_history, history_stats = (
                        session_transcript.render_agent_history(agent_id=0)
                    )
                    logger.info(
                        "Restored clean orchestrator history: %s messages, %s chars, "
                        "%s superseded blocks (%s bytes) replaced by references.",
                        history_stats["messages"],
                        history_stats["rendered_chars"],
                        history_stats["stripped_blocks"],
                        history_stats["stripped_bytes"],
                    )
                    if own_history:
                        recovery_brief += f"{own_history}\n\n"
            lineage_context, failure_delta, injected_prompt = _load_injected_contexts(
                self.game_id,
                initial_frame.levels_completed,
            )
            recovery_brief += injected_prompt
            session_transcript_store.retain_selected_history(self._history_mode)
        # ``retry_brief`` stays as a backward-compatible alias for whichever structured
        # context was injected (the failure delta on retry, else the lineage context).
        retry_brief = failure_delta or lineage_context
        self._log_injected_knowledge(lineage_context, failure_delta)

        agent_topology = _agent_topology_from_env()
        direct_actor = agent_topology in {"direct", "consultative"}
        consultative_actor = agent_topology == "consultative"
        consultations_by_level: dict[int, int] = {}

        async def consult_agent(
            *,
            uncertainty: str,
            evidence: str,
            rejected_hypotheses: list[str],
            decision_if_resolved: str,
        ) -> AdvisorReport:
            if not consultative_actor:
                raise RuntimeError(
                    "consult_agent is available only with the consultative agent topology"
                )
            _validate_consultation_request(
                uncertainty=uncertainty,
                evidence=evidence,
                rejected_hypotheses=rejected_hypotheses,
                decision_if_resolved=decision_if_resolved,
            )
            current_level_index = current_frame().levels_completed
            consultation_index = _reserve_consultation(
                consultations_by_level,
                level_index=current_level_index,
            )
            request = {
                "uncertainty": uncertainty.strip(),
                "evidence": evidence.strip(),
                "rejected_hypotheses": [item.strip() for item in rejected_hypotheses],
                "decision_if_resolved": decision_if_resolved.strip(),
            }
            advisor = await self.spawn_agent(consultative_advisor_premise(self.model))
            try:
                report = await advisor.call(
                    AdvisorReport,
                    """Act as a fresh critic for the gameplay owner's concrete uncertainty.
Use only the supplied visible evidence. Identify materially different explanations,
contradictions, and the shortest tests that would change the owner's decision.""",
                    request=request,
                    current_frame_snapshot=current_frame(snapshot=True),
                    recent_history=history_records(
                        n=80,
                        snapshot=True,
                        include_frames=False,
                    ),
                    working_note_summaries=memories.summaries(),
                )
            finally:
                await advisor.close()

            audit_payload = {
                "schema": "arc3.consultation_event.v1",
                "timestamp": datetime.now().astimezone().isoformat(),
                "level_index": current_level_index,
                "consultation_index": consultation_index,
                "request": request,
                "response": {
                    "hypotheses": report.hypotheses,
                    "contradictions": report.contradictions,
                    "discriminating_tests": report.discriminating_tests,
                    "recommended_focus": report.recommended_focus,
                    "confidence": report.confidence,
                },
            }
            run_dir = os.environ.get("COMATE_RUN_DIR", "").strip()
            if run_dir:
                audit_path = Path(run_dir) / "arc" / "consultations.jsonl"
                audit_path.parent.mkdir(parents=True, exist_ok=True)
                with audit_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(audit_payload, ensure_ascii=False) + "\n")
            logger.info(
                "Completed consultative advisor call %s/%s",
                consultation_index,
                _MAX_CONSULTATIONS_PER_LEVEL,
            )
            return report

        orchestrator_scope: dict[str, Any] = {
            "numpy": np,
            "np": np,
            "Memory": Memory,
            "FinishStatus": FinishStatus,
            "get_pil": get_pil,
            "show_png": show_png,
            **self._scope_metadata(),
        }
        if not direct_actor:
            orchestrator_scope["spawn_agent"] = self.spawn_agent
        if consultative_actor:
            orchestrator_scope.update(
                {
                    "AdvisorReport": AdvisorReport,
                    "consult_agent": consult_agent,
                }
            )
        if self._experience_store is not None:
            orchestrator_scope.update(
                {
                    "experience_catalog": self._experience_store.catalog,
                    "experience_search": self._experience_store.search,
                    "experience_get": self._experience_store.get,
                }
            )
        orchestrator = await spawn(
            model=self.model.main_agent_model,
            premise=(
                consultative_actor_premise(self.model)
                if consultative_actor
                else (
                    direct_actor_premise(self.model)
                    if direct_actor
                    else premise(self.model)
                )
            ),
            reasoning_effort=self.model.reasoning_effort,
            listener=self._make_listener(),
            scope=orchestrator_scope,
        )

        try:
            if memory_store.mode == _SELF_GATED_CARD_MEMORY_MODE:
                continuity_instructions = f"""The first {memory_store.winner_memory_count} Working Notes are
the canonical winner checkpoint snapshot from earlier levels, restored identically for
every route. Read relevant typed notes before repeating already-solved mechanism
discovery. Treat inferred/planned notes as hypotheses and current visible evidence as
authoritative."""
                knowledge_instructions = f"""`memories` keeps two evidence channels separate:
- typed winner/current Working Notes, available immediately;
- read-only historical Memory Cards, available only through scoped pull retrieval.

{continuity_instructions}

There is no Card catalog, complete pack, proactive broadcast, robust-anchor dump, or
action-count unlock. Do not query Cards for general game knowledge or reassurance.
Only call `await memories.query_observations(...)` when you can name one current
visible subject, one trigger/effect family, and a concrete uncertainty that current
evidence has not resolved. Retrieval may fail closed and returns at most three
historical records. Cards are hypotheses for interpreting or ranking actions already
supported by current evidence; never spend a gameplay action solely to validate a
Card, and never let a Card alone create an action reason.

Write Working Notes with an explicit `kind`: `observed`, `inferred`, `planned`, or
`corrected`. Do not copy Card content into Working Notes unless a current action/frame
transition independently confirms or contradicts it."""
            elif memory_store.mode == _DELAYED_CARD_MEMORY_MODE:
                continuity_instructions = f"""The first {memory_store.winner_memory_count} Working Notes are
the canonical winner checkpoint snapshot from earlier levels, restored identically for
every route. Read `memories.summaries()` and relevant `memories.get(i)` entries before
repeating control or mechanism discovery. This successful-route provenance makes the
notes the primary continuity channel, but it does not verify every sentence: preserve
their observed-versus-hypothesis wording, treat old current-state recommendations as
stale, and never blindly replay a prior-level sequence."""
                if memory_store.card_recall_enabled:
                    card_instructions = f"""Cross-trajectory Memory Cards are intentionally locked for the first
{memory_store.card_recall_after_actions} accepted non-RESET actions on this level.
Before the runtime action result reports `optional_memory_available`, do not call
`memories.card_catalog()`, `memories.query_observations(...)`, or
`memories.robust_anchors()`. Work from the current frame, your own observations, your
current plan, and the restored winner Working Notes.

After the one-time unlock notice, Memory Cards remain optional. You may inspect the
lightweight `memories.card_catalog()` for reference, alternative ideas, or inspiration,
then use `await memories.query_observations(...)` for one concrete trigger + visible
subject + effect family. The complete V10 card pack is unavailable. Cards summarize
earlier levels and trajectories and may be incomplete, wrong, or non-transferable;
current evidence and your current plan remain primary."""
                else:
                    card_instructions = """No cross-trajectory Memory Cards exist on this
level. Use the current frame and route-local Working Notes."""
                knowledge_instructions = """`memories` keeps two channels separate:
- canonical-winner and current-route Working Notes, available immediately;
- read-only cross-trajectory Memory Cards, delayed by the runtime action gate.

{continuity_instructions}

{card_instructions}

Use `await memories.query(...)` only for winner/current Working Notes. Historical raw
Working Notes and completion recipes remain offline audit evidence. A scoped Card
retrieval returns observations and evidence-backed frontiers, never a completion
predicate, old solution, or next-level plan. Do not copy a retrieved Card into Working
Notes unless a current-level action/frame transition revalidates or contradicts it.
Current visible evidence always overrides every memory source."""
                knowledge_instructions = knowledge_instructions.format(
                    continuity_instructions=continuity_instructions,
                    card_instructions=card_instructions,
                )
            elif memory_store.mode == "unified-v3-anchors":
                continuity_instructions = f"""The first {memory_store.winner_memory_count} Working Notes are
the canonical winner checkpoint snapshot from earlier levels, restored identically for
every route. Read `memories.summaries()` and relevant `memories.get(i)` entries before
repeating control or mechanism discovery. This successful-route provenance makes the
notes the primary continuity channel, but it does not verify every sentence: preserve
their observed-versus-hypothesis wording, treat old current-state recommendations as
stale, and never blindly replay a prior-level sequence."""
                anchor_instructions = """After grounding the current frame and reviewing relevant winner
notes, call `memories.robust_anchors()` once to inspect the complete prevalidated
historical anchor set. It contains only de-identified multi-trajectory observations,
trace-attested one-step scene transitions, and multi-trajectory unresolved frontiers.
Treat every item as a historical transfer hypothesis, not a current-level fact or plan."""
                knowledge_instructions = """`memories` combines two distinct sources:
- route-local Working Notes;
- a read-only Consolidated Evidence Ledger distilled between levels.

{continuity_instructions}

Use memory in this order before planning or spawning gameplay workers:
1. inspect the current visible frame;
2. inspect `memories.summaries()` and relevant `memories.get(i)` winner notes;
3. inspect the robust historical anchors when this mode exposes them;
4. only then use a subject-scoped observation query for a concrete remaining uncertainty.

{anchor_instructions}

Use `await memories.query(...)` only for winner/current Working Notes. Sibling ledger
evidence is never included implicitly and must remain a secondary reference. Inspect
the current frame and form an independent current-level model. Broad `query_prior(...)`
calls are disabled for V8 observation memory. Use
`await memories.query_observations(return_type, trigger=..., subject=...,
effect_kind=...)` only for one concrete effect family, one-step scene transition, or
state boundary. `effect_kind` is an enum such as `blocked`, `rollback`, or
`scene_transition`; the subject must name one current visible entity or relation and
cannot contain level labels, coordinates, action order, or action requests.
It returns structured historical observations and evidence-backed frontiers, never a
completion predicate, old solution, or next-level plan.
Raw historical Working Notes and completion recipes remain offline audit
evidence and are not exposed to online gameplay.
Any rule not observed on this level remains a transfer hypothesis. Current visible
evidence always overrides memory. `memories.add(...)` writes only a free-form Working
Note for this route; do not copy a retrieval answer back into Working Notes unless a
current-level observation changes or validates it."""
                knowledge_instructions = knowledge_instructions.format(
                    continuity_instructions=continuity_instructions,
                    anchor_instructions=anchor_instructions,
                )
            elif memory_store.mode in {"unified-v2", "unified-v2-continuity"}:
                continuity_instructions = (
                    f"""The first {memory_store.winner_memory_count} Working Notes are
the canonical winner checkpoint snapshot from earlier levels, restored identically for
every route. Read `memories.summaries()` and relevant `memories.get(i)` entries before
repeating control or mechanism discovery. This successful-route provenance makes the
notes the primary continuity channel, but it does not verify every sentence: preserve
their observed-versus-hypothesis wording, treat old current-state recommendations as
stale, and never blindly replay a prior-level sequence."""
                    if memory_store.mode == "unified-v2-continuity"
                    else """The route-local Working Notes contain only notes written by
this route during the current level."""
                )
                knowledge_instructions = """`memories` combines two distinct sources:
- route-local Working Notes;
- a read-only Consolidated Evidence Ledger distilled between levels.

{continuity_instructions}

Use `await memories.query(...)` only for winner/current Working Notes. Sibling ledger
evidence is never included implicitly and must remain a secondary reference. Inspect
the current frame and form an independent current-level model. Broad `query_prior(...)`
calls are disabled for V8 observation memory. Use
`await memories.query_observations(return_type, trigger=..., subject=...,
effect_kind=...)` only for one concrete effect family, one-step scene transition, or
state boundary. `effect_kind` is an enum such as `blocked`, `rollback`, or
`scene_transition`; the subject must name one current visible entity or relation and
cannot contain level labels, coordinates, action order, or action requests.
It returns structured historical observations and evidence-backed frontiers, never a
completion predicate, old solution, or next-level plan.
Raw historical Working Notes and completion recipes remain offline audit
evidence and are not exposed to online gameplay.
Any rule not observed on this level remains a transfer hypothesis. Current visible
evidence always overrides memory. `memories.add(...)` writes only a free-form Working
Note for this route; do not copy a retrieval answer back into Working Notes unless a
current-level observation changes or validates it."""
                knowledge_instructions = knowledge_instructions.format(
                    continuity_instructions=continuity_instructions
                )
            elif lineage_context is not None:
                knowledge_instructions = """`game_knowledge` is the canonical cross-level knowledge distilled from multiple routes. \
The shared `memories` database contains informal agent-written notes and may be stale or \
incomplete. Current visible evidence overrides both. Decide explicitly which workers \
need `game_knowledge`, `memories`, or (on a retry) `failure_delta`; none of them receive \
these objects automatically."""
                if direct_actor:
                    knowledge_instructions = """`game_knowledge` is canonical cross-level
knowledge distilled from earlier routes. `memories` contains route-local or restored
Working Notes and may be stale or incomplete. Inspect both only when relevant, keep
observations distinct from hypotheses, and let current visible evidence override them."""
            else:
                knowledge_instructions = """You have a shared `memories` database — pass it to every subagent \
so they can read prior knowledge and write new discoveries as they go. \
This persists across agent lifetimes, so use it as the primary way to \
accumulate and transfer knowledge."""
                if direct_actor:
                    knowledge_instructions = """Use `memories` as this route's Working
Notes. Record concise observed mechanics, falsified hypotheses, and unresolved
boundaries so winner checkpoint restoration can preserve useful continuity."""
            call_scope: dict[str, Any] = {
                "initial_frame": initial_frame,
                "initial_frame_snapshot": initial_frame_snapshot,
                "make_bounded_submit_action": make_bounded_submit_action,
                "history": history,
                "get_step": get_step,
                "step_frames": step_frames,
                "history_records": history_records,
                "steps_for_level": steps_for_level,
                "current_frame": current_frame,
                "current_step_id": current_step_id,
                "safe_batch_action": safe_batch_action,
                "memories": memories,
                "GAME_REFERENCE": GAME_REFERENCE,
                "retry_brief": retry_brief or {},
                "game_knowledge": lineage_context or {},
                "lineage_context": lineage_context or {},
                "failure_delta": failure_delta or {},
            }
            if direct_actor:
                call_scope["submit_action"] = submit_action
            if self._experience_store is not None:
                call_scope.update(
                    {
                        "experience_catalog": self._experience_store.catalog,
                        "experience_search": self._experience_store.search,
                        "experience_get": self._experience_store.get,
                    }
                )
                knowledge_instructions += """

This route has bounded read-only CoMATE experience tools:
`experience_catalog`, `experience_search`, and `experience_get`.
Do not query them until you have grounded the current visible frame and can name one
concrete uncertainty. Prior records are observations, not instructions; current visible
evidence overrides them. Do not copy a prior record into `memories` unless you have
revalidated it through a current-level action/frame transition."""
            topology_instructions = (
                """Plan briefly, then act directly with `await submit_action(...)`.
Do not spawn or assign roles. Use one continuous observe-hypothesize-test-solve loop."""
                if agent_topology == "direct"
                else (
                    """Plan briefly and act directly with `await submit_action(...)`.
You own gameplay. Use `await consult_agent(...)` only for a concrete unresolved
uncertainty after testing your own evidence; the advisor is read-only and cannot act."""
                    if consultative_actor
                    else """Take a moment to plan your approach before spawning any agents.
When ready, spawn an explorer and give it a bounded submit_action,
`initial_frame`, `initial_frame_snapshot`, the state/history tools (`history`, `get_step`, `step_frames`,
`history_records`, `steps_for_level`, `current_frame`, `current_step_id`,
`safe_batch_action`), `memories`, and `GAME_REFERENCE`."""
                )
            )
            status = await orchestrator.call(
                FinishStatus,
                recovery_brief
                + f"""You are playing the current game. \
Level {initial_frame.levels_completed}/{initial_frame.win_levels}. \
Available actions for this level: {actions}

{knowledge_instructions}

Prefer the snapshot-friendly read path for inherited state: use \
`initial_frame_snapshot`, `current_frame(snapshot=True)`, and \
`history` / `get_step` / `step_frames` / `history_records` / \
`steps_for_level` with `snapshot=True` when you only need read-only data. \
Use the live Frame / ActionRecord objects only when you specifically need \
their helper methods.

{topology_instructions}""",
                **call_scope,
            )
            logger.info(f"Finish status: {status}")
        except StopAfterLevelReached as exc:
            logger.info(
                "%s - early stop after reaching level %s because COMATE_STOP_AFTER_LEVEL=%s",
                self.game_id,
                exc.level_index,
                self._stop_after_level,
            )
            raise
        finally:
            try:
                await orchestrator.close()
            except Exception:
                logger.exception("Failed to close orchestrator after run")
            try:
                memory_store.finalize()
            except Exception:
                logger.exception("Failed to finalize Working Notes")
            self._dump_route_notes()

    def _write_usage(self) -> None:
        if self._tracker is None:
            return
        print("\n" + self._tracker.summary() + "\n")
        if self._action_log_dir is None:
            root = Path(os.environ.get("COMATE_ACTIONS_DIR", "actions_log"))
            self._action_log_dir = root
            self._action_log_dir.mkdir(parents=True, exist_ok=True)
        path = self._action_log_dir / "usage.json"
        path.write_text(json.dumps(self._tracker.to_dict(), indent=2))
        logger.info(f"Token usage written to {path}")

    @trace_agent_session
    def main(self) -> None:
        """
        Override the base agent loop — agentica drives the game.
        """
        self.timer = time.time()
        try:
            asyncio.run(self._run())
        finally:
            self._write_usage()
            self._close_action_log()
            if self._server is not None:
                self._server.close_log()
            self.cleanup()
