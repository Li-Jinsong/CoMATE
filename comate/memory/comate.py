"""CoMATE's memory consolidation (paper Section 3).

After every round of six agents, a separate, fresh-context instance of the gameplay
backbone (``llm.AgenticaChat``) consolidates what they recorded:

1. Every trajectory is read in segments (``prompts/trajectory_segment.txt``) and
   reduced to observations that cite recorded steps and frames (``evidence.py``).
2. When an agent completed the level, the segment reports of all its trajectories and
   the agents' Working Notes are compared across agents and checked against the
   recorded evidence (``prompts/level_lineage.txt``). The result is the evidence
   lineage: entries with a finding, its evidence, an epistemic status and the
   conditions where it holds, revised as a whole when later levels change them.
   From it come
   * the collective memory every agent of the next levels can query
     (``prompts/level_observations.txt``): single-step observations and unresolved
     frontiers in the harness's online-record format, validated with the harness's own
     checks and written as a new version (earlier versions stay on disk);
   * the consolidator's knowledge memory (``prompts/memory_knowledge.txt``), rewritten
     as a whole after each completed level. Only the consolidator reads it, as
     background for later consolidations; gameplay agents never receive it.
3. When all agents of a first round failed and a retry follows, their segment reports
   and notes become a current-level failure brief (``prompts/failure_brief.txt``) that
   every retry agent receives at the start, next to the queryable collective memory.

Agents reach the collective memory through ``memories.query_observations`` in the
harness's ``unified-v2-continuity`` memory mode; ``environment()`` tells the controller
which files and mode each round's agents run with.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from .evidence import EvidenceIndex, IndexedTrajectory, outcomes
from .llm import AgenticaChat, Chat, ConsolidationError, run_analysis
from .trajectory import RouteTrajectory

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "prompts"
HARNESS_DIR = ROOT / "harness"

MEMORY_MODE = "unified-v2-continuity"
CONSOLIDATED_SCHEMA = "arc3.comate_consolidated_memory.v2"
ONLINE_SCHEMA = "arc3.comate_observation_memory.v2"
KNOWLEDGE_SCHEMA = "arc3.game_knowledge_memory.v2"
FAILURE_SCHEMA = "arc3.all_fail_shared_brief.v2"
MAX_BRIEF_BYTES = 32_000
ANALYZER_CONTRACT = {
    "source_blind": True,
    "inherited_rules_candidate_bound": True,
    "analyzer_game_identity_redacted": True,
    "injected_brief_game_identity_redacted": True,
    "benchmark_specific_mechanism_hints": False,
}
ENTRY_STATUSES = ("supported", "restricted", "unresolved", "contradicted")
ENTRY_KINDS = (
    "control", "state_variable", "mechanic", "completion", "insufficient_state", "invariant", "frontier",
)
MAX_NOTES_PER_TRAJECTORY = 40
MAX_NOTE_CHARS = 600
MAX_RULE_CANDIDATES = 40
MAX_RECORD_SOURCES = 16


def load_prompt(name: str) -> str:
    """A prompt file as the model receives it (the files escape JSON braces as {{ }})."""

    return (PROMPTS_DIR / name).read_text().replace("{{", "{").replace("}}", "}")


def _envelope(name: str) -> str:
    return load_prompt(name).rstrip() + "\n\n\n" + load_prompt("analysis_envelope.txt")


def _hash_id(prefix: str, payload: Any) -> str:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return f"{prefix}-{digest[:16]}"


def harness_record_validator() -> Callable[..., list[str]]:
    """The harness's own online-record check, so every record we write is one it accepts."""

    if str(HARNESS_DIR) not in sys.path:
        sys.path.insert(0, str(HARNESS_DIR))
    from agents.templates.agentica.scope import memories

    return memories._validate_v8_online_record


def _subject_key(subject: str) -> frozenset[str]:
    return frozenset(word.strip(".,;:()").lower() for word in subject.split() if word.strip(".,;:()"))


def _texts(values: Any) -> list[str]:
    return [" ".join(str(value).split()) for value in values or [] if str(value).strip()]


class CoMATEMemory:
    """Collective memory for one game run; every run starts from empty memory."""

    name = "comate"

    def __init__(
        self,
        *,
        game: str,
        work_dir: str | Path,
        width: int = 6,
        max_retries: int = 1,
        chat: Chat | None = None,
        segment_steps: int | None = None,
        workers: int | None = None,
        validator: Callable[..., list[str]] | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        self.game = game
        if state_dir is not None:  # kept beside the run's output, so a resumed run finds it
            self.dir = Path(state_dir).resolve()
            self.dir.mkdir(parents=True, exist_ok=True)
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.dir = Path(work_dir).resolve() / f"memory_{game}_comate_{stamp}"
            self.dir.mkdir(parents=True, exist_ok=False)
        self.width = width
        self.max_retries = max_retries
        self.chat = chat or AgenticaChat()
        self.segment_steps = segment_steps or int(os.getenv("COMATE_SEGMENT_STEPS", "100"))
        self.workers = workers or int(os.getenv("COMATE_CONSOLIDATION_WORKERS", "8"))
        self.validate = validator or harness_record_validator()
        self.index = EvidenceIndex(width)
        self.reports: dict[str, list[dict[str, Any]]] = {}
        self.entries: dict[str, dict[str, Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.winners: dict[int, str] = {}
        self.knowledge: dict[str, Any] | None = None
        self.memory_path: Path | None = None
        self.brief_paths: dict[int, Path] = {}
        self.version = 0
        self.events: list[dict[str, Any]] = []
        self.observed: set[tuple[int, int]] = set()
        if (self.dir / "state.json").exists():
            self._load()

    # -- the controller's view -----------------------------------------------------------
    def environment(self, level_index: int, attempt: int) -> dict[str, str]:
        env = {"COMATE_MEMORY_MODE": MEMORY_MODE}
        if self.memory_path is not None:
            env["COMATE_CONSOLIDATED_MEMORY_PATH"] = str(self.memory_path)
        if attempt > 0 and level_index in self.brief_paths:
            env["COMATE_RETRY_BRIEF_PATH"] = str(self.brief_paths[level_index])
        return env

    def observe(self, level_index: int, attempt: int, trajectories: Sequence[RouteTrajectory]) -> None:
        indexed = [self.index.add(trajectory) for trajectory in trajectories]
        solved = [t for t in indexed if t.solved]
        if any(t.solved and _final_state(t) == "WIN" for t in indexed):
            self._event(level_index, attempt, "skipped", "the game is won; no later round reads memory")
        elif not solved and attempt >= self.max_retries:
            self._event(level_index, attempt, "skipped", "the level is blocked; no later round reads memory")
        else:
            self._analyse_segments(indexed)
            self._save()  # the segment reports survive a failure later in this round
            if solved:
                self.winners[level_index] = min(solved, key=lambda t: (t.action_count, t.slot)).trajectory_id
                self._consolidate_level(level_index)
            else:
                self._write_failure_brief(level_index, attempt, indexed)
        self.observed.add((level_index, attempt))
        self._save()

    def resume(self, level_index: int, attempt: int, trajectories: Sequence[RouteTrajectory]) -> None:
        """A round of an interrupted run: consolidate it only if that never finished."""

        if (level_index, attempt) in self.observed:
            for trajectory in trajectories:  # its evidence stays citable by later levels
                self.index.add(trajectory)
            return
        self.observe(level_index, attempt, trajectories)

    def state(self) -> dict[str, Any]:
        return {
            "method": self.name,
            "memory_dir": str(self.dir),
            "memory_versions": self.version,
            "active_records": len(self.records),
            "lineage_entries": len(self.entries),
            "active_lineage_entries": sum(1 for e in self.entries.values() if e["active"]),
            "model_calls": getattr(self.chat, "calls", None),
            "events": self.events,
        }

    # -- step 1: segments ----------------------------------------------------------------
    def _analyse_segments(self, trajectories: Sequence[IndexedTrajectory]) -> None:
        jobs = [
            (trajectory, start, end)
            for trajectory in trajectories
            if trajectory.trajectory_id not in self.reports
            for start, end in self.index.segments(trajectory, self.segment_steps)
            if end >= start
        ]
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            reports = list(pool.map(lambda job: self._segment_report(*job), jobs))
        for trajectory in trajectories:
            self.reports.setdefault(trajectory.trajectory_id, [])
        for (trajectory, _start, _end), report in zip(jobs, reports):
            self.reports[trajectory.trajectory_id].append(report)
        with (self.dir / "segment_reports.jsonl").open("a") as handle:
            for report in reports:
                handle.write(json.dumps(report, ensure_ascii=False) + "\n")

    def _segment_report(self, trajectory: IndexedTrajectory, start: int, end: int) -> dict[str, Any]:
        base = {"trajectory_id": trajectory.trajectory_id, "segment": f"a{start}-a{end}"}
        payload = {
            "trajectory": {
                "trajectory_id": trajectory.trajectory_id,
                "status": "completed" if trajectory.solved else "not_completed",
                "action_count": trajectory.action_count,
            },
            "segment": self.index.render_segment(trajectory, start, end),
            "prior_knowledge": self._knowledge_view(),
        }
        try:
            report = run_analysis(self.chat, _envelope("trajectory_segment.txt"), payload,
                                  lookup=self.index.run_request)
        except ConsolidationError as exc:  # one unreadable segment does not stop the level
            return {**base, "error": str(exc), "observations": [], "contradictions": [], "open_questions": []}
        level = {trajectory.level_index}
        return {
            **base,
            "observations": self._cited(report.get("observations"), level),
            "contradictions": self._cited(report.get("contradictions"), level),
            "open_questions": _texts(report.get("open_questions"))[:10],
        }

    def _cited(self, items: Any, levels: set[int]) -> list[dict[str, Any]]:
        """Items that cite recorded evidence, with only their valid refs."""

        kept = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            refs = self.index.valid_refs(item.get("evidence_refs") or [], levels=levels)
            if refs:
                kept.append({**item, "evidence_refs": refs})
        return kept

    # -- step 2: a completed level ---------------------------------------------------------
    def _consolidate_level(self, level_index: int) -> None:
        trajectories = [t for t in self.index.trajectories.values() if t.level_index == level_index]
        notes = self._notes(trajectories)
        lineage = run_analysis(self.chat, _envelope("level_lineage.txt"), {
            "trajectory_outcomes": outcomes(trajectories),
            "segment_reports": [
                report for t in trajectories for report in self.reports.get(t.trajectory_id, [])
                if report.get("observations") or report.get("contradictions")
            ],
            "working_note_candidates": notes,
            "prior_entries": [self._entry_view(entry) for entry in self.entries.values() if entry["active"]],
            "prior_knowledge": self._knowledge_view(),
        }, lookup=self.index.run_request)
        new_entries = self._add_entries(level_index, lineage.get("entries"))
        self._write_json("lineage.json", sorted(self.entries.values(), key=lambda e: (e["level"], e["entry_id"])))
        if not new_entries:
            raise ConsolidationError(f"level {level_index + 1} produced no evidence-backed entries")

        winner = self.index.trajectories[self.winners[level_index]]
        step = winner.completing_step or len(winner.steps)
        observations = run_analysis(self.chat, load_prompt("level_observations.txt"), {
            "verified_transition": {
                "ref": f"{winner.trajectory_id}:a{step}",
                "action": winner.steps[step - 1].get("action"),
                "frame_before": f"{winner.trajectory_id}:" + ("entry_frame" if step <= 1 else f"f{step - 1}"),
                "frame_after": f"{winner.trajectory_id}:f{step}",
                "visible_change": winner.step_line(step),
            },
            "level_entries": [self._entry_view(entry) for entry in new_entries],
            "trajectory_outcomes": outcomes(trajectories),
        }, lookup=self.index.run_request)
        records = self._records_from(level_index, observations)
        self._merge_records(records)
        self._write_memory(level_index)

        knowledge = run_analysis(self.chat, load_prompt("memory_knowledge.txt"), {
            "previous_knowledge_memory": self._knowledge_view(),
            "evidence_lineage": [self._entry_view(entry) for entry in self.entries.values() if entry["active"]],
            "working_note_candidates": notes,
            "through_level": level_index,
        }, lookup=None)
        self.knowledge = {
            "schema_version": KNOWLEDGE_SCHEMA,
            "game": self.game,
            "through_level": level_index,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "knowledge": knowledge.get("knowledge") if isinstance(knowledge.get("knowledge"), dict) else knowledge,
        }
        self._write_json(f"knowledge_through_l{level_index:02d}.json", self.knowledge)
        self._event(level_index, None, "consolidated",
                    f"{len(new_entries)} lineage entries, {len(records)} new records, version {self.version}")

    def _add_entries(self, level_index: int, items: Any) -> list[dict[str, Any]]:
        added = []
        for item in items or []:
            if not isinstance(item, dict) or not str(item.get("finding", "")).strip():
                continue
            refs = self.index.valid_refs(item.get("evidence_refs") or [], levels={level_index})
            if not refs:
                continue
            status = str(item.get("status", "")).strip().lower()
            kind = str(item.get("kind", "")).strip().lower()
            revises = [str(r) for r in item.get("revises") or [] if str(r) in self.entries and self.entries[str(r)]["active"]]
            entry = {
                "level": level_index,
                "kind": kind if kind in ENTRY_KINDS else "mechanic",
                "finding": " ".join(str(item["finding"]).split()),
                "status": status if status in ENTRY_STATUSES else "unresolved",
                "conditions": " ".join(str(item.get("conditions", "")).split()),
                "evidence_refs": refs,
                "revises": revises,
            }
            entry["entry_id"] = _hash_id("E", entry)
            entry["active"] = True
            for old in revises:  # revised as a whole; the earlier version stays in the lineage
                self.entries[old]["active"] = False
                self.entries[old]["superseded_by"] = entry["entry_id"]
            self.entries[entry["entry_id"]] = entry
            added.append(entry)
        return added

    def _records_from(self, level_index: int, report: dict[str, Any]) -> list[dict[str, Any]]:
        records = []
        for item in report.get("online_observations") or []:
            if not isinstance(item, dict):
                continue
            records.append(self._record(level_index, item, {
                "record_type": "observation",
                "trigger": str(item.get("trigger", "")).strip().upper(),
                "subject": " ".join(str(item.get("subject", "")).split()),
                "effect_kind": str(item.get("effect_kind", "")).strip().lower(),
                "visible_preconditions": _texts(item.get("visible_preconditions")),
                "observed_effect": " ".join(str(item.get("observed_effect", "")).split()),
                "limits": _texts(item.get("limits")),
            }))
        for item in report.get("online_frontiers") or []:
            if not isinstance(item, dict):
                continue
            records.append(self._record(level_index, item, {
                "record_type": "frontier",
                "trigger": "OBSERVATION",
                "subject": " ".join(str(item.get("subject", "")).split()),
                "effect_kind": "other",
                "known_boundary": " ".join(str(item.get("known_boundary", "")).split()),
                "unresolved_dimension": " ".join(str(item.get("unresolved_dimension", "")).split()),
            }))
        kept = []
        for record in records:
            if record is None:
                continue
            errors = self.validate(record, index=0)
            if errors:
                self._event(level_index, None, "record_rejected", "; ".join(errors)[:300])
                continue
            kept.append(record)
        return kept

    def _record(self, level_index: int, item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any] | None:
        refs = self.index.valid_refs(item.get("evidence_refs") or [], levels={level_index})
        if not refs:
            return None
        return self._finish_record(record, refs, [level_index])

    @staticmethod
    def _finish_record(record: dict[str, Any], refs: list[str], levels: list[int]) -> dict[str, Any]:
        observation = record["record_type"] == "observation"
        record = {key: value for key, value in record.items() if key not in {
            "record_id", "observed_scope", "supporting_sources", "independent_trajectories",
            "epistemic_status", "state"}}
        record["observed_scope"] = {"observed_levels": sorted(set(levels))}
        record["supporting_sources"] = [{"kind": "trace_evidence", "ref": ref} for ref in refs[:MAX_RECORD_SOURCES]]
        record["independent_trajectories"] = len({ref.split(":", 1)[0] for ref in refs[:MAX_RECORD_SOURCES]})
        record["epistemic_status"] = "supported_historical_observation" if observation else "unresolved_frontier"
        record["state"] = "active" if observation else "open"
        record["record_id"] = _hash_id("O" if observation else "F", record)
        return record

    def _merge_records(self, new_records: list[dict[str, Any]]) -> None:
        """Add a level's records; a record about the same effect replaces the older one as a whole."""

        by_key = {self._record_key(r): record_id for record_id, r in self.records.items()}
        superseded = []
        for record in new_records:
            key = self._record_key(record)
            old_id = by_key.get(key)
            if old_id is not None:
                old = self.records.pop(old_id)
                refs = [s["ref"] for s in record["supporting_sources"]]
                refs += [s["ref"] for s in old["supporting_sources"] if s["ref"] not in refs]
                levels = record["observed_scope"]["observed_levels"] + old["observed_scope"]["observed_levels"]
                record = self._finish_record(record, refs, levels)
                superseded.append({**old, "superseded_by": record["record_id"]})
            self.records[record["record_id"]] = record
            by_key[key] = record["record_id"]
        if superseded:
            with (self.dir / "superseded_records.jsonl").open("a") as handle:
                for record in superseded:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _record_key(record: dict[str, Any]) -> tuple[Any, ...]:
        return (record["record_type"], record["trigger"], record["effect_kind"], _subject_key(record["subject"]))

    def _write_memory(self, level_index: int) -> None:
        if not self.records:  # the harness refuses an empty online view
            self._event(level_index, None, "no_records", "no record passed validation; memory unchanged")
            return
        self.version += 1
        path = self.dir / f"collective_memory_v{self.version:03d}.json"
        path.write_text(json.dumps({
            "schema_version": CONSOLIDATED_SCHEMA,
            "cards": [],
            "online_memory_schema_version": ONLINE_SCHEMA,
            "online_records": [self.records[key] for key in sorted(self.records)],
            "memory_version": self.version,
            "through_level": level_index,
        }, ensure_ascii=False, indent=1) + "\n")
        self.memory_path = path

    # -- step 3: a failed first round ------------------------------------------------------
    def _write_failure_brief(self, level_index: int, attempt: int, trajectories: Sequence[IndexedTrajectory]) -> None:
        candidates = self._rule_candidates(level_index)
        required = [c["rule_id"] for c in candidates if c["winner_exercised"] and c["independent_trajectories"] >= 2][:8]
        report = run_analysis(self.chat, load_prompt("failure_brief.txt"), {
            "level_index": level_index,
            "trajectory_outcomes": outcomes(trajectories),
            "trajectory_reports": [report for t in trajectories for report in self.reports.get(t.trajectory_id, [])],
            "working_note_candidates": self._notes(trajectories),
            "prior_rule_candidates": candidates,
            "required_inherited_rule_ids": required,
            "prior_knowledge": self._knowledge_view(),
        }, lookup=self.index.run_request, max_evidence_rounds=2)
        current = {t.trajectory_id for t in trajectories}
        rule_ids = {c["rule_id"] for c in candidates}
        brief = {
            "schema_version": FAILURE_SCHEMA,
            "game": self.game,
            "level_index": level_index,
            "brief_kind": "current_failure",
            "bundle_id": _hash_id("B", {"level": level_index, "attempt": attempt, "trajectories": sorted(current)}),
            "analyzer_contract": dict(ANALYZER_CONTRACT),
            "source_checkpoint": {"level_index": level_index, "trajectory_ids": sorted(current)},
            "inherited_core_rules": [
                rule for rule in report.get("inherited_core_rules") or []
                if isinstance(rule, dict) and rule.get("rule_id") in rule_ids
            ],
            "shared_brief": self._current_evidence_only(report.get("shared_brief"), current),
            "abstentions": report.get("abstentions") if isinstance(report.get("abstentions"), list) else [],
            "recommended_retry": bool(report.get("recommended_retry", True)),
        }
        brief = _fit(brief, MAX_BRIEF_BYTES)
        path = self.dir / f"failure_brief_l{level_index:02d}_a{attempt}.json"
        path.write_text(json.dumps(brief, ensure_ascii=False, indent=1) + "\n")
        self.brief_paths[level_index] = path
        self._event(level_index, attempt, "failure_brief", f"{path.name}, {len(brief['inherited_core_rules'])} inherited rules")

    def _current_evidence_only(self, shared: Any, current: set[str]) -> dict[str, Any]:
        """Keep only brief items that cite the current failed trajectories."""

        def cite(item: dict[str, Any]) -> dict[str, Any] | None:
            refs = [r for r in self.index.valid_refs(item.get("evidence_refs") or []) if r.split(":", 1)[0] in current]
            return {**item, "evidence_refs": refs} if refs else None

        cleaned: dict[str, Any] = {}
        for key, value in (shared or {}).items() if isinstance(shared, dict) else []:
            if isinstance(value, list):
                kept = []
                for item in value:
                    if isinstance(item, dict) and "evidence_refs" in item:
                        item = cite(item)
                    if item is not None:
                        kept.append(item)
                cleaned[key] = kept
            elif isinstance(value, dict) and "evidence_refs" in value:
                cleaned[key] = cite(value) or {**value, "evidence_refs": []}
            else:
                cleaned[key] = value
        return cleaned

    def _rule_candidates(self, level_index: int) -> list[dict[str, Any]]:
        """Supported lineage entries from earlier levels, as the failure brief's prior rules."""

        candidates = []
        for entry in self.entries.values():
            if not entry["active"] or entry["level"] >= level_index or entry["status"] not in {"supported", "restricted"}:
                continue
            trajectories = {ref.split(":", 1)[0] for ref in entry["evidence_refs"]}
            levels = sorted({int(ref[1:3]) for ref in entry["evidence_refs"]})
            candidates.append({
                "rule_id": entry["entry_id"],
                "rule_type": ("win_predicate" if entry["kind"] in {"completion", "insufficient_state"}
                              else "invariant" if entry["kind"] == "invariant" else "mechanic"),
                "statement": entry["finding"],
                "scope": entry["conditions"],
                "prior_status": "supported",
                "origin_levels": levels,
                "independent_trajectories": len(trajectories),
                "winner_exercised": any(self.winners.get(level) in trajectories for level in levels),
                "prior_evidence_refs": entry["evidence_refs"][:6],
            })
        candidates.sort(key=lambda c: (not c["winner_exercised"], -c["independent_trajectories"], c["rule_id"]))
        return candidates[:MAX_RULE_CANDIDATES]

    # -- shared helpers ------------------------------------------------------------------
    def _notes(self, trajectories: Sequence[IndexedTrajectory]) -> list[dict[str, Any]]:
        notes = []
        for trajectory in trajectories:
            items = [
                {
                    "summary": str(note.get("summary", "")).strip(),
                    "details": str(note.get("details", "")).strip()[:MAX_NOTE_CHARS],
                }
                for note in trajectory.notes[:MAX_NOTES_PER_TRAJECTORY]
                if str(note.get("summary", "")).strip() or str(note.get("details", "")).strip()
            ]
            if items:
                notes.append({"trajectory_id": trajectory.trajectory_id, "notes": items})
        return notes

    @staticmethod
    def _entry_view(entry: dict[str, Any]) -> dict[str, Any]:
        return {key: entry[key] for key in ("entry_id", "kind", "finding", "status", "conditions", "evidence_refs")}

    def _knowledge_view(self) -> dict[str, Any] | None:
        """The knowledge memory without the game's identity (the consolidator is source-blind)."""

        return self.knowledge["knowledge"] if self.knowledge else None

    # -- state between an interrupted run and its resumption ------------------------------
    def _save(self) -> None:
        state = {
            "game": self.game,
            "version": self.version,
            "memory_file": self.memory_path.name if self.memory_path else None,
            "failure_briefs": {str(level): path.name for level, path in self.brief_paths.items()},
            "observed": sorted(self.observed),
            "winners": {str(level): tid for level, tid in self.winners.items()},
            "entries": self.entries,
            "records": self.records,
            "knowledge": self.knowledge,
            "reports": self.reports,
            "events": self.events,
        }
        temporary = self.dir / "state.json.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False) + "\n")
        temporary.replace(self.dir / "state.json")

    def _load(self) -> None:
        state = json.loads((self.dir / "state.json").read_text())
        if state.get("game") != self.game:
            raise ValueError(f"{self.dir} holds memory of {state.get('game')!r}, not {self.game!r}")
        self.version = int(state["version"])
        self.memory_path = self.dir / state["memory_file"] if state.get("memory_file") else None
        self.brief_paths = {int(level): self.dir / name for level, name in state["failure_briefs"].items()}
        self.observed = {tuple(pair) for pair in state["observed"]}
        self.winners = {int(level): tid for level, tid in state["winners"].items()}
        self.entries, self.records = state["entries"], state["records"]
        self.knowledge, self.reports, self.events = state["knowledge"], state["reports"], state["events"]

    def _write_json(self, name: str, payload: Any) -> None:
        (self.dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")

    def _event(self, level_index: int, attempt: int | None, kind: str, detail: str) -> None:
        self.events.append({"level_index": level_index, "attempt": attempt, "event": kind, "detail": detail})


def _final_state(trajectory: IndexedTrajectory) -> str:
    if not trajectory.steps:
        return ""
    step = trajectory.steps[-1]
    return str(step.get("state_after", step.get("state", "")))


def _fit(brief: dict[str, Any], limit: int) -> dict[str, Any]:
    """Trim the longest lists of a brief from the end until it fits the harness's size cap."""

    def size() -> int:
        return len(json.dumps(brief, ensure_ascii=False, indent=1).encode("utf-8"))

    while size() > limit:
        lists = [(key, value) for key, value in brief["shared_brief"].items() if isinstance(value, list) and value]
        lists += [("__inherited__", brief["inherited_core_rules"])] if brief["inherited_core_rules"] else []
        if not lists:
            break
        key, longest = max(lists, key=lambda kv: len(json.dumps(kv[1], ensure_ascii=False)))
        longest.pop()
    return brief
