"""CoMATE's consolidation with a scripted model: what reaches the agents, and that the harness accepts it."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

from agents.templates.agentica.scope import memories as harness_memories  # noqa: E402

from comate.memory.comate import CoMATEMemory, load_prompt  # noqa: E402
from comate.memory.evidence import EvidenceIndex  # noqa: E402
from comate.memory.llm import ConsolidationError, run_analysis  # noqa: E402
from comate.memory.trajectory import RouteTrajectory  # noqa: E402

GAME = "cd82"


def grid(fill: int, cells: dict[tuple[int, int], int] | None = None) -> list[list[int]]:
    rows = [[fill] * 4 for _ in range(4)]
    for (x, y), value in (cells or {}).items():
        rows[y][x] = value
    return rows


def step(action, level_before, level_after, g, state="NOT_FINISHED"):
    return {"action": action, "x": None, "y": None, "level_before": level_before,
            "level_after": level_after, "state_after": state, "grid": g, "solved_grid": None}


def round_of(level: int, attempt: int, winner_slot: int | None, win: bool = False) -> list[RouteTrajectory]:
    routes = []
    for slot in range(1, 7):
        solved = slot == winner_slot
        steps = [
            step("ACTION3", level, level, grid(0, {(1, 1): 9})),
            step("ACTION4", level, level, grid(0, {(1, 1): 9})),
            step("ACTION1", level, level + int(solved), grid(5) if solved else grid(0, {(1, 1): 9}),
                 "WIN" if solved and win else "NOT_FINISHED"),
        ]
        routes.append(RouteTrajectory(
            GAME, level, attempt, slot, solved, grid(0), tuple(steps),
            notes=({"summary": f"agent {slot}", "details": "ACTION3 seems to push the blue square"},),
            failure_kind="none" if solved else "budget",
        ))
    return routes


class FakeChat:
    """Answers each prompt with a scripted report; the first segment asks for evidence once."""

    def __init__(self) -> None:
        self.users: list[str] = []
        self.calls = 0
        self.asked = False

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        self.users.append(user)
        ids = re.findall(r"l\d\d_t\d\d", user)
        if system.startswith("You read one segment"):
            tid = re.search(r"Trajectory (l\d\d_t\d\d)", user).group(1)
            if not self.asked:
                self.asked = True
                return json.dumps({"status": "request_evidence", "working_summary": "check",
                                   "requests": [{"request_id": "q1", "tool": "get_frame", "args": {"ref": f"{tid}:f1"}}]})
            assert "Evidence returned" not in user or "frame" in user
            return json.dumps({"status": "final", "report": {
                "observations": [{"kind": "control", "claim": "ACTION3 leaves the blue square in place",
                                  "conditions": "", "evidence_refs": [f"{tid}:a1", "l09_t99:a1"]}],
                "contradictions": [], "open_questions": ["what ACTION4 does"]}})
        if system.startswith("You consolidate what several agents learned"):
            prior = re.findall(r"E-[0-9a-f]{16}", user)
            return json.dumps({"status": "final", "report": {"entries": [
                {"kind": "control", "finding": "ACTION1 beside the gray door changes the board",
                 "evidence_refs": [f"{ids[0]}:a3"], "status": "supported", "conditions": "the door is visible",
                 "revises": prior[:1]},
                {"kind": "mechanic", "finding": "an entry with no real evidence",
                 "evidence_refs": ["l42_t01:a1"], "status": "supported", "conditions": "", "revises": []},
            ]}})
        if system.startswith("You build a small online observation view"):
            tid, number = re.search(r'"ref": "(l\d\d_t\d\d):a(\d+)"', user).groups()
            return json.dumps({"status": "final", "report": {
                "online_observations": [
                    {"trigger": "ACTION1", "subject": "the blue square beside the gray door",
                     "visible_preconditions": ["the blue square touches the gray door"],
                     "effect_kind": "scene_transition", "observed_effect": "the whole board is replaced by a new layout",
                     "limits": [], "evidence_refs": [f"{tid}:a{number}"]},
                    {"trigger": "ACTION3", "subject": "the blue square",
                     "visible_preconditions": ["open floor beside the blue square"], "effect_kind": "translate",
                     "observed_effect": "the blue square shifts one cell", "limits": [],
                     "evidence_refs": [f"{tid}:a1"]},
                    {"trigger": "ACTION3", "subject": "the block at (3, 4)", "visible_preconditions": ["x"],
                     "effect_kind": "translate", "observed_effect": "it shifts", "limits": [],
                     "evidence_refs": [f"{tid}:a1"]},
                ],
                "online_frontiers": [
                    {"subject": "the gray door", "known_boundary": "the gray door stays shut while the red bar shows",
                     "unresolved_dimension": "what opens the gray door", "evidence_refs": [f"{tid}:a2"]},
                ]}})
        if system.startswith("You rewrite the complete cross-level knowledge"):
            return json.dumps({"status": "final", "report": {
                "schema_version": "arc3.game_knowledge_memory.v2", "game": "?", "through_level": 0,
                "knowledge": {"entities": [{"entity": "blue square", "appearance": "blue", "role": "avatar"}],
                              "controls": [], "state_variables": [], "mechanics": [], "level_progression": [],
                              "uncertainties": ["what ACTION4 does"]}}})
        if system.startswith("You are reconciling six separately sampled failed"):
            rule = re.findall(r'"rule_id": "(E-[0-9a-f]{16})"', user)
            current = [i for i in ids if i.startswith("l01_")]
            return json.dumps({"status": "final", "report": {
                "inherited_core_rules": [
                    {"rule_id": rule[0], "rule_type": "mechanic", "statement": "s", "current_status": "untested_here"},
                    {"rule_id": "E-ffffffffffffffff", "rule_type": "mechanic", "statement": "invented"},
                ],
                "shared_brief": {
                    "situation": {"summary": "all six stalled at the door", "evidence_refs": [f"{current[0]}:a2"]},
                    "supported": [{"claim": "ACTION4 did nothing", "evidence_refs": [f"{current[0]}:a2"]},
                                  {"claim": "cites only a prior level", "evidence_refs": ["l00_t02:a1"]}],
                    "encountered_problems": [], "failed_approaches": [], "progress_signals": [],
                    "coverage_gaps": [], "open_questions": ["what opens the door"], "do_not_repeat": [],
                    "next_tests": [],
                },
                "abstentions": [], "recommended_retry": True}})
        raise AssertionError(f"unexpected prompt: {system[:60]!r}")


def test_a_completed_level_becomes_queryable_collective_memory(tmp_path):
    chat = FakeChat()
    memory = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=chat, segment_steps=2, workers=2)
    memory.observe(0, 0, round_of(0, 0, winner_slot=2))

    assert memory.memory_path is not None and memory.version == 1
    consolidated = harness_memories._ConsolidatedMemory(memory.memory_path)  # the harness's own reader
    assert consolidated.has_online_records
    found = consolidated.observation_catalog(trigger="ACTION3", subject="the blue square", effect_kind="translate")
    assert len(found) == 1 and found[0]["observed_scope"]["observed_levels"] == [0]
    records = json.loads(memory.memory_path.read_text())["online_records"]
    assert {r["record_type"] for r in records} == {"observation", "frontier"}
    assert all(s["ref"].startswith("l00_t02:") for r in records for s in r["supporting_sources"])
    assert any(e["event"] == "record_rejected" and "coordinate" in e["detail"] for e in memory.events)

    lineage = [e for e in memory.entries.values()]
    assert len(lineage) == 1 and lineage[0]["evidence_refs"] == ["l00_t02:a3"]  # the uncited entry is dropped
    reports = memory.reports["l00_t01"]
    assert len(reports) == 2 and all("l09_t99:a1" not in r.get("observations", [{}])[0]["evidence_refs"]
                                     for r in reports if r.get("observations"))
    assert memory.knowledge["through_level"] == 0 and memory.knowledge["game"] == GAME

    env = memory.environment(1, 0)
    assert env == {"COMATE_MEMORY_MODE": "unified-v2-continuity",
                   "COMATE_CONSOLIDATED_MEMORY_PATH": str(memory.memory_path)}
    assert all(GAME not in user for user in chat.users)  # the consolidator never sees the game's identity


def test_a_failed_round_gives_the_retry_a_brief_the_harness_accepts(tmp_path, monkeypatch):
    chat = FakeChat()
    memory = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=chat, segment_steps=3, workers=2)
    memory.observe(0, 0, round_of(0, 0, winner_slot=2))
    memory.observe(1, 0, round_of(1, 0, winner_slot=None))

    path = memory.brief_paths[1]
    assert "COMATE_RETRY_BRIEF_PATH" not in memory.environment(1, 0)
    assert memory.environment(1, 1)["COMATE_RETRY_BRIEF_PATH"] == str(path)
    brief = json.loads(path.read_text())
    assert [rule["rule_id"] for rule in brief["inherited_core_rules"]] == [next(iter(memory.entries))]
    assert [item["claim"] for item in brief["shared_brief"]["supported"]] == ["ACTION4 did nothing"]

    from agents.templates.agentica import agent as harness_agent

    monkeypatch.setenv("COMATE_RETRY_BRIEF_PATH", str(path))
    injected, prompt = harness_agent._load_retry_brief(GAME, 1)
    assert injected is not None and "CURRENT-LEVEL FAILURE DELTA" in prompt


def test_a_level_solved_on_retry_revises_memory_and_keeps_earlier_versions(tmp_path):
    memory = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=FakeChat(), segment_steps=3, workers=2)
    memory.observe(0, 0, round_of(0, 0, winner_slot=2))
    first = memory.memory_path
    memory.observe(1, 0, round_of(1, 0, winner_slot=None))
    memory.observe(1, 1, round_of(1, 1, winner_slot=3))

    assert memory.version == 2 and first.exists() and memory.memory_path != first
    revised = [e for e in memory.entries.values() if not e["active"]]
    assert len(revised) == 1 and memory.entries[revised[0]["superseded_by"]]["level"] == 1
    records = json.loads(memory.memory_path.read_text())["online_records"]
    transition = next(r for r in records if r["effect_kind"] == "scene_transition")
    assert transition["observed_scope"]["observed_levels"] == [0, 1]  # one entry, revised as a whole
    assert (memory.dir / "superseded_records.jsonl").exists()
    harness_memories._ConsolidatedMemory(memory.memory_path)


def test_no_consolidation_when_no_later_round_would_read_it(tmp_path):
    chat = FakeChat()
    memory = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=chat, max_retries=1, workers=1)
    memory.observe(0, 1, round_of(0, 1, winner_slot=None))  # blocked after its retry
    memory.observe(0, 0, round_of(0, 0, winner_slot=4, win=True))  # the game is won
    assert chat.calls == 0 and memory.memory_path is None
    assert [e["event"] for e in memory.events] == ["skipped", "skipped"]


def test_a_new_run_starts_from_empty_memory(tmp_path):
    a = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=FakeChat())
    assert a.environment(0, 0) == {"COMATE_MEMORY_MODE": "unified-v2-continuity"}
    assert not any(a.dir.iterdir())


# -- the analysis loop -------------------------------------------------------------------
class Scripted:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.users: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.users.append(user)
        return self.answers.pop(0)


def test_run_analysis_answers_evidence_requests_and_repairs_bad_json():
    index = EvidenceIndex(width=6)
    index.add(round_of(0, 0, winner_slot=1)[0])
    chat = Scripted(
        "not json",
        json.dumps({"status": "request_evidence", "requests": [
            {"request_id": "q1", "tool": "compare_frames", "args": {"ref_a": "l00_t01:entry_frame", "ref_b": "l00_t01:f1"}},
            {"request_id": "q2", "tool": "delete_files", "args": {}}]}),
        json.dumps({"status": "final", "report": {"ok": True}}),
    )
    assert run_analysis(chat, "system", {"segment": "text"}, lookup=index.run_request) == {"ok": True}
    assert "could not be used" in chat.users[1]
    assert "1 cells changed" in chat.users[2] and "unknown tool 'delete_files'" in chat.users[2]


def test_run_analysis_refuses_endless_evidence_requests():
    ask = json.dumps({"status": "request_evidence", "requests": [{"request_id": "q", "tool": "get_frame", "args": {}}]})
    with pytest.raises(ConsolidationError, match="told to finish"):
        run_analysis(Scripted(ask, ask, ask, ask), "system", {}, lookup=None)


def test_run_analysis_repairs_an_answer_without_the_documented_status():
    chat = Scripted(json.dumps({"entries": []}), json.dumps({"report": {"entries": [1]}}))
    assert run_analysis(chat, "system", {}, lookup=None) == {"entries": [1]}
    assert "has status None" in chat.users[1]
    with pytest.raises(ConsolidationError, match="last answer began"):
        run_analysis(Scripted(*[json.dumps({"entries": []})] * 3), "system", {}, lookup=None)


def test_campaign_prompts_render_without_template_braces():
    for name in ("level_observations.txt", "memory_knowledge.txt", "failure_brief.txt",
                 "trajectory_segment.txt", "level_lineage.txt"):
        text = load_prompt(name)
        assert "{{" not in text and "}}" not in text and '"evidence_refs"' in text or name == "memory_knowledge.txt"


def test_a_local_server_wins_over_an_empty_platform_key(monkeypatch):
    from comate.memory.llm import use_local_agentica_server

    monkeypatch.setenv("S_M_BASE_URL", "http://localhost:2345")
    monkeypatch.setenv("AGENTICA_API_KEY", "")  # what a copied .env.example leaves
    use_local_agentica_server()
    assert "AGENTICA_API_KEY" not in __import__("os").environ


def test_comate_memory_survives_a_restart(tmp_path):
    first = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=FakeChat(), segment_steps=3, workers=2,
                         state_dir=tmp_path / "memory")
    first.observe(0, 0, round_of(0, 0, winner_slot=2))

    chat = FakeChat()
    second = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=chat, state_dir=tmp_path / "memory")
    assert (second.memory_path, second.version, second.entries) == (first.memory_path, 1, first.entries)
    second.resume(0, 0, round_of(0, 0, winner_slot=2))  # consolidated before: only re-indexed
    assert chat.calls == 0 and "l00_t02" in second.index.trajectories
    assert second.environment(1, 0) == first.environment(1, 0)


def test_resume_redoes_a_consolidation_that_never_finished(tmp_path):
    chat = FakeChat()
    memory = CoMATEMemory(game=GAME, work_dir=tmp_path, chat=chat, segment_steps=3, workers=2,
                          state_dir=tmp_path / "memory")
    memory.resume(0, 0, round_of(0, 0, winner_slot=2))
    assert chat.calls > 0 and memory.memory_path is not None and (0, 0) in memory.observed
