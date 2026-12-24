"""Tests for the six-agent protocol, its scoring and its trajectories (no model API)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import score_runs  # noqa: E402

from comate.memory import NoSharedMemory  # noqa: E402
from comate.memory.trajectory import RouteTrajectory, render_trajectory, step_lines  # noqa: E402
from comate.config import N6Config  # noqa: E402
from comate.runtime import harness  # noqa: E402


# -- scoring -------------------------------------------------------------------
@pytest.mark.parametrize(
    "game, actions, rhae, lae",
    [
        ("CD82", [15, 28, 64, 26, 31, 37], 48.7, 68.3),
        ("CD82", [15, 15, 32, 14, 13, 16], 100.0, 92.2),
        ("SK48", [21, 309, 52, None, None, None, None, None], 14.6, 32.2),
        ("SK48", [23, 61, 89, 206, 450, 264, 115, 615], 56.3, 73.1),
        ("R11L", [6, None, None, None, None, None], 4.8, 16.7),
        ("R11L", [6, 29, 20, 31, 84, 325], 56.0, 76.8),
    ],
)
def test_scores_match_table_2(game, actions, rhae, lae):
    scores = score_runs.score_game(score_runs.load_baselines()[game.lower()], actions)
    assert round(scores["rhae"], 1) == rhae
    assert round(scores["lae"], 1) == lae


# -- trajectories --------------------------------------------------------------
def grid(fill: int, cells: dict[tuple[int, int], int] | None = None) -> list[list[int]]:
    rows = [[fill] * 4 for _ in range(4)]
    for (x, y), value in (cells or {}).items():
        rows[y][x] = value
    return rows


def step(action, level_before, level_after, state, g, solved=None, x=None, y=None):
    return {"action": action, "x": x, "y": y, "level_before": level_before,
            "level_after": level_after, "state_after": state, "state": state,
            "grid": g, "solved_grid": solved}


def test_step_lines_fold_repeats_and_mark_completion():
    start = grid(0)
    steps = (
        step("ACTION1", 0, 0, "NOT_FINISHED", start),
        step("ACTION1", 0, 0, "NOT_FINISHED", start),
        step("ACTION1", 0, 0, "NOT_FINISHED", start),
        step("ACTION6", 0, 0, "NOT_FINISHED", grid(0, {(1, 2): 5}), x=1, y=2),
        step("ACTION2", 0, 1, "NOT_FINISHED", grid(7), solved=grid(0, {(1, 2): 5, (3, 3): 9})),
    )
    trajectory = RouteTrajectory("cd82", 0, 0, 1, True, start, steps)
    lines = step_lines(trajectory)
    assert lines[0] == "1-3. ACTION1 x3 -> no visible change"
    assert lines[1].startswith("4. ACTION6 at (x=1, y=2) -> 1 cells changed")
    assert "LEVEL COMPLETED" in lines[2] and "0->9 x1" in lines[2]
    text = render_trajectory(trajectory)
    assert "solved the level in 5 actions" in text and "Agent notes:" in text


# -- the six-agent protocol -----------------------------------------------------
class RecordingMemory(NoSharedMemory):
    name = "recording"

    def __init__(self) -> None:
        self.seen: list[tuple[int, int, int]] = []

    def environment(self, level_index: int, attempt: int) -> dict[str, str]:
        return {"COMATE_MEMORY_MODE": f"level-{level_index}-attempt-{attempt}"} if self.seen else {}

    def observe(self, level_index, attempt, trajectories):
        self.seen.append((level_index, attempt, sum(t.solved for t in trajectories)))


def fake_route(slot, attempt, level_index, actions, solved, checkpoint=None, won=False):
    steps = [step("ACTION1", level_index, level_index, "NOT_FINISHED", grid(0)) for _ in range(actions - 1)]
    steps.append(step("ACTION1", level_index, level_index + int(solved),
                      "WIN" if won else "NOT_FINISHED", grid(0)))
    return harness.HarnessRoute(
        route_id=f"route-{slot:02d}", slot=slot, attempt=attempt, steps=steps, solved=solved,
        won=won, levels_completed=level_index + int(solved),
        checkpoint=checkpoint if solved else None, failure_kind="none" if solved else "budget",
    )


def test_retry_counts_the_earlier_round_and_passes_budgets(tmp_path, monkeypatch):
    checkpoint = tmp_path / "entry.json"
    checkpoint.write_text(json.dumps({"current_frame_snapshot": {"grid": grid(4)}}))
    calls: list[dict] = []

    def fake_launch_routes(*, level_index, attempt, action_limit, memory_env, checkpoint, **_):
        calls.append({"level": level_index, "attempt": attempt, "limit": action_limit,
                      "memory": memory_env.get("COMATE_MEMORY_MODE"), "checkpoint": checkpoint})
        if level_index == 0:  # slot 3 solves fastest
            return tuple(fake_route(s, attempt, 0, 40 + s, s in (3, 5), str(tmp_path / "entry.json"))
                         for s in range(1, 7))
        if level_index == 1 and attempt == 0:  # everyone fails
            return tuple(fake_route(s, attempt, 1, 500, False) for s in range(1, 7))
        if level_index == 1:  # slot 2 solves the retry and wins the game
            return tuple(fake_route(s, attempt, 1, 120 if s == 2 else 1000, s == 2,
                                    str(tmp_path / "entry.json"), won=True)
                         for s in range(1, 7))
        raise AssertionError("no further level")

    monkeypatch.setattr(harness, "launch_routes", fake_launch_routes)
    memory = RecordingMemory()
    runner = harness.HarnessN6Runner(
        game_id="cd82", config=N6Config(max_retries=1), memory=memory,
        initial_actions=500, retry_actions=1000, runs_root=tmp_path / "runs", output_dir=str(tmp_path / "out"),
    )
    result = runner.run()

    assert [(c["level"], c["attempt"], c["limit"]) for c in calls] == [(0, 0, 500), (1, 0, 500), (1, 1, 1000)]
    assert calls[0]["memory"] is None and calls[0]["checkpoint"] is None
    assert calls[2]["memory"] == "level-1-attempt-1"
    assert memory.seen == [(0, 0, 2), (1, 0, 0), (1, 1, 1)]
    level0 = json.loads((tmp_path / "out/cd82/level_00/level_summary.json").read_text())
    level1 = json.loads((tmp_path / "out/cd82/level_01/level_summary.json").read_text())
    assert (level0["winner_slot"], level0["scored_actions"]) == (3, 43)
    assert (level1["solved_on_attempt"], level1["winner_slot"], level1["scored_actions"]) == (1, 2, 620)
    game = json.loads((tmp_path / "out/cd82/game_summary.json").read_text())
    assert game["levels_completed"] == 2 and game["won"] is True
    assert result.levels_completed == 2
    assert level1["rounds"][1]["memory_env"] == {"COMATE_MEMORY_MODE": "level-1-attempt-1"}


def test_blocked_level_ends_the_game(tmp_path, monkeypatch):
    def fake_launch_routes(*, level_index, attempt, **_):
        return tuple(fake_route(s, attempt, level_index, 30, False) for s in range(1, 7))

    monkeypatch.setattr(harness, "launch_routes", fake_launch_routes)
    runner = harness.HarnessN6Runner(game_id="cd82", config=N6Config(max_retries=1),
                                     runs_root=tmp_path / "runs", output_dir=str(tmp_path / "out"))
    result = runner.run()
    record = json.loads((tmp_path / "out/cd82/level_00/level_summary.json").read_text())
    assert result.levels_completed == 0 and record["solved"] is False and len(record["rounds"]) == 2


def test_route_environment_sets_and_clears_budget_and_memory(monkeypatch, tmp_path):
    monkeypatch.setenv("COMATE_LEVEL_ACTION_LIMIT", "7")
    monkeypatch.setenv("COMATE_RETRY_BRIEF_PATH", "stale.json")
    env = harness.route_environment(runs_root=tmp_path, game_id="cd82", run_version="v", level_index=2,
                                    slot=4, checkpoint=None, config=N6Config())
    assert "COMATE_LEVEL_ACTION_LIMIT" not in env and env["COMATE_STOP_AFTER_LEVEL"] == "3"
    assert "COMATE_RETRY_BRIEF_PATH" not in env
    env = harness.route_environment(runs_root=tmp_path, game_id="cd82", run_version="v", level_index=2,
                                    slot=4, checkpoint="c.json", config=N6Config(), action_limit=500,
                                    memory_env={"COMATE_MEMORY_MODE": "unified-v2-continuity"})
    assert env["COMATE_LEVEL_ACTION_LIMIT"] == "500" and env["COMATE_ROUTE_SLOT"] == "4"
    assert env["COMATE_MEMORY_MODE"] == "unified-v2-continuity" and env["COMATE_RESTORE_CHECKPOINT_PATH"] == "c.json"


def test_read_steps_keeps_only_the_level(tmp_path):
    arc = tmp_path / "arc"
    arc.mkdir()
    rows = [step("ACTION1", 0, 0, "NOT_FINISHED", grid(0)), step("ACTION2", 0, 1, "NOT_FINISHED", grid(1)),
            step("ACTION3", 1, 1, "NOT_FINISHED", grid(1))]
    (arc / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    level0 = harness.read_steps(tmp_path, 0)
    assert [r["action"] for r in level0] == ["ACTION1", "ACTION2"] and level0[-1]["state"] == "NOT_FINISHED"


def test_launch_route_finds_the_run_the_harness_writes(tmp_path, monkeypatch):
    """The harness writes <COMATE_RUNS_ROOT>/<stamp>_<run_version>_<game> from ``harness/``."""

    class FakeProcess:
        def __init__(self, command, *, cwd, env, **_):
            run_dir = Path(env["COMATE_RUNS_ROOT"]) / f"20260101_000000_{env['COMATE_RUN_VERSION']}_cd82"
            (run_dir / "arc").mkdir(parents=True)
            rows = [step("ACTION1", 0, 0, "NOT_FINISHED", grid(0)), step("ACTION2", 0, 1, "NOT_FINISHED", grid(1))]
            (run_dir / "arc" / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(harness.subprocess, "Popen", FakeProcess)
    monkeypatch.chdir(tmp_path)
    route = harness.launch_route(route_id="route-01", slot=1, game_id="cd82", level_index=0, attempt=0,
                                 checkpoint=None, config=N6Config(), runs_root=Path("runs"),
                                 timeout_seconds=10, action_limit=500)
    assert route.solved and route.action_count == 2
    assert route.run_dir.resolve().is_relative_to((tmp_path / "runs").resolve())


def test_winner_without_checkpoint_stops_with_a_reason(tmp_path, monkeypatch):
    def fake_launch_routes(*, level_index, attempt, **_):
        return tuple(fake_route(s, attempt, level_index, 30, s == 1, checkpoint=None) for s in range(1, 7))

    monkeypatch.setattr(harness, "launch_routes", fake_launch_routes)
    runner = harness.HarnessN6Runner(game_id="cd82", config=N6Config(),
                                     runs_root=tmp_path / "runs", output_dir=str(tmp_path / "out"))
    result = runner.run()
    game = json.loads((tmp_path / "out/cd82/game_summary.json").read_text())
    assert result.levels_completed == 1 and "no checkpoint" in result.stopped
    assert game["stopped"] == result.stopped


def test_a_round_where_every_agent_crashes_stops_without_a_retry(tmp_path, monkeypatch):
    calls = []

    def fake_launch_routes(*, level_index, attempt, **_):
        calls.append((level_index, attempt))
        return tuple(harness.HarnessRoute(route_id=f"route-{s:02d}", slot=s, attempt=attempt,
                                          failure_kind="process", log_path=tmp_path / "route.log")
                     for s in range(1, 7))

    monkeypatch.setattr(harness, "launch_routes", fake_launch_routes)
    runner = harness.HarnessN6Runner(game_id="cd82", config=N6Config(max_retries=1),
                                     runs_root=tmp_path / "runs", output_dir=str(tmp_path / "out"))
    result = runner.run()
    assert calls == [(0, 0)] and "exited with an error" in result.stopped
    assert not (tmp_path / "out/cd82/level_00/level_summary.json").exists()


def test_the_shipped_traces_reproduce_table_2():
    games = {
        game_dir.name: score_runs.score_game(score_runs.load_baselines()[game_dir.name], score_runs.read_traces(game_dir))
        for game_dir in sorted((ROOT / "examples" / "traces").iterdir()) if game_dir.is_dir()
    }
    total = score_runs.summarize(games)
    assert (round(total["rhae"], 1), round(total["lae"], 1)) == (80.1, 85.9)
    assert (total["completed"], total["full_score_levels"], total["clears"], total["full_score_clears"]) == (171, 132, 22, 12)


def test_a_timed_out_agent_is_interrupted_so_it_can_save_before_it_ends(tmp_path, monkeypatch):
    marker = tmp_path / "saved"
    script = (
        "import signal, sys, time\n"
        f"def save(*_):\n    open({str(marker)!r}, 'w').write('notes and usage')\n    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, save)\n"
        "time.sleep(30)\n"
    )
    monkeypatch.setattr(harness, "route_command", lambda game_id, run_version: [sys.executable, "-c", script])
    monkeypatch.setattr(harness, "INTERRUPT_GRACE_SECONDS", 10)
    route = harness.launch_route(route_id="route-01", slot=1, game_id="cd82", level_index=0, attempt=0,
                                 checkpoint=None, config=N6Config(), runs_root=tmp_path / "runs",
                                 timeout_seconds=1, action_limit=500)
    assert marker.read_text() == "notes and usage"
    assert route.failure_kind == "timeout" and not route.solved


def test_harness_exit_hooks_run_once_on_interrupt():
    sys.path.insert(0, str(ROOT / "harness"))
    import run_layout

    calls = []
    run_layout.register_exit_hook(lambda: calls.append("saved"))
    run_layout.register_exit_hook(lambda: 1 / 0)  # one failing hook does not stop the others
    run_layout.run_exit_hooks()
    run_layout.run_exit_hooks()
    assert calls == ["saved"]


def write_run(root, name, level, actions, solved, won=False):
    """A route's run directory as the harness leaves it: steps, and the next checkpoint if solved."""

    run_dir = root / name
    (run_dir / "arc").mkdir(parents=True)
    rows = [step("ACTION1", level, level, "NOT_FINISHED", grid(0)) for _ in range(actions - 1)]
    rows.append(step("ACTION1", level, level + int(solved), "WIN" if won else "NOT_FINISHED", grid(1)))
    (run_dir / "arc" / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if solved:
        directory = run_dir / "arc" / "checkpoints" / f"entry_level_{level + 1}"
        directory.mkdir(parents=True)
        (directory / "checkpoint.json").write_text(json.dumps({"current_frame_snapshot": {"grid": grid(level + 2)}}))
    return run_dir


def recorded_route(root, level, attempt, slot, actions, solved, won=False, failure_kind=None):
    run_dir = write_run(root, f"l{level}_a{attempt}_s{slot}", level, actions, solved, won)
    route = harness.HarnessRoute(route_id=f"route-{slot:02d}", slot=slot, attempt=attempt, run_dir=run_dir,
                                 steps=harness.read_steps(run_dir, level), solved=solved, won=won,
                                 levels_completed=level + int(solved),
                                 failure_kind=failure_kind or ("none" if solved else "budget"))
    checkpoint = run_dir / "arc" / "checkpoints" / f"entry_level_{level + 1}" / "checkpoint.json"
    route.checkpoint = str(checkpoint) if solved else None
    return route


class ResumeMemory(RecordingMemory):
    def __init__(self) -> None:
        super().__init__()
        self.resumed: list[tuple[int, int, int]] = []

    def resume(self, level_index, attempt, trajectories):
        self.resumed.append((level_index, attempt, sum(t.solved for t in trajectories)))


def test_an_interrupted_run_resumes_after_its_last_completed_level(tmp_path, monkeypatch):
    runs, out = tmp_path / "runs", tmp_path / "out"

    def first_run(*, level_index, attempt, **_):
        if level_index == 0:
            return tuple(recorded_route(runs, 0, attempt, s, 20 + s, s == 3) for s in range(1, 7))
        return tuple(harness.HarnessRoute(route_id=f"route-{s:02d}", slot=s, attempt=attempt,
                                          failure_kind="process", log_path=tmp_path / "log") for s in range(1, 7))

    monkeypatch.setattr(harness, "launch_routes", first_run)
    first = harness.HarnessN6Runner(game_id="cd82", config=N6Config(), memory=ResumeMemory(),
                                    runs_root=runs, output_dir=str(out))
    assert first.run().stopped and not (out / "cd82/level_01/level_summary.json").exists()

    calls = []

    def second_run(*, level_index, attempt, checkpoint, **_):
        calls.append((level_index, attempt, checkpoint))
        return tuple(recorded_route(runs / "again", 1, attempt, s, 30 + s, s == 1, won=True) for s in range(1, 7))

    monkeypatch.setattr(harness, "launch_routes", second_run)
    memory = ResumeMemory()
    result = harness.HarnessN6Runner(game_id="cd82", config=N6Config(), memory=memory,
                                     runs_root=runs, output_dir=str(out)).run(resume=True)
    level0_checkpoint = str(runs / "l0_a0_s3" / "arc" / "checkpoints" / "entry_level_1" / "checkpoint.json")
    assert calls == [(1, 0, level0_checkpoint)]
    assert memory.resumed == [(0, 0, 1)] and memory.seen == [(1, 0, 1)]
    game = json.loads((out / "cd82/game_summary.json").read_text())
    assert result.won and game["levels_completed"] == 2
    assert [level["scored_actions"] for level in game["levels"]] == [23, 31]


def test_resume_refuses_a_different_memory_method(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(harness, "launch_routes", lambda *, level_index, attempt, **_: tuple(
        recorded_route(tmp_path / "runs", 0, attempt, s, 10, s == 1) for s in range(1, 7)))
    harness.HarnessN6Runner(game_id="cd82", config=N6Config(), memory=ResumeMemory(),
                            runs_root=tmp_path / "runs", output_dir=str(out)).run(max_levels=1)
    with pytest.raises(ValueError, match="resume with the same method"):
        harness.HarnessN6Runner(game_id="cd82", config=N6Config(), runs_root=tmp_path / "runs",
                                output_dir=str(out)).run(resume=True)
