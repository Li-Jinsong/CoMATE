"""Run the gameplay agents as Arcgentica harness processes, level by level.

Each gameplay agent (the code calls one a route) is the Arcgentica harness in
``harness/``: an orchestrator on Symbolica's Agentica SDK with ``spawn_agent``,
``submit_action``, a shared ``memories`` store and a Python sandbox. One harness
process plays one level of one game, from the checkpoint the previous level's
winner left.

This module starts those processes, reads back what each agent did, and runs the
six-agent protocol around them:

* every level starts six routes from the same entry checkpoint, each with
  ``initial_actions`` actions (``COMATE_LEVEL_ACTION_LIMIT``);
* the fastest successful route's checkpoint is handed to the next level;
* a level all six routes fail gets ``max_retries`` further rounds of six routes
  from the same entry checkpoint, each with ``retry_actions`` further actions
  (``None`` runs until the route ends by itself);
* a cross-agent memory method (``comate.memory``) gives the harness memory
  settings every route of a round runs with and is shown the six trajectories
  after the round; B6 (``none``) keeps the harness default and shares nothing,
  CoMATE consolidates them into collective memory the agents can query.

A level is scored by the actions of the route that completes it; when it is
completed on a retry, the same slot's actions in the earlier rounds count too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Any

from ..config import N6Config
from ..memory import MemoryMethod, NoSharedMemory
from ..memory.trajectory import RouteTrajectory, own_notes
from ..paths import environments_dir

ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = ROOT / "harness"
INTERRUPT_GRACE_SECONDS = 60

# Settings a route must get only from this controller, never from the parent environment.
ROUTE_ENV_KEYS = (
    "COMATE_LEVEL_ACTION_LIMIT",
    "COMATE_RESTORE_CHECKPOINT_PATH",
    "COMATE_MEMORY_MODE",
    "COMATE_CONSOLIDATED_MEMORY_PATH",
    "COMATE_RETRY_BRIEF_PATH",
    "COMATE_LINEAGE_CONTEXT_PATH",
    "COMATE_KNOWLEDGE_MEMORY_PATH",
)


@dataclass
class HarnessRoute:
    """One harness process and what it did on one level."""

    route_id: str
    slot: int
    attempt: int = 0
    run_dir: Path | None = None
    solved: bool = False
    won: bool = False
    levels_completed: int = 0
    steps: list[dict[str, Any]] = field(default_factory=list)
    checkpoint: str | None = None
    notes_payload: dict[str, Any] | None = None
    failure_kind: str = "none"
    error: str | None = None
    log_path: Path | None = None

    @property
    def action_count(self) -> int:
        return len([step for step in self.steps if step["action"] != "RESET"])

    @property
    def changes(self) -> tuple[str, ...]:
        return tuple(
            f"{step['action']}: {step['level_before']} -> {step['level_after']}"
            for step in self.steps
            if step["level_after"] != step["level_before"]
        )


def route_command(game_id: str, run_version: str) -> list[str]:
    """The harness entry point for one route."""

    return [
        sys.executable,
        str(HARNESS_DIR / "main.py"),
        "--agent", "arcgentica",
        "--game", game_id,
        "--run-version", run_version,
    ]


def route_environment(
    *,
    runs_root: Path,
    game_id: str,
    run_version: str,
    level_index: int,
    slot: int,
    checkpoint: str | None,
    config: N6Config,
    action_limit: int | None = None,
    memory_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """The environment one harness route runs with.

    The harness reads its run location, its stopping point, its action budget,
    its restore checkpoint and its memory settings from the environment, so one
    process is one route on one level.
    """

    env = dict(os.environ)
    for key in ROUTE_ENV_KEYS:
        env.pop(key, None)
    env["COMATE_RUNS_ROOT"] = str(runs_root)
    env["COMATE_RUN_VERSION"] = run_version
    env["COMATE_GAME_ID"] = game_id
    env["COMATE_STOP_AFTER_LEVEL"] = str(level_index + 1)
    env["COMATE_LEVEL_INDEX"] = str(level_index)
    env["COMATE_ROUTE_SLOT"] = str(slot)
    env["COMATE_AGENT_TOPOLOGY"] = env.get("COMATE_AGENT_TOPOLOGY", config.harness_topology)
    env.setdefault("VISUALIZE", "0")
    # The harness runs with ``harness/`` as its working directory, so a path
    # written relative to the repository root would point nowhere.
    if env.get("OPERATION_MODE", "").strip().lower() != "online":
        env["ENVIRONMENTS_DIR"] = environments_dir()
    if checkpoint:
        env["COMATE_RESTORE_CHECKPOINT_PATH"] = checkpoint
    if action_limit is not None:
        env["COMATE_LEVEL_ACTION_LIMIT"] = str(action_limit)
    env.update(memory_env or {})
    return env


def read_steps(run_dir: Path, level_index: int) -> list[dict[str, Any]]:
    """Read the steps a route played on its level from ``arc/steps.jsonl``.

    The completing action is the last step of the level; its ``level_after`` is
    one higher than its ``level_before``.
    """

    path = run_dir / "arc" / "steps.jsonl"
    if not path.exists():
        return []
    steps: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("level_before") != level_index:
            continue
        row["state"] = str(row.get("state_after", ""))
        steps.append(row)
    return steps


def read_route(
    run_root: Path, game_id: str, level_index: int
) -> tuple[Path | None, list[dict[str, Any]], str | None, dict[str, Any] | None]:
    """Find the run a route wrote and read the level, checkpoint and notes back out of it."""

    candidates = sorted(
        (path for path in run_root.glob(f"*_{game_id}") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        return None, [], None, None
    run_dir = candidates[-1]
    steps = read_steps(run_dir, level_index)
    checkpoint = run_dir / "arc" / "checkpoints" / f"entry_level_{level_index + 1}" / "checkpoint.json"
    notes_path = run_dir / "arc" / "route_notes.json"
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else None
    return run_dir, steps, (str(checkpoint) if checkpoint.exists() else None), notes


def load_route(record: dict[str, Any], level_index: int, attempt: int) -> HarnessRoute:
    """Rebuild a route of an earlier round from its level record and its run directory."""

    slot = int(record["slot"])
    route = HarnessRoute(
        route_id=f"route-{slot:02d}", slot=slot, attempt=attempt,
        failure_kind=str(record.get("failure_kind") or "none"), error=record.get("error"),
    )
    run_dir = Path(record["run_dir"]) if record.get("run_dir") else None
    if run_dir is not None and run_dir.exists():
        route.run_dir = run_dir
        route.steps = read_steps(run_dir, level_index)
        notes_path = run_dir / "arc" / "route_notes.json"
        route.notes_payload = json.loads(notes_path.read_text()) if notes_path.exists() else None
        checkpoint = run_dir / "arc" / "checkpoints" / f"entry_level_{level_index + 1}" / "checkpoint.json"
        route.checkpoint = str(checkpoint) if record.get("solved") and checkpoint.exists() else None
    route.solved = bool(record.get("solved"))
    route.won = route.solved and bool(route.steps) and route.steps[-1].get("state") == "WIN"
    route.levels_completed = level_index + int(route.solved)
    return route


def entry_grid(checkpoint: str | None) -> list[list[int]] | None:
    """The first frame of a level, from the checkpoint its routes start from."""

    if not checkpoint:
        return None
    try:
        manifest = json.loads(Path(checkpoint).read_text())
        grid = manifest["current_frame_snapshot"]["grid"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None
    return grid if isinstance(grid, list) else None


def launch_route(
    *,
    route_id: str,
    slot: int,
    game_id: str,
    level_index: int,
    attempt: int,
    checkpoint: str | None,
    config: N6Config,
    runs_root: Path,
    timeout_seconds: float,
    action_limit: int | None = None,
    memory_env: dict[str, str] | None = None,
) -> HarnessRoute:
    """Run one harness process for one level and read its trace back."""

    run_version = f"n6_{game_id}_l{level_index:02d}_a{attempt}_{route_id}"
    # The harness creates its run directory under COMATE_RUNS_ROOT and runs with
    # ``harness/`` as its working directory, so hand it this route's own
    # directory as an absolute path; ``read_route`` then looks in the same place.
    run_root = (runs_root / run_version).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    env = route_environment(
        runs_root=run_root,
        game_id=game_id,
        run_version=run_version,
        level_index=level_index,
        slot=slot,
        checkpoint=checkpoint,
        config=config,
        action_limit=action_limit,
        memory_env=memory_env,
    )
    log_path = run_root / "route.log"
    route = HarnessRoute(route_id=route_id, slot=slot, attempt=attempt, log_path=log_path)
    command = route_command(game_id, run_version)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=str(HARNESS_DIR), env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            returncode = process.wait(timeout=timeout_seconds)
            if returncode != 0:
                route.failure_kind = "process"
                route.error = f"harness exited with code {returncode}; see {log_path}"
        except subprocess.TimeoutExpired:
            # Interrupt first so the agent saves its notes and token usage, then kill.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=INTERRUPT_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            route.failure_kind = "timeout"
            route.error = f"stopped after the {timeout_seconds:.0f}s route timeout"

    run_dir, steps, route_checkpoint, notes = read_route(run_root, game_id, level_index)
    route.run_dir = run_dir
    route.steps = steps
    route.notes_payload = notes
    route.solved = any(step["level_after"] > step["level_before"] for step in steps)
    route.won = bool(steps) and steps[-1].get("state") == "WIN"
    route.levels_completed = level_index + 1 if route.solved else level_index
    if route.solved:
        route.checkpoint = route_checkpoint
        route.failure_kind = "none"
    elif route.failure_kind == "none":
        if action_limit is not None and route.action_count >= action_limit:
            route.failure_kind = "budget"
        else:
            route.failure_kind = "stall" if not steps else "search"
    return route


def launch_routes(
    *,
    game_id: str,
    level_index: int,
    attempt: int,
    checkpoint: str | None,
    config: N6Config,
    runs_root: Path,
    timeout_seconds: float,
    action_limit: int | None = None,
    memory_env: dict[str, str] | None = None,
) -> tuple[HarnessRoute, ...]:
    """Run the six routes of one round at the same time."""

    routes: dict[int, HarnessRoute] = {}
    lock = threading.Lock()

    def worker(slot: int) -> None:
        route = launch_route(
            route_id=f"route-{slot:02d}",
            slot=slot,
            game_id=game_id,
            level_index=level_index,
            attempt=attempt,
            checkpoint=checkpoint,
            config=config,
            runs_root=runs_root,
            timeout_seconds=timeout_seconds,
            action_limit=action_limit,
            memory_env=memory_env,
        )
        with lock:
            routes[slot] = route

    threads = [
        threading.Thread(target=worker, args=(slot,), daemon=True)
        for slot in range(1, config.candidate_width + 1)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return tuple(routes[slot] for slot in sorted(routes))


def _attempt(route: HarnessRoute, earlier_actions: int = 0):
    """Reduce one harness route to the public outcome the controller ranks on.

    ``earlier_actions`` are the same slot's actions in earlier rounds of the
    level, which count toward a level solved on a retry.
    """

    from ..models import RouteAttempt

    return RouteAttempt(
        slot=route.slot,
        success=route.solved,
        actions=route.action_count + earlier_actions,
        levels_completed=route.levels_completed,
        explored_actions=route.action_count,
        checkpoint=route.checkpoint,
        observations=route.changes,
        failure_kind=route.failure_kind,  # type: ignore[arg-type]
    )


def route_trajectory(
    game_id: str, level_index: int, route: HarnessRoute, initial_grid
) -> RouteTrajectory:
    """What a memory method is shown of one route: its steps, outcome and own notes."""

    grid = initial_grid
    if grid is None:
        first = next((step for step in route.steps if step.get("action") == "RESET"), None)
        grid = first.get("grid") if first else None
    return RouteTrajectory(
        game=game_id,
        level_index=level_index,
        attempt=route.attempt,
        slot=route.slot,
        solved=route.solved,
        initial_grid=grid,
        steps=tuple(route.steps),
        notes=own_notes(route.notes_payload),
        failure_kind=route.failure_kind,
    )


@dataclass(frozen=True)
class RunResult:
    """What one game run produced."""

    game_id: str
    levels_completed: int
    won: bool
    rounds: tuple[dict[str, Any], ...]
    routes: tuple[HarnessRoute, ...]
    stopped: str | None = None


class HarnessN6Runner:
    """The six-agent level-wise controller, with Arcgentica harness processes as the agents."""

    def __init__(
        self,
        *,
        game_id: str,
        config: N6Config,
        memory: MemoryMethod | None = None,
        initial_actions: int | None = 500,
        retry_actions: int | None = 1000,
        runs_root: str | Path = "runs",
        output_dir: str | None = None,
        route_timeout_seconds: float = 3600.0,
    ) -> None:
        config.validate()
        self.game_id = game_id
        self.config = config
        self.memory = memory or NoSharedMemory()
        self.initial_actions = initial_actions
        self.retry_actions = retry_actions
        self.runs_root = Path(runs_root)
        self.output_dir = Path(output_dir) if output_dir else None
        self.route_timeout_seconds = route_timeout_seconds

    def _launch(self, *, level_index, attempt, checkpoint, action_limit, memory_env):
        """Start the six routes of one round."""

        return launch_routes(
            game_id=self.game_id,
            level_index=level_index,
            attempt=attempt,
            checkpoint=checkpoint,
            config=self.config,
            runs_root=self.runs_root,
            timeout_seconds=self.route_timeout_seconds,
            action_limit=action_limit,
            memory_env=memory_env,
        )

    def run(self, *, max_levels: int | None = None, resume: bool = False) -> RunResult:
        """Play the game level by level.

        With ``resume``, the levels already recorded in ``output_dir`` are read back
        instead of played: their rounds are handed to the memory method again (which
        redoes only consolidation that had not finished), and play continues from the
        last completed level's winning checkpoint. A level that was interrupted, and so
        never recorded, is played again from its start.
        """
        from ..pipeline import choose_winner

        checkpoint: str | None = None
        played: list[dict[str, Any]] = []
        all_routes: list[HarnessRoute] = []
        levels: list[dict[str, Any]] = []
        level_index = 0
        won = False
        stopped: str | None = None
        finished = False
        if resume:
            checkpoint, level_index, won, stopped, finished = self._restore(levels, played, all_routes)

        while not finished and (max_levels is None or level_index < max_levels):
            grid = entry_grid(checkpoint)
            earlier: dict[int, int] = {}
            rounds: list[dict[str, Any]] = []
            winner: HarnessRoute | None = None
            for attempt in range(self.config.max_retries + 1):
                limit = self.initial_actions if attempt == 0 else self.retry_actions
                memory_env = self.memory.environment(level_index, attempt)
                routes = self._launch(
                    level_index=level_index,
                    attempt=attempt,
                    checkpoint=checkpoint,
                    action_limit=limit,
                    memory_env=memory_env,
                )
                if routes and all(route.failure_kind == "process" for route in routes):
                    # Every agent crashed (an unreachable endpoint, for example): that
                    # says nothing about the level, so stop instead of using a retry.
                    stopped = (
                        f"every agent on level {level_index + 1} (attempt {attempt + 1}) exited "
                        f"with an error; see {routes[0].log_path}"
                    )
                    print(f"[{self.game_id}] stopping: {stopped}", file=sys.stderr)
                    break
                best = choose_winner(tuple(_attempt(route, earlier.get(route.slot, 0)) for route in routes))
                all_routes.extend(routes)
                rounds.append(self._round_record(attempt, limit, memory_env, routes, earlier))
                played.append({"level_index": level_index, "attempt": attempt,
                               "winner": best.route_id if best else None})
                self._write_round(level_index, attempt, routes, best.route_id if best else None)
                if best is not None:
                    winner = next(route for route in routes if route.slot == best.slot)
                try:
                    self.memory.observe(
                        level_index,
                        attempt,
                        [route_trajectory(self.game_id, level_index, route, grid) for route in routes],
                    )
                except Exception as exc:  # later rounds would run without the memory they need
                    stopped = f"memory consolidation failed on level {level_index + 1}: {exc}"
                    print(f"[{self.game_id}] stopping: {stopped}", file=sys.stderr)
                    break
                if winner is not None:
                    break
                for route in routes:
                    earlier[route.slot] = earlier.get(route.slot, 0) + route.action_count

            if stopped is not None and winner is None:  # the level was not played out
                break
            if stopped is None and winner is not None and not winner.won and not winner.checkpoint:
                stopped = (
                    f"level {level_index + 1} was completed by {winner.route_id}, but its run "
                    f"({winner.run_dir}) left no checkpoint for the next level"
                )
                print(f"[{self.game_id}] stopping: {stopped}", file=sys.stderr)
            record = {
                "format": "comate.n6.level.v2",
                "game": self.game_id,
                "level_index": level_index,
                "memory_method": self.memory.name,
                "solved": winner is not None,
                "solved_on_attempt": winner.attempt if winner else None,
                "winner_slot": winner.slot if winner else None,
                "scored_actions": (
                    winner.action_count + earlier.get(winner.slot, 0) if winner else None
                ),
                "rounds": rounds,
            }
            levels.append(record)
            self._write_json(f"level_{level_index:02d}/level_summary.json", record)
            if winner is None:
                break
            level_index += 1
            if winner.won or stopped is not None:
                won = winner.won
                break
            checkpoint = winner.checkpoint

        self._write_json("game_summary.json", {
            "format": "comate.n6.game.v2",
            "game": self.game_id,
            "memory_method": self.memory.name,
            "initial_actions": self.initial_actions,
            "retry_actions": self.retry_actions,
            "max_retries": self.config.max_retries,
            "levels_completed": level_index,
            "won": won,
            "stopped": stopped,
            "levels": [
                {key: level[key] for key in
                 ("level_index", "solved", "solved_on_attempt", "winner_slot", "scored_actions")}
                for level in levels
            ],
        })
        self._write_json("memory_method.json", self.memory.state())
        return RunResult(
            game_id=self.game_id,
            levels_completed=level_index,
            won=won,
            rounds=tuple(played),
            routes=tuple(all_routes),
            stopped=stopped,
        )

    def _restore(self, levels, played, all_routes):
        """Read the recorded levels back; returns (checkpoint, next level, won, stopped, finished)."""

        if self.output_dir is None:
            raise ValueError("resuming needs the output directory of the interrupted run")
        checkpoint: str | None = None
        level_index = 0
        while (path := self.output_dir / self.game_id / f"level_{level_index:02d}" / "level_summary.json").exists():
            record = json.loads(path.read_text())
            if record.get("memory_method") != self.memory.name:
                raise ValueError(
                    f"{path} was played with --memory {record.get('memory_method')}, "
                    f"not {self.memory.name}; resume with the same method"
                )
            levels.append(record)
            grid = entry_grid(checkpoint)
            winner: HarnessRoute | None = None
            for round_record in record["rounds"]:
                attempt = int(round_record["attempt"])
                routes = tuple(load_route(r, level_index, attempt) for r in round_record["routes"])
                all_routes.extend(routes)
                solved_here = record["solved"] and record.get("solved_on_attempt") == attempt
                if solved_here:
                    winner = next(route for route in routes if route.slot == record["winner_slot"])
                played.append({"level_index": level_index, "attempt": attempt,
                               "winner": winner.route_id if solved_here and winner else None})
                try:
                    self.memory.resume(
                        level_index, attempt,
                        [route_trajectory(self.game_id, level_index, route, grid) for route in routes],
                    )
                except Exception as exc:
                    stopped = f"memory consolidation failed on level {level_index + 1}: {exc}"
                    print(f"[{self.game_id}] stopping: {stopped}", file=sys.stderr)
                    return checkpoint, level_index + int(winner is not None), False, stopped, True
            if winner is None:  # the game ended blocked at this level
                return checkpoint, level_index, False, None, True
            level_index += 1
            if winner.won:
                return winner.checkpoint, level_index, True, None, True
            if not winner.checkpoint:
                stopped = f"the recorded winner of level {level_index} left no checkpoint"
                return None, level_index, False, stopped, True
            checkpoint = winner.checkpoint
        print(f"[{self.game_id}] resuming at level {level_index + 1}", file=sys.stderr)
        return checkpoint, level_index, False, None, False

    @staticmethod
    def _round_record(attempt, limit, memory_env, routes, earlier) -> dict[str, Any]:
        return {
            "attempt": attempt,
            "action_limit": limit,
            "memory_env": dict(memory_env),
            "routes": [
                {
                    "slot": route.slot,
                    "solved": route.solved,
                    "actions": route.action_count,
                    "actions_with_earlier_rounds": route.action_count + earlier.get(route.slot, 0),
                    "failure_kind": route.failure_kind,
                    "error": route.error,
                    "run_dir": str(route.run_dir) if route.run_dir else None,
                }
                for route in routes
            ],
        }

    def _write_json(self, relative: str, payload: dict[str, Any]) -> None:
        if self.output_dir is None:
            return
        path = self.output_dir / self.game_id / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")

    def _write_round(self, level_index, attempt, routes, winner_route: str | None) -> None:
        if self.output_dir is None:
            return
        directory = self.output_dir / self.game_id / f"level_{level_index:02d}" / f"attempt_{attempt}"
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "comate.n6.trace.v2",
            "game": self.game_id,
            "level_index": level_index,
            "attempt": attempt,
            "solved": winner_route is not None,
            "winner_route": winner_route,
            "routes": [
                {
                    "route_id": route.route_id,
                    "outcome": "success" if route.solved else route.failure_kind,
                    "action_count": route.action_count,
                }
                for route in routes
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        for route in routes:
            rows = [
                json.dumps({
                    "step": index,
                    "action": step["action"],
                    "x": step.get("x"),
                    "y": step.get("y"),
                    "state": step["state"],
                    "level_before": step["level_before"],
                    "level_after": step["level_after"],
                    "completed_level": step["level_after"] > step["level_before"],
                })
                for index, step in enumerate(route.steps, start=1)
            ]
            (directory / f"{route.route_id.replace('-', '_')}.jsonl").write_text(
                "\n".join(rows) + ("\n" if rows else "")
            )
