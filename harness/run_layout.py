from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import logging
from typing import Any, Callable


RUN_ID_ENV = "COMATE_RUN_ID"
RUN_VERSION_ENV = "COMATE_RUN_VERSION"
RUN_DIR_ENV = "COMATE_RUN_DIR"
RUNS_ROOT_ENV = "COMATE_RUNS_ROOT"
CHECKPOINTS_DIR_ENV = "COMATE_CHECKPOINTS_DIR"
AGENT_ID_ENV = "COMATE_AGENT_ID"
GAME_ID_ENV = "COMATE_GAME_ID"


@dataclass(frozen=True)
class RunContext:
    run_id: str
    run_version: str
    game_id: str
    game_prefix: str
    run_dir: Path
    agent_id: str
    arc_root: Path
    server_root: Path
    arc_logs_dir: Path
    arc_recordings_dir: Path
    arc_visualizer_dir: Path
    arc_actions_dir: Path
    arc_images_dir: Path
    arc_checkpoints_dir: Path
    server_logs_dir: Path
    server_payloads_dir: Path
    server_sandbox_dir: Path
    manifest_file: Path
    agent_meta_file: Path


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def repo_root_from_file(file_path: str) -> Path:
    return Path(file_path).resolve().parent.parent


def default_runs_root(repo_root: Path) -> Path:
    return Path(os.environ.get(RUNS_ROOT_ENV, repo_root / "runs"))


def normalize_game_id(game_id: str) -> str:
    raw = game_id.strip()
    if not raw:
        return "unknown"
    return raw.split(",", 1)[0].split("-", 1)[0]


def game_slug(game_id: str) -> str:
    raw = game_id.strip()
    if not raw:
        return "unknown"
    candidate = raw.split(",", 1)[0]
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in candidate)


def _build_run_context(
    *,
    run_id: str,
    version: str,
    game_id: str,
    run_dir: Path,
    agent_id: str | None = None,
) -> RunContext:
    game_prefix = normalize_game_id(game_id)
    effective_agent_id = agent_id or game_prefix
    arc_root = run_dir / "arc"
    server_root = run_dir / "server"
    arc_logs_dir = arc_root / "logs"
    arc_recordings_dir = arc_root / "recordings"
    arc_visualizer_dir = arc_root / "visualizer"
    arc_actions_dir = arc_root / "actions"
    arc_images_dir = arc_root / "images"
    arc_checkpoints_dir = arc_root / "checkpoints"
    server_logs_dir = server_root / "logs"
    server_payloads_dir = server_root / "payloads"
    server_sandbox_dir = server_root / "sandbox"
    return RunContext(
        run_id=run_id,
        run_version=version,
        game_id=game_id,
        game_prefix=game_prefix,
        run_dir=run_dir,
        agent_id=effective_agent_id,
        arc_root=arc_root,
        server_root=server_root,
        arc_logs_dir=arc_logs_dir,
        arc_recordings_dir=arc_recordings_dir,
        arc_visualizer_dir=arc_visualizer_dir,
        arc_actions_dir=arc_actions_dir,
        arc_images_dir=arc_images_dir,
        arc_checkpoints_dir=arc_checkpoints_dir,
        server_logs_dir=server_logs_dir,
        server_payloads_dir=server_payloads_dir,
        server_sandbox_dir=server_sandbox_dir,
        manifest_file=run_dir / "manifest.json",
        agent_meta_file=run_dir / "meta.json",
    )


def _materialize_run_dirs(run: RunContext, *, allow_existing: bool) -> None:
    for path in [
        run.run_dir,
        run.arc_root,
        run.server_root,
        run.arc_logs_dir,
        run.arc_recordings_dir,
        run.arc_visualizer_dir,
        run.arc_actions_dir,
        run.arc_images_dir,
        run.arc_checkpoints_dir,
        run.server_logs_dir,
        run.server_payloads_dir,
        run.server_sandbox_dir,
    ]:
        path.mkdir(parents=True, exist_ok=allow_existing or path != run.run_dir)


def _export_run_env(run: RunContext, *, repo_root: Path | None = None) -> None:
    os.environ[RUN_ID_ENV] = run.run_id
    os.environ[RUN_VERSION_ENV] = run.run_version
    os.environ[RUN_DIR_ENV] = str(run.run_dir)
    os.environ[AGENT_ID_ENV] = run.agent_id
    os.environ[GAME_ID_ENV] = run.game_id
    os.environ[RUNS_ROOT_ENV] = str(default_runs_root(repo_root) if repo_root is not None else run.run_dir.parent)
    os.environ[CHECKPOINTS_DIR_ENV] = str(run.arc_checkpoints_dir)
    os.environ["RECORDINGS_DIR"] = str(run.arc_recordings_dir)
    os.environ["COMATE_ACTIONS_DIR"] = str(run.arc_actions_dir)
    os.environ["COMATE_VISUALIZER_DIR"] = str(run.arc_visualizer_dir)
    os.environ["COMATE_MEMORY_LOG_DIR"] = str(run.arc_logs_dir)
    os.environ["COMATE_IMAGES_DIR"] = str(run.arc_images_dir)
    os.environ["COMATE_CHECKPOINTS_DIR"] = str(run.arc_checkpoints_dir)
    os.environ["COMATE_SERVER_LOG_DIR"] = str(run.server_logs_dir)
    os.environ["COMATE_SERVER_PAYLOAD_DIR"] = str(run.server_payloads_dir)
    os.environ["SANDBOX_LOG_PATH"] = str(run.server_sandbox_dir / "{uid}.log")


def has_run_context() -> bool:
    return all(env in os.environ for env in (RUN_ID_ENV, RUN_VERSION_ENV, RUN_DIR_ENV))


def create_run_context(repo_root: Path, version: str, game_id: str) -> RunContext:
    normalized_game_id = game_id.strip() or "unknown"
    run_id = f"{utc_stamp()}_{version}_{game_slug(normalized_game_id)}"
    run_dir = default_runs_root(repo_root) / run_id
    run = _build_run_context(
        run_id=run_id,
        version=version,
        game_id=normalized_game_id,
        run_dir=run_dir,
    )
    _materialize_run_dirs(run, allow_existing=False)
    _export_run_env(run, repo_root=repo_root)
    return run


def get_run_context() -> RunContext:
    run_id = os.environ[RUN_ID_ENV]
    version = os.environ[RUN_VERSION_ENV]
    run_dir = Path(os.environ[RUN_DIR_ENV])
    game_id = os.environ.get(GAME_ID_ENV, os.environ.get(AGENT_ID_ENV, normalize_game_id(run_id)))
    agent_id = os.environ.get(AGENT_ID_ENV, normalize_game_id(game_id))
    run = _build_run_context(
        run_id=run_id,
        version=version,
        game_id=game_id,
        run_dir=run_dir,
        agent_id=agent_id,
    )
    _materialize_run_dirs(run, allow_existing=True)
    _export_run_env(run)
    return run


def ensure_run_context(repo_root: Path, version: str, game_id: str) -> RunContext:
    if has_run_context():
        return get_run_context()
    return create_run_context(repo_root, version, game_id)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def write_run_manifest(run: RunContext, payload: dict[str, Any]) -> None:
    write_json(run.manifest_file, payload)


def write_agent_meta(run: RunContext, payload: dict[str, Any]) -> None:
    write_json(run.agent_meta_file, payload)


_EXIT_HOOKS: list[Callable[[], None]] = []


def register_exit_hook(hook: Callable[[], None]) -> None:
    """Run ``hook`` when the process is interrupted (the controller's timeout sends SIGINT)."""

    _EXIT_HOOKS.append(hook)


def run_exit_hooks() -> None:
    while _EXIT_HOOKS:
        hook = _EXIT_HOOKS.pop()
        try:
            hook()
        except Exception:
            logging.getLogger(__name__).exception("exit hook failed")
