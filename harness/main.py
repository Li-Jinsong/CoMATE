# ruff: noqa: E402
from dotenv import load_dotenv
import os

load_dotenv(dotenv_path=".env")

import argparse
import json
import logging
import os
import signal
import sys
import threading
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Optional

import requests

from agents import AVAILABLE_AGENTS, Swarm
from agents.tracing import initialize as init_agentops
from run_layout import ensure_run_context, repo_root_from_file, run_exit_hooks, write_run_manifest

logger = logging.getLogger()

SCHEME = os.environ.get("SCHEME", "http")
HOST = os.environ.get("HOST", "localhost")
PORT = os.environ.get("PORT", 8001)

# Hide standard ports in URL
if (SCHEME == "http" and str(PORT) == "80") or (
    SCHEME == "https" and str(PORT) == "443"
):
    ROOT_URL = f"{SCHEME}://{HOST}"
else:
    ROOT_URL = f"{SCHEME}://{HOST}:{PORT}"
HEADERS = {
    "X-API-Key": os.getenv("ARC_API_KEY", ""),
    "Accept": "application/json",
}


def load_available_games() -> tuple[list[str], bool]:
    """Load available game ids for the current mode.

    Returns:
        A pair of (game_ids, offline_mode). Offline mode uses local
        environment_files and never touches the remote ARC API.
    """

    offline_mode = os.environ.get("OPERATION_MODE", "").strip().lower() == "offline"
    if offline_mode:
        logger.info("Offline mode: loading games from local environment_files")
        from arc_agi import Arcade

        # A relative path is relative to the repository root, not to this
        # directory, so resolve it before the engine reads the variable.
        environments_dir = os.environ.get("ENVIRONMENTS_DIR", "").strip()
        environments_path = Path(environments_dir) if environments_dir else Path("arc_agi_3") / "environment_files"
        if not environments_path.is_absolute():
            environments_path = repo_root_from_file(__file__) / environments_path
        os.environ["ENVIRONMENTS_DIR"] = str(environments_path.resolve())

        arcade = Arcade()
        return [env.game_id for env in arcade.get_environments()], True

    print(f"{ROOT_URL}/api/games")
    full_games = []
    try:
        with requests.Session() as session:
            session.headers.update(HEADERS)
            r = session.get(f"{ROOT_URL}/api/games", timeout=10)

        if r.status_code == 200:
            try:
                full_games = [g["game_id"] for g in r.json()]
            except (ValueError, KeyError) as e:
                logger.error(f"Failed to parse games response: {e}")
                logger.error(f"Response content: {r.text[:200]}")
        else:
            logger.error(
                f"API request failed with status {r.status_code}: {r.text[:200]}"
            )

    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to connect to API server: {e}")

    return full_games, False


def run_agent(swarm: Swarm) -> None:
    swarm.main()
    os.kill(os.getpid(), signal.SIGINT)


def cleanup(
    swarm: Swarm,
    signum: Optional[int],
    frame: Optional[FrameType],
) -> None:
    logger.info("Received SIGINT, exiting...")
    run_exit_hooks()  # save the agent's notes and token usage before the process ends
    card_id = swarm.card_id
    if card_id:
        scorecard = swarm.close_scorecard(card_id)
        if scorecard:
            logger.info("--- EXISTING SCORECARD REPORT ---")
            logger.info(json.dumps(scorecard.model_dump(), indent=2))
            swarm.cleanup(scorecard)

        # Provide web link to scorecard
        if card_id:
            scorecard_url = f"{ROOT_URL}/scorecards/{card_id}"
            logger.info(f"View your scorecard online: {scorecard_url}")

    sys.exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="ARC-AGI-3-Agents")
    parser.add_argument(
        "-a",
        "--agent",
        choices=AVAILABLE_AGENTS.keys(),
        help="Choose which agent to run.",
    )
    parser.add_argument(
        "-g",
        "--game",
        required=True,
        help="Choose a specific game_id for the agent to play.",
    )
    parser.add_argument(
        "-t",
        "--tags",
        type=str,
        help="Comma-separated list of tags for the scorecard (e.g., 'experiment,v1.0')",
        default=None,
    )
    parser.add_argument(
        "--run-version",
        required=True,
        help="Explicit experiment/version label used in run_id naming (e.g. v2 or baseline)",
    )

    args = parser.parse_args()

    log_level = logging.INFO
    if os.environ.get("DEBUG", "False") == "True":
        log_level = logging.DEBUG

    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    repo_root = repo_root_from_file(__file__)
    target_game = args.game.split(",", 1)[0].strip()
    run_ctx = ensure_run_context(repo_root, args.run_version, target_game)

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(log_level)
    stdout_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(run_ctx.arc_logs_dir / "main.log", mode="w")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stdout_handler)

    write_run_manifest(
        run_ctx,
        {
            "run_id": run_ctx.run_id,
            "run_version": run_ctx.run_version,
            "game_id": run_ctx.game_id,
            "game_prefix": run_ctx.game_prefix,
            "agent_id": run_ctx.agent_id,
            "agent": args.agent,
            "requested_game": args.game,
            "tags": args.tags,
        },
    )

    # logging.getLogger("requests").setLevel(logging.CRITICAL)
    # logging.getLogger("werkzeug").setLevel(logging.CRITICAL)

    if not args.agent:
        logger.error("An Agent must be specified")
        sys.exit(1)

    full_games, offline_mode = load_available_games()

    # For playback agents, we can derive the game from the recording filename
    if not full_games and args.agent and args.agent.endswith(".recording.jsonl"):
        from agents.recorder import Recorder

        game_prefix = Recorder.get_prefix_one(args.agent)
        full_games = [game_prefix]
        logger.info(
            f"Using game '{game_prefix}' derived from playback recording filename"
        )
    games = full_games[:]
    if args.game:
        filters = args.game.split(",")
        games = [
            gid
            for gid in full_games
            if any(gid.startswith(prefix) for prefix in filters)
        ]

    logger.info(f"Game list: {games}")

    if not games:
        if full_games:
            logger.error(
                f"The specified game '{args.game}' does not exist or is not available with your API key. Please try a different game."
            )
        else:
            if offline_mode:
                logger.error(
                    "No local environments available. Check ARC-AGI-3-Agents/environment_files or run scripts/download_games.py."
                )
            else:
                logger.error(
                    "No games available to play. Check API connection or recording file."
                )
        sys.exit(1)

    if len(games) != 1:
        logger.error(
            f"Normalized layout requires exactly one target game, but matched {len(games)} games: {games}"
        )
        sys.exit(1)

    # Start with Empty tags, "agent" and agent name will be added by the Swarm later
    tags: list[str] = []

    # Append user-provided tags if any
    if args.tags:
        user_tags = [tag.strip() for tag in args.tags.split(",")]
        tags.extend(user_tags)

    # Initialize AgentOps client
    init_agentops(api_key=os.getenv("AGENTOPS_API_KEY"), log_level=log_level)

    swarm = Swarm(
        args.agent,
        ROOT_URL,
        games,
        tags=tags,  # Pass tags as keyword argument
    )
    agent_thread = threading.Thread(target=partial(run_agent, swarm))
    agent_thread.daemon = True  # die when the main thread dies
    agent_thread.start()

    signal.signal(signal.SIGINT, partial(cleanup, swarm))  # handler for Ctrl+C

    try:
        # Wait for the agent thread to complete
        while agent_thread.is_alive():
            agent_thread.join(timeout=5)  # Check every 5 second
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received in main thread")
        cleanup(swarm, signal.SIGINT, None)
    except Exception as e:
        logger.error(f"Unexpected error in main thread: {e}")
        cleanup(swarm, None, None)


if __name__ == "__main__":
    os.environ["TESTING"] = "False"
    main()
