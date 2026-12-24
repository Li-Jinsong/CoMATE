"""Command-line entry point: play one ARC-AGI-3 game with six harness agents per level."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from comate import N6Config
from comate.memory import METHODS, make_memory_method
from comate.memory.llm import use_local_agentica_server
from comate.runtime.harness import HarnessN6Runner


def budget(value: str | None) -> int | None:
    """An action budget from the command line: a number, or 'none' for no limit."""

    return None if value is None or value.strip().lower() == "none" else int(value)


def endpoint_reachable(url: str, timeout: float = 5.0) -> bool:
    """Whether something answers at a self-hosted Agentica endpoint."""

    import urllib.error
    import urllib.request

    try:
        urllib.request.urlopen(url, timeout=timeout)
        return True
    except urllib.error.HTTPError as exc:  # a server answered; 5xx usually means a proxy without one
        return exc.code < 500
    except (urllib.error.URLError, OSError, ValueError):
        return False


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run six CoMATE agents per level on one ARC-AGI-3 game.")
    parser.add_argument("--game", required=True, help="Game id, for example cd82.")
    parser.add_argument("--max-levels", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--out", default=None, help="Write per-level summaries and traces here.")
    parser.add_argument("--runs-root", default="runs", help="Where harness agents write their runs.")
    parser.add_argument("--route-timeout", type=float, default=3600.0,
                        help="Seconds one agent may take on one level.")
    parser.add_argument("--harness-topology", choices=["orchestrated", "direct", "consultative"], default=None)
    parser.add_argument("--memory", choices=METHODS, default="none",
                        help="Cross-agent memory: none (B6) or comate.")
    parser.add_argument("--initial-actions", default="500",
                        help="Actions per agent per level; 'none' for no limit.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from the levels recorded in --out.")
    parser.add_argument("--retry-actions", default=None,
                        help="Further actions per agent on a retry; 'none' for no limit. "
                             "Default: no limit for --memory none (B6), else 1000.")
    args = parser.parse_args()

    use_local_agentica_server()
    if not (os.getenv("S_M_BASE_URL", "").strip() or os.getenv("AGENTICA_API_KEY", "").strip()):
        sys.exit("No Agentica endpoint: set S_M_BASE_URL (a self-hosted agentica-server) "
                 "or AGENTICA_API_KEY (the hosted platform) in .env.")
    endpoint = os.getenv("S_M_BASE_URL", "").strip()
    if endpoint and not endpoint_reachable(endpoint):
        sys.exit(f"The Agentica endpoint {endpoint} does not answer; start agentica-server first.")
    recorded = bool(args.out) and (Path(args.out) / args.game / "level_00" / "level_summary.json").exists()
    if args.resume and not args.out:
        sys.exit("--resume needs the --out directory of the interrupted run.")
    if recorded and not args.resume:
        sys.exit(f"{Path(args.out) / args.game} already holds a run; add --resume to continue it "
                 "or choose another --out.")
    if args.retry_actions is None:
        args.retry_actions = "none" if args.memory == "none" else "1000"

    config = N6Config.from_env()
    if args.max_retries is not None or args.harness_topology:
        config = dataclasses.replace(
            config,
            max_retries=(args.max_retries if args.max_retries is not None else config.max_retries),
            harness_topology=(args.harness_topology or config.harness_topology),
        )
        config.validate()

    runner = HarnessN6Runner(
        game_id=args.game,
        config=config,
        memory=make_memory_method(
            args.memory, game=args.game, work_dir=args.runs_root,
            width=config.candidate_width, max_retries=config.max_retries,
            state_dir=str(Path(args.out) / args.game / "comate_memory") if args.out else None,
        ),
        initial_actions=budget(args.initial_actions),
        retry_actions=budget(args.retry_actions),
        runs_root=args.runs_root,
        output_dir=args.out,
        route_timeout_seconds=args.route_timeout,
    )
    result = runner.run(max_levels=args.max_levels, resume=args.resume)
    summary = {
        "game": result.game_id,
        "memory_method": args.memory,
        "levels_completed": result.levels_completed,
        "won": result.won,
        "stopped": result.stopped,
        "agents_started": len(result.routes),
        "rounds": list(result.rounds),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        print(f"artifacts: {Path(args.out) / result.game_id}")


if __name__ == "__main__":
    main()
