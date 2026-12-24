"""Score six-route runs with the paper's metrics.

    python scripts/score_runs.py out/comate                # the games under a run_n6.py --out dir
    python scripts/score_runs.py --traces examples/traces  # the paper's GPT-5.5 CoMATE run (Table 2)

A game directory written by ``run_n6.py --out`` holds ``level_XX/level_summary.json``
files; ``scored_actions`` is the action count of the agent that completed the level
(including the same agent's earlier round when the level was solved on a retry).
In ``examples/traces`` each level names its winning agent, whose recorded steps are
counted. RESET is not counted as an action, in either source.

Per level, with human baseline ``h`` and scored actions ``a``:

* RHAE = min((h / a)^2, 1.15); a game's RHAE is the mean over its levels
  weighted by level index (1, 2, ...), with unfinished levels at 0, capped at
  the weight fraction of completed levels;
* LAE = min(h / a, 1), averaged equally over levels (unfinished at 0).

Overall scores average games equally. A full-score level has a <= h; a
full-score clear is a game with RHAE 100.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ROOT / "config" / "human_baselines.json"


def load_baselines(path: Path = BASELINES) -> dict[str, list[int]]:
    payload = json.loads(path.read_text())
    return {game.lower(): [int(value) for value in levels] for game, levels in payload["levels"].items()}


def score_game(baselines: list[int], actions: list[int | None]) -> dict[str, float | int]:
    """Score one game from per-level scored actions (None for an unfinished level)."""

    count = len(baselines)
    actions = list(actions) + [None] * (count - len(actions))
    weights = list(range(1, count + 1))
    rhae_sum = lae_sum = completed_weight = 0.0
    completed = full = 0
    for h, a, w in zip(baselines, actions, weights):
        if a is None or a <= 0:
            continue
        completed += 1
        completed_weight += w
        rhae_sum += w * min((h / a) ** 2, 1.15)
        lae_sum += min(h / a, 1.0)
        full += int(a <= h)
    total_weight = sum(weights)
    rhae = min(rhae_sum / total_weight, completed_weight / total_weight)
    return {
        "rhae": 100 * rhae,
        "lae": 100 * lae_sum / count,
        "levels": count,
        "completed": completed,
        "full_score_levels": full,
        "cleared": int(completed == count),
        "full_score_clear": int(completed == count and rhae >= 1.0 - 1e-12),
    }


def summarize(games: dict[str, dict[str, float | int]]) -> dict[str, float | int]:
    n = len(games) or 1
    return {
        "games": len(games),
        "rhae": sum(g["rhae"] for g in games.values()) / n,
        "lae": sum(g["lae"] for g in games.values()) / n,
        "levels": sum(int(g["levels"]) for g in games.values()),
        "completed": sum(int(g["completed"]) for g in games.values()),
        "full_score_levels": sum(int(g["full_score_levels"]) for g in games.values()),
        "clears": sum(int(g["cleared"]) for g in games.values()),
        "full_score_clears": sum(int(g["full_score_clear"]) for g in games.values()),
    }


def read_run(game_dir: Path) -> list[int | None]:
    actions: list[int | None] = []
    for path in sorted(game_dir.glob("level_*/level_summary.json")):
        record = json.loads(path.read_text())
        actions.append(record["scored_actions"] if record.get("solved") else None)
    return actions


def read_traces(game_dir: Path) -> list[int | None]:
    """Scored actions per level of one game in ``examples/traces``: the winner's non-RESET steps."""

    actions: list[int | None] = []
    for manifest_path in sorted(game_dir.glob("level_*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        winner = manifest.get("winner_route")
        if not manifest.get("solved") or not winner:
            actions.append(None)
            continue
        route_file = manifest_path.parent / f"route_{winner.split('-')[-1]}.jsonl"
        rows = [json.loads(line) for line in route_file.read_text().splitlines() if line.strip()]
        actions.append(sum(1 for row in rows if row.get("action") != "RESET"))
    return actions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", nargs="?", help="The --out directory of one method's runs.")
    parser.add_argument("--traces", type=Path, help="Score a trace collection such as examples/traces.")
    parser.add_argument("--baselines", type=Path, default=BASELINES)
    parser.add_argument("--json", action="store_true", help="Print per-game scores as JSON.")
    args = parser.parse_args()
    baselines = load_baselines(args.baselines)
    root = args.traces or (Path(args.output_dir) if args.output_dir else None)
    if root is None:
        parser.error("give an output directory or --traces")
    reader, marker = (read_traces, "level_*/manifest.json") if args.traces else (read_run, "level_*/level_summary.json")
    games = {}
    for game_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if game_dir.name.lower() in baselines and any(game_dir.glob(marker)):
            games[game_dir.name] = score_game(baselines[game_dir.name.lower()], reader(game_dir))
    if args.json:
        print(json.dumps(games, indent=1))
    total = summarize(games)
    print(f"{total['games']} games  RHAE {total['rhae']:.1f}  LAE {total['lae']:.1f}  "
          f"levels {total['completed']}/{total['levels']} ({total['full_score_levels']})  "
          f"clears {total['clears']}/{total['games']} ({total['full_score_clears']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
