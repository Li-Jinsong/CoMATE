"""Replay the shipped winning traces against the bundled ARC-AGI-3 games.

    python examples/replay_trace.py ar25

For every level of the game the script reads the winner route from
``examples/traces/<game>/level_XX`` and steps the local environment with the
recorded actions. It prints the level reached after each replayed route, which
shows that the trace collection, the bundled environments, and the recorded
checkpoint chains all line up.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "examples" / "traces"


def action_of(name: str):
    from arcengine import GameAction

    if name == "RESET":
        return GameAction.RESET, {}
    if name.startswith("ACTION6:"):
        _, x, y = name.split(":")
        return GameAction.ACTION6, {"x": int(x), "y": int(y)}
    return GameAction[name], {}


def replay(game: str, environments_dir: str) -> int:
    from arc_agi import Arcade, OperationMode

    arcade = Arcade(operation_mode=OperationMode("offline"), environments_dir=environments_dir)
    environment = arcade.make(game)
    if environment is None:
        raise SystemExit(f"no bundled environment for {game}")
    response = environment.reset()
    completed = 0
    for level_index in range(64):
        manifest_path = TRACES / game / f"level_{level_index:02d}" / "manifest.json"
        if not manifest_path.exists():
            break
        manifest = json.loads(manifest_path.read_text())
        winner = manifest["winner_route"].replace("-", "_")
        actions = [json.loads(line)["action"] for line in
                   (manifest_path.parent / f"{winner}.jsonl").read_text().splitlines()]
        for name in actions:
            action, data = action_of(name)
            response = environment.step(action, data=data)
        completed = int(response.levels_completed)
        state = str(getattr(response.state, "value", response.state))
        print(f"level_{level_index:02d}: replayed {len(actions):4d} actions -> levels_completed={completed} state={state}")
        if completed != level_index + 1:
            print(f"  route did not finish level {level_index}")
            break
        if state == "WIN":
            print("game completed")
            break
    return completed


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    game = sys.argv[1] if len(sys.argv) > 1 else "ar25"
    environments_dir = os.getenv("ENVIRONMENTS_DIR", str(ROOT / "arc_agi_3" / "environment_files"))
    replay(game, environments_dir)


if __name__ == "__main__":
    main()
