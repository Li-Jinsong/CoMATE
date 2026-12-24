"""Watch the shipped traces (examples/traces) in a browser.

    python examples/replay_viewer.py [--port 8900] [--host 127.0.0.1]

Then open http://127.0.0.1:8900. Pick a game and a level: every agent of that level is shown
side by side, one panel per agent in the trace. Each agent's recorded actions are replayed
against the bundled ARC-AGI-3 game, starting from the level's entry state (the winners of
the earlier levels are replayed first), and the buttons step all agents together. The page
draws the frames itself; it needs no build step and no network access.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "examples" / "traces"
PALETTE = [
    "#ffffff", "#cccccc", "#999999", "#666666", "#333333", "#000000", "#e53aa3", "#ff7bcc",
    "#f93c31", "#1e93ff", "#88d8f1", "#ffdc00", "#ff851b", "#921231", "#4fcc30", "#a356d6",
]
HEX = "0123456789abcdef"
CACHED_REPLAYS = 36


def action_of(name: str):
    from arcengine import GameAction

    if name == "RESET":
        return GameAction.RESET, {}
    if name.startswith("ACTION6:"):
        _, x, y = name.split(":")
        return GameAction.ACTION6, {"x": int(x), "y": int(y)}
    return GameAction[name], {}


def as_grid(response) -> list[list[int]]:
    return [[int(value) for value in row] for row in response.frame[0]]


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def level_dir(game: str, level_index: int) -> Path:
    directory = (TRACES / game / f"level_{level_index:02d}").resolve()
    if TRACES.resolve() not in directory.parents or not (directory / "manifest.json").exists():
        raise LookupError(f"no recorded level {level_index} for {game!r}")
    return directory


class Replayer:
    """Replays recorded agents in the bundled games and keeps recent replays in memory."""

    def __init__(self, environments_dir: str) -> None:
        self.environments_dir = environments_dir
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._locks: dict[tuple, threading.Lock] = {}
        self._guard = threading.Lock()

    @staticmethod
    def games() -> list[dict]:
        games = []
        for directory in sorted(p for p in TRACES.iterdir() if p.is_dir()):
            levels = sorted(int(p.name.split("_")[1]) for p in directory.glob("level_*"))
            games.append({"game": directory.name, "levels": levels})
        return games

    @staticmethod
    def level(game: str, level_index: int) -> dict:
        directory = level_dir(game, level_index)
        manifest = json.loads((directory / "manifest.json").read_text())
        memory_path = directory / "memory.json"
        agents = []
        for index, route in enumerate(manifest["routes"]):
            rows = read_rows(directory / f"{route['route_id'].replace('-', '_')}.jsonl")
            agents.append({
                "index": index,
                "route_id": route["route_id"],
                "outcome": route["outcome"],
                "action_count": route["action_count"],
                "actions": [row["action"] for row in rows],
                "completed": [bool(row.get("completed_level")) for row in rows],
                "states": [row.get("state", "") for row in rows],
            })
        return {
            "game": game,
            "level_index": level_index,
            "solved": manifest.get("solved"),
            "winner_route": manifest.get("winner_route"),
            "agents": agents,
            "memory": json.loads(memory_path.read_text()) if memory_path.exists() else None,
        }

    @staticmethod
    def winner_actions(game: str, level_index: int) -> list[str]:
        directory = level_dir(game, level_index)
        winner = json.loads((directory / "manifest.json").read_text()).get("winner_route")
        if not winner:
            return []
        return [row["action"] for row in read_rows(directory / f"{winner.replace('-', '_')}.jsonl")]

    def replay(self, game: str, level_index: int, agent_index: int) -> dict:
        """The agent's frames: the entry frame in full, then the cells each action changed."""

        key = (game, level_index, agent_index)
        with self._guard:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:  # one replay per agent, however many requests arrive at once
            with self._guard:
                if key in self._cache:
                    return self._cache[key]
            result = self._replay(game, level_index, agent_index)
            with self._guard:
                self._cache[key] = result
                while len(self._cache) > CACHED_REPLAYS:
                    self._cache.popitem(last=False)
            return result

    def _replay(self, game: str, level_index: int, agent_index: int) -> dict:
        from arc_agi import Arcade, OperationMode

        directory = level_dir(game, level_index)
        manifest = json.loads((directory / "manifest.json").read_text())
        route = manifest["routes"][agent_index]
        actions = [row["action"] for row in read_rows(directory / f"{route['route_id'].replace('-', '_')}.jsonl")]
        environment = Arcade(operation_mode=OperationMode("offline"),
                             environments_dir=self.environments_dir).make(game)
        if environment is None:
            raise LookupError(f"no bundled game {game!r}")
        response = environment.reset()
        for earlier in range(level_index):  # reach this level's entry state
            for name in self.winner_actions(game, earlier):
                action, data = action_of(name)
                response = environment.step(action, data=data)
        previous = as_grid(response)
        entry = ["".join(HEX[v % 16] for v in row) for row in previous]
        steps = []
        for name in actions:
            action, data = action_of(name)
            grid = as_grid(environment.step(action, data=data))
            if len(grid) != len(previous) or len(grid[0]) != len(previous[0]):
                steps.append({"full": ["".join(HEX[v % 16] for v in row) for row in grid]})
            else:
                changed = []
                for y, (old_row, new_row) in enumerate(zip(previous, grid)):
                    for x, (old, new) in enumerate(zip(old_row, new_row)):
                        if old != new:
                            changed += [x, y, new]
                steps.append(changed)
            previous = grid
        return {"entry": entry, "steps": steps}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CoMATE trace replay</title>
<style>
:root { color-scheme: dark; --bg: #14141a; --panel: #1c1c24; --line: #2e2e3a; --dim: #9a9aa8; --accent: #e53aa3; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: #e8e8ef; font: 13.5px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line); padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; }
h1 { font-size: 15px; margin: 0 8px 0 0; }
select, button { background: var(--panel); color: inherit; border: 1px solid var(--line); border-radius: 6px; padding: 5px 9px; font: inherit; cursor: pointer; }
button:hover, select:hover { border-color: #4a4a5c; }
button:disabled { opacity: .4; cursor: default; }
.group { display: flex; gap: 6px; align-items: center; }
#slider { width: 260px; }
#counter { color: var(--dim); min-width: 120px; font-variant-numeric: tabular-nums; }
.hint { color: var(--dim); font-size: 12px; }
main { padding: 14px 16px 40px; }
#status { color: var(--dim); margin: 0 0 10px; }
#agents { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 12px; }
.agent { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 8px; }
.agent.winner { border-color: #c9a227; }
.agent .head { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 6px; }
.agent .head b { font-size: 13.5px; }
.badge { font-size: 11.5px; padding: 1px 7px; border-radius: 10px; background: #2a2a36; color: var(--dim); white-space: nowrap; }
.badge.success { background: #1f3b26; color: #7fd18b; }
.badge.failed { background: #3b1f22; color: #e08a8a; }
.badge.stopped { background: #3a321c; color: #e2c26d; }
.frame { position: relative; }
canvas { width: 100%; aspect-ratio: 1; image-rendering: pixelated; display: block; border-radius: 4px; background: #000; }
.ended { position: absolute; inset: 0; background: rgba(20,20,26,.55); display: none; align-items: flex-start; justify-content: flex-end; padding: 6px; border-radius: 4px; }
.ended span { background: #2a2a36; color: var(--dim); font-size: 11.5px; padding: 2px 7px; border-radius: 10px; }
.agent .foot { margin-top: 6px; color: var(--dim); font-variant-numeric: tabular-nums; min-height: 1.45em; }
.agent .foot .done { color: #7fd18b; font-weight: 600; }
details { margin-top: 22px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; }
summary { cursor: pointer; color: var(--dim); }
.card { border-left: 2px solid var(--line); padding: 4px 0 4px 10px; margin: 8px 0; }
.tag { color: var(--dim); font-size: 11.5px; }
.limits { color: var(--dim); font-size: 12px; margin-top: 2px; }
</style></head><body>
<header>
  <h1>CoMATE trace replay</h1>
  <div class="group"><select id="game"></select><select id="level"></select></div>
  <div class="group">
    <button id="first" title="first step (Home)">&#x23EE;</button>
    <button id="prev" title="previous step (&larr;, shift: 10)">&#x25C0; prev</button>
    <button id="play" title="play / pause (space)">&#x25B6; play</button>
    <button id="next" title="next step (&rarr;, shift: 10)">next &#x25B6;</button>
    <button id="last" title="last step (End)">&#x23ED;</button>
    <select id="speed" title="playback speed"><option value="400">slow</option><option value="150" selected>normal</option><option value="40">fast</option></select>
  </div>
  <div class="group"><input id="slider" type="range" min="0" max="0" value="0"><span id="counter"></span></div>
  <span class="hint">magenta outline: cells changed by the last action</span>
</header>
<main>
  <div id="status"></div>
  <div id="agents"></div>
  <details id="memory-panel"><summary id="memory-summary"></summary><div id="memory"></div></details>
</main>
<script>
var PALETTE = __PALETTE__;
var SCALE = 4;
var state = { games: [], game: null, level: null, data: null, frames: [], step: 0, max: 0, timer: null, token: 0 };
function el(id) { return document.getElementById(id); }
function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }
function getJSON(url) { return fetch(url).then(function (r) { return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || r.status); return d; }); }); }

function decode(replay) {
  var h = replay.entry.length, w = replay.entry[0].length, frames = [];
  var grid = new Uint8Array(w * h);
  replay.entry.forEach(function (row, y) { for (var x = 0; x < w; x++) grid[y * w + x] = parseInt(row[x], 16); });
  frames.push({ w: w, h: h, cells: grid });
  replay.steps.forEach(function (step) {
    var next;
    if (step.full) {
      var fh = step.full.length, fw = step.full[0].length; next = new Uint8Array(fw * fh);
      step.full.forEach(function (row, y) { for (var x = 0; x < fw; x++) next[y * fw + x] = parseInt(row[x], 16); });
      frames.push({ w: fw, h: fh, cells: next, full: true }); return;
    }
    var prev = frames[frames.length - 1];
    next = new Uint8Array(prev.cells);
    for (var i = 0; i < step.length; i += 3) next[step[i + 1] * prev.w + step[i]] = step[i + 2];
    frames.push({ w: prev.w, h: prev.h, cells: next, changed: step });
  });
  return frames;
}

function draw(canvas, frame) {
  canvas.width = frame.w * SCALE; canvas.height = frame.h * SCALE;
  var ctx = canvas.getContext('2d');
  for (var y = 0; y < frame.h; y++) for (var x = 0; x < frame.w; x++) {
    ctx.fillStyle = PALETTE[frame.cells[y * frame.w + x]];
    ctx.fillRect(x * SCALE, y * SCALE, SCALE, SCALE);
  }
  if (frame.changed && frame.changed.length) {
    ctx.strokeStyle = '#ff00ff'; ctx.lineWidth = 1;
    for (var i = 0; i < frame.changed.length; i += 3)
      ctx.strokeRect(frame.changed[i] * SCALE + .5, frame.changed[i + 1] * SCALE + .5, SCALE - 1, SCALE - 1);
  }
}

function buildPanels() {
  var host = el('agents'); host.innerHTML = '';
  state.data.agents.forEach(function (agent, i) {
    var winner = state.data.winner_route === agent.route_id;
    var div = document.createElement('div');
    div.className = 'agent' + (winner ? ' winner' : '');
    div.innerHTML = '<div class="head"><b>agent ' + (i + 1) + (winner ? ' &#9733;' : '') + '</b>' +
      '<span><span class="badge ' + esc(agent.outcome) + '">' + esc(agent.outcome) + '</span> ' +
      '<span class="badge">' + agent.actions.length + ' steps</span></span></div>' +
      '<div class="frame"><canvas id="c' + i + '"></canvas><div class="ended" id="e' + i + '"><span>stopped</span></div></div>' +
      '<div class="foot" id="f' + i + '">loading&hellip;</div>';
    host.appendChild(div);
  });
}

function paint() {
  var s = state.step;
  state.data.agents.forEach(function (agent, i) {
    var frames = state.frames[i], foot = el('f' + i);
    if (!frames) return;
    var k = Math.min(s, frames.length - 1);
    draw(el('c' + i), k === s ? frames[k] : { w: frames[k].w, h: frames[k].h, cells: frames[k].cells });
    el('e' + i).style.display = s > frames.length - 1 ? 'flex' : 'none';
    if (k === 0) { foot.innerHTML = 'entry frame'; return; }
    var text = 'step ' + k + ' &middot; ' + esc(agent.actions[k - 1]);
    if (agent.completed[k - 1]) text += ' &middot; <span class="done">level completed</span>';
    else if (agent.states[k - 1] && agent.states[k - 1] !== 'NOT_FINISHED') text += ' &middot; ' + esc(agent.states[k - 1]);
    foot.innerHTML = text;
  });
  el('slider').value = s;
  el('counter').textContent = 'step ' + s + ' / ' + state.max;
  el('first').disabled = el('prev').disabled = s === 0;
  el('next').disabled = el('last').disabled = s >= state.max;
}

function go(s) { state.step = Math.max(0, Math.min(state.max, s)); paint(); if (state.step >= state.max) stop(); }
function stop() { if (state.timer) clearInterval(state.timer); state.timer = null; el('play').innerHTML = '&#x25B6; play'; }
function play() {
  if (state.timer) return stop();
  if (state.step >= state.max) go(0);
  el('play').innerHTML = '&#x23F8; pause';
  state.timer = setInterval(function () { go(state.step + 1); }, +el('speed').value);
}

function renderMemory() {
  var mem = state.data.memory, panel = el('memory-panel');
  panel.style.display = mem && mem.cards && mem.cards.length ? '' : 'none';
  if (!mem || !mem.cards) return;
  el('memory-summary').textContent = 'Consolidation notes after this level (' + mem.cards.length + ', reference only)';
  el('memory').innerHTML = mem.cards.map(function (c) {
    return '<div class="card"><div class="tag">' + esc(c.kind) + ' &middot; ' + esc(c.state) +
      ((c.observed_levels || []).length ? ' &middot; levels ' + esc(c.observed_levels.join(', ')) : '') + '</div><div>' +
      esc(c.statement) + '</div>' + (c.limits || []).map(function (l) { return '<div class="limits">' + esc(l) + '</div>'; }).join('') + '</div>';
  }).join('');
}

function loadLevel(level) {
  stop();
  var token = ++state.token;
  state.level = level; state.step = 0; state.frames = []; state.max = 0;
  el('status').textContent = 'loading ' + state.game + ' level ' + level + '\\u2026';
  getJSON('/api/level/' + state.game + '/' + level).then(function (data) {
    if (token !== state.token) return;
    state.data = data;
    state.max = Math.max.apply(null, data.agents.map(function (a) { return a.actions.length; }).concat([0]));
    el('slider').max = state.max;
    el('status').textContent = state.game + ' \\u00b7 level ' + level + ' \\u00b7 ' + data.agents.length + ' agents' +
      (data.winner_route ? ' \\u00b7 \\u2605 winner: agent ' + (data.agents.findIndex(function (a) { return a.route_id === data.winner_route; }) + 1) : ' \\u00b7 not completed');
    buildPanels(); renderMemory(); paint();
    data.agents.forEach(function (agent, i) {
      getJSON('/api/replay/' + state.game + '/' + level + '/' + i).then(function (replay) {
        if (token !== state.token) return;
        state.frames[i] = decode(replay); paint();
      }).catch(function (err) { el('f' + i).textContent = 'replay failed: ' + err.message; });
    });
  }).catch(function (err) { el('status').textContent = 'could not load the level: ' + err.message; });
}

function selectGame(game) {
  state.game = game;
  var entry = state.games.filter(function (g) { return g.game === game; })[0];
  el('level').innerHTML = entry.levels.map(function (l) { return '<option value="' + l + '">level ' + l + '</option>'; }).join('');
  loadLevel(entry.levels[0]);
}

el('game').onchange = function () { selectGame(this.value); };
el('level').onchange = function () { loadLevel(+this.value); };
el('first').onclick = function () { go(0); };
el('prev').onclick = function () { go(state.step - 1); };
el('next').onclick = function () { go(state.step + 1); };
el('last').onclick = function () { go(state.max); };
el('play').onclick = play;
el('speed').onchange = function () { if (state.timer) { stop(); play(); } };
el('slider').oninput = function () { go(+this.value); };
document.addEventListener('keydown', function (e) {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  var n = e.shiftKey ? 10 : 1;
  if (e.key === 'ArrowRight') { go(state.step + n); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { go(state.step - n); e.preventDefault(); }
  else if (e.key === ' ') { play(); e.preventDefault(); }
  else if (e.key === 'Home') go(0);
  else if (e.key === 'End') go(state.max);
});
getJSON('/api/index').then(function (games) {
  state.games = games;
  el('game').innerHTML = games.map(function (g) { return '<option>' + esc(g.game) + '</option>'; }).join('');
  selectGame(games[0].game);
});
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    replayer: Replayer

    def log_message(self, *args: object) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: object, status: int = 200) -> None:
        self._send(status, json.dumps(payload, separators=(",", ":")).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        try:
            if not parts:
                return self._send(200, PAGE.replace("__PALETTE__", json.dumps(PALETTE)).encode(),
                                  "text/html; charset=utf-8")
            if parts == ["api", "index"]:
                return self._json(self.replayer.games())
            if parts[:2] == ["api", "level"] and len(parts) == 4:
                return self._json(self.replayer.level(parts[2], int(parts[3])))
            if parts[:2] == ["api", "replay"] and len(parts) == 5:
                return self._json(self.replayer.replay(parts[2], int(parts[3]), int(parts[4])))
        except (LookupError, ValueError, IndexError) as exc:
            return self._json({"error": str(exc)}, 404)
        except Exception as exc:  # keep the page usable when one replay fails
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        return self._send(404, b"not found", "text/plain")


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the shipped CoMATE traces in a browser.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8900)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for name in ("arc_agi", "arcengine"):  # the game engine logs its bookkeeping at INFO
        logging.getLogger(name).setLevel(logging.WARNING)
    Handler.replayer = Replayer(os.getenv("ENVIRONMENTS_DIR", str(ROOT / "arc_agi_3" / "environment_files")))
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"CoMATE trace replay: open http://{args.host}:{args.port} (ctrl-c to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
