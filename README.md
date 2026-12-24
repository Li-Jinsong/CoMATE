<div align="center">

<h1>🏆 ICLR 2027</h1>

<p align="center">
  <img src="assets/comate_logo.png" height=100>
</p>

<h1>CoMATE: Consolidating Memory Across Trajectories
<br>
for Long-Horizon Interactive Exploration</h1>

<div>
    <a href="https://li-jinsong.github.io/" target="_blank">Jinsong Li</a><sup>1,2</sup> |
    <a href="https://lightdxy.github.io/" target="_blank">Xiaoyi Dong</a><sup>2</sup> |
    <a href="https://www.dongdongchen.bid/" target="_blank">Dongdong Chen</a><sup>2</sup> |
    <a href="http://dahua.site/" target="_blank">Dahua Lin</a><sup>1</sup>
</div>
<br>
<div>
    <sup>1</sup> The Chinese University of Hong Kong<br><sup>2</sup> Microsoft
</div>
<br>

[![arXiv](https://img.shields.io/badge/arXiv-2612.38711-b31b1b.svg)](https://arxiv.org/abs/2612.38711)

</div>

---

<strong>💡 CoMATE is an evidence-grounded memory consolidation framework for parallel exploring agents. A fresh-context model checks the agents' notes against their observer-view trajectories and keeps a collective memory whose entries carry supporting evidence, epistemic status, and applicability conditions. Under the same search protocol, six GPT-5.5 agents with CoMATE raise RHAE from 55.1 to 80.1 on the 25 ARC-AGI-3 public games.</strong>

<details><summary><strong>📖 Click for the full abstract of CoMATE</strong></summary>

> As agents take on increasingly complex and demanding tasks, reliable long-horizon performance is becoming essential but remains difficult to achieve. This difficulty is evident in long-horizon interactive exploration, where ARC-AGI-3 remains very hard for frontier models in official direct-play evaluations. Parallel exploration at test time can improve performance by generating complementary experience, but shared notes alone do not establish which claims are supported, when they apply, or how conflicting accounts should be reconciled.
>
> We introduce <b>CoMATE</b>, an evidence-grounded memory consolidation framework. A fresh-context model examines agents' written memories and observer-view trajectories, producing collective entries with supporting evidence, epistemic status, and applicability conditions. Agents query this knowledge during subsequent exploration.
>
> Because results on ARC-AGI-3 depend heavily on the agent harness, we compare memory treatments under a shared parallel search protocol. Level-wise branching, checkpoint handoff, and retries are common to all conditions, so the no-consolidation baseline also retains a full parallel group at each new level. Under this protocol, CoMATE raises RHAE from 55.1 to 80.1 with six GPT-5.5 agents on the 25 public games, completing 22 games and 171 of 183 levels; nine agents reach 80.9 RHAE and 173 levels. With GPT-5.6 Sol, it raises RHAE from 87.6 to 97.0 and completes all 25 games and 183 levels. Action- and token-budget curves account for both gameplay and memory-related inference, while automated and human audits separately assess memory correctness and citation support. These results support cross-trajectory consolidation on ARC-AGI-3 and its potential for broader long-horizon interactive exploration.

</details>

<br>

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>


## 📢 News
- [2026/12/23] 🚀 Code, games, and traces are released!
- [2026/12/23] 🚀 Paper is available on arXiv!
- [2026/12/16] 🎉 CoMATE is accepted by ICLR 2027!


## 💻 Overview
<p align="center">
  <img src="assets/method.png" width="100%">
</p>

CoMATE adds memory consolidation to a level-wise search scaffold, and works in three parts:

1. <strong>Level-wise parallel exploration:</strong> At every level of an ARC-AGI-3 game, six gameplay agents explore from the same entry checkpoint and record findings and questions in their own notes. The state of an agent that completes the level is handed to the next level, which again receives six agents. The no-consolidation baseline B6 shares the same branching, handoff, and retry trigger.

2. <strong>Evidence-grounded consolidation:</strong> After each round, a separate, fresh-context instance of the gameplay model reads the agents' notes together with observer-view trajectories: visible observations, actions, and feedback, without executed code or reasoning. It checks related claims against the recorded actions, conditions, and outcomes rather than against agreement between accounts. Each entry of the resulting collective memory records a finding, its supporting evidence (references to recorded steps), its epistemic status, and the conditions under which it holds. Conflicting evidence can restrict a finding's scope or leave it unresolved.

3. <strong>Memory-guided exploration:</strong> Agents query the collective memory while they play instead of loading it in full. A stateless, read-only retriever returns the relevant historical findings, preserving conflicts and uncertainty, and fails explicitly when nothing matches. If all six agents fail a level, the same consolidation turns their attempts into guidance for one retry from the entry checkpoint.

This repository contains:

- the six-agent controller with CoMATE's memory (`--memory comate`) and the
  no-consolidation baseline B6 (`--memory none`);
- the gameplay harness the agents run in (`harness/`, built on Symbolica's Agentica SDK);
- the 25 ARC-AGI-3 public games, in the versions used in the paper;
- the action traces of the paper's GPT-5.5 CoMATE run, a scorer that reproduces Table 2
  from them, and a replay viewer.


## 📊 Main Results

| Model | Method | Retry budget | Score (RHAE / LAE) | Levels | Clears |
| --- | --- | :---: | :---: | :---: | :---: |
| GPT-5.4 | B6 | ∞* | 25.2 / 36.4 | 71/183 (51) | 4/25 (2) |
| | **CoMATE** | 1000 | **33.3 / 45.0** | **87/183 (69)** | **5/25 (4)** |
| GPT-5.5 | B6 | ∞* | 55.1 / 67.5 | 142/183 (92) | 13/25 (6) |
| | **CoMATE** | 1000 | **80.1 / 85.9** | **171/183 (132)** | **22/25 (12)** |
| GPT-5.6 Sol | B6 | ∞* | 87.6 / 88.7 | 177/183 (132) | 23/25 (14) |
| | **CoMATE** | 1000 | **97.0 / 97.7** | **183/183 (164)** | **25/25 (23)** |

All conditions use 500 initial actions per agent per level; a level all six agents fail
receives one retry, with the per-agent budget shown. ∞* marks a retry run until the agent
concedes, not an unlimited inference budget. Levels and Clears count completed levels and
cleared games; parentheses count full-score solutions (RHAE ≥ 100).

<p align="center">
  <img src="assets/efficiency.png" width="100%">
</p>

GPT-5.5 results with six agents on all 25 games: RHAE and completed levels against
environment actions (left) and against input-plus-output tokens, including all gameplay
and memory-related calls (right).


## 🔧 Setup
### Set up the repository and environment

Python 3.12 or 3.13:

```bash
git clone https://github.com/Li-Jinsong/CoMATE.git
cd CoMATE

python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps   # the exact tested versions
```

### Start an Agentica server

Only needed for running the agents; scoring and replaying the released traces work
without it. The agents and the consolidator call the model through
[agentica-server](https://github.com/symbolica-ai/agentica-server) (macOS or Linux; needs
[uv](https://github.com/astral-sh/uv)):

```bash
git clone https://github.com/symbolica-ai/agentica-server && cd agentica-server && uv sync
uv run agentica-server --inference-endpoint https://api.openai.com/v1/responses \
                       --inference-token "$OPENAI_API_KEY"          # listens on port 2345
```

The server executes the Python code that agents write. By default it does so in a
WebAssembly sandbox. If the sandbox does not work on your machine, `--sandbox-mode
no_sandbox` runs that code unsandboxed inside the server process; use it only on a
machine you control. The hosted Agentica platform (`AGENTICA_API_KEY`) works as well.

### Configure

`cp .env.example .env`, then set `S_M_BASE_URL=http://localhost:2345`
(or `AGENTICA_API_KEY`) and `ARCGENTICA_MODEL`. The paper uses `openai/gpt-5.5`; gameplay
and consolidation use `high` reasoning effort. Games run offline from
`arc_agi_3/environment_files`, so no ARC API key is needed.


## 🎈 Quick Start
### Reproduce the paper's GPT-5.5 results from the traces

```bash
python scripts/score_runs.py --traces examples/traces
# 25 games  RHAE 80.1  LAE 85.9  levels 171/183 (132)  clears 22/25 (12)

python examples/replay_trace.py ls20     # replay one game's winning agents in the bundled game
python examples/replay_viewer.py         # watch all agents of a level at http://127.0.0.1:8900
pytest
```

### Run CoMATE and the B6 baseline

```bash
python run_n6.py --game cd82 --memory comate --out out/comate     # CoMATE on one game
python run_n6.py --game cd82 --memory none   --out out/b6         # B6 on one game
scripts/run_all.sh comate out/comate                              # all 25 games, then score
python scripts/score_runs.py out/comate
```

An interrupted game continues with the same command plus `--resume`: the recorded
levels are read back from `--out` instead of played, consolidation that had not finished
is redone, and play goes on from the last completed level; a level cut off mid-way is
played again from its start. CoMATE keeps its memory in `<out>/<game>/comate_memory/`.

`run_n6.py` refuses to start when no Agentica endpoint is configured or reachable.
Useful options: `--max-levels`, `--route-timeout` (seconds per agent per level, default
3600; `run_all.sh` uses 14400), `--initial-actions`, `--retry-actions`, `--runs-root`.
`JOBS=5 scripts/run_all.sh ...` plays five games at a time.

**Cost.** Every round runs six harness processes in parallel, each with its own model
calls, and CoMATE adds consolidation calls on the same model (trajectory segments are
analysed in parallel; `COMATE_CONSOLIDATION_WORKERS`, default 8). A full 25-game run with
a frontier model is expensive. Start with one game and `--max-levels 1`.


## 📎 Citation

If you find our work helpful, please consider giving a star ⭐ and citation 📝
```bibtex
@article{li2026comate,
  title={CoMATE: Consolidating Memory Across Trajectories for Long-Horizon Interactive Exploration},
  author={Li, Jinsong and Dong, Xiaoyi and Chen, Dongdong and Lin, Dahua},
  journal={arXiv preprint arXiv:2612.38711},
  year={2026}
}
```


## 💞 Acknowledgements
The code is built upon the below repositories, we thank all the contributors for open-sourcing.
* [ARC-AGI-3-Agents](https://github.com/arcprize/ARC-AGI-3-Agents)
* [Symbolica's ARC-AGI-3-Agents (Arcgentica)](https://github.com/symbolica-ai/ARC-AGI-3-Agents)
* [agentica-server](https://github.com/symbolica-ai/agentica-server)


## 📜 License

MIT (see `LICENSE`). `harness/` is adapted from ARC Prize's and Symbolica's
ARC-AGI-3-Agents (MIT, `harness/LICENSE`); the games in `arc_agi_3/environment_files` are
by the ARC Prize Foundation (MIT, in each file). See `NOTICE`.
