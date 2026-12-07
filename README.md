# CISC 856 Assignment 2 - Monte Carlo Methods in RL

Elsayed Elmandouh - 20596379 - Reinforcement Learning - Queen's University

---

## Table of contents

- [Overview](#overview)
- [GridWorld environment](#gridworld-environment)
- [Algorithms](#algorithms)
- [Setup](#setup)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Results](#results)
- [Report](#report)
- [Author](#author)

---

## Overview

This project applies four Monte Carlo reinforcement learning methods to a 3x4 GridWorld environment. The agent starts at state 8 (bottom-left) and must navigate around a wall and past a danger cell to reach the goal at state 3 (top-right) for a +1 reward

### Algorithms implemented

| # | Algorithm | Type | Points |
|---|-----------|------|--------|
| i | On-policy MC with exploring starts | Control (on-policy) | 10 |
| ii | On-policy MC without exploring starts | Control (on-policy) | 10 |
| iii | Off-policy MC prediction (weighted IS) | Prediction (off-policy) | 10 |
| iv | Off-policy MC control (weighted IS) | Control (off-policy) | 10 |

**Code total: 40/40**

---

## GridWorld environment

```
 0   1   2   3(g)     ← goal (green, +1, terminal)
 4   5(w) 6   7(d)    ← wall (blocked), danger (red, -1, non-terminal)
 8(s) 9  10  11       ← start (bottom-left)
```

| Parameter | Value |
|-----------|-------|
| Grid size | 3x4 (12 states) |
| Actions | Up, right, left, down |
| Start | State 8 (bottom-left) |
| Wall | State 5 (bounce back) |
| Goal | State 3 (+1, terminal) |
| Danger | State 7 (-1, non-terminal) |
| Step reward | -0.1 |
| Max steps | 30 |
| Discount factor | 0.95 |

---

## Algorithms

### i. On-policy MC with exploring starts
Each episode starts at a random (state, action) pair, then follows the greedy policy. Guarantees full coverage of the state-action space from episode 1

### ii. On-policy MC without exploring starts
Always starts from state 8. Picks random actions 10% of the time, greedy 90%. True on-policy learning without exploring starts

### iii. Off-policy MC prediction
Evaluates a target policy (the greedy policy from algorithm i) using episodes collected by a uniform random behaviour policy. Uses weighted importance sampling to correct for the distribution mismatch

### iv. Off-policy MC control
Learns a greedy target policy while following a uniform random behaviour policy. The most general setup — full exploration while converging to the optimal policy

All four use **first-visit MC** for lower variance

---

## Setup

```bash
# clone repository
git clone https://github.com/elsayedelmandoh/cisc-856-assignment-2
cd cisc-856-assignment-2

# create environment
conda create -n cisc856 python=3.12 -y
conda activate cisc856

# install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# run main program (generates figures + prints q-tables)
python main.py

# or open the notebook
jupyter notebook notebooks/01-main.ipynb
```

### Generated outputs

| File | Description |
|------|-------------|
| `docs/02-results/fig01_mc_policies.png` | Learned q-value heatmaps + policy arrows for all 3 control methods |
| `docs/02-results/fig02_mc_prediction.png` | Off-policy state-value prediction v(s) |
| `docs/02-results/fig03_mc_learning_curves.png` | Episode reward curves for all methods |

---

## Project structure

```
cisc-856-assignment-2/
├── main.py                    # main execution & plotting
├── README.md
├── requirements.txt           # dependencies
├── .env                       # environment config
├── .env.example               # config template
├── .gitignore
├── src/
│   ├── config/
│   │   └── settings.py        # gridworld parameters
│   └── utils/
│       └── helpers.py         # mc algorithms + env dynamics + plotting
├── notebooks/
│   └── 01-main.ipynb          # notebook version of main.py
└── docs/
    ├── 01-assignment/          # assignment spec (pdf + md)
    ├── 02-results/             # generated figures
    └── 03-deliverables/
        └── 01-report.md        # full report
```

---

## Results

### Learned q-table (exploring starts)

| State | Up | Right | Left | Down | Best |
|-------|----|-------|------|------|------|
| 0 | 0.468 | **0.616** | 0.476 | 0.343 | Right |
| 1 | 0.607 | **0.755** | 0.486 | 0.617 | Right |
| 2 | 0.743 | **0.900** | 0.617 | 0.617 | Right |
| Goal | 0.000 | 0.000 | 0.000 | 0.000 | - |
| 4 | **0.484** | 0.352 | 0.343 | 0.187 | Up |
| 6 | **0.754** | -0.245 | 0.601 | 0.472 | Up |
| Fire | **0.900** | -0.245 | 0.608 | 0.327 | Up |
| Start | **0.356** | 0.342 | 0.165 | 0.216 | Up |
| 9 | 0.340 | **0.482** | 0.219 | 0.353 | Right |
| 10 | **0.612** | 0.346 | 0.353 | 0.458 | Up |
| 11 | -0.245 | 0.350 | **0.483** | 0.346 | Left |

The learned policy routes from start (8) → up → 4 → up → 0 → right → 1 → right → 2 → right → goal (3)

### Sample output
| State | v(s) |
|-------|------|
| 0 | 0.578 |
| 1 | 0.726 |
| 2 | 0.900 |
| Goal | 0.000 |
| 4 | 0.444 |
| 6 | 0.726 |
| Fire | 0.900 |
| Start | 0.331 |
| 9 | 0.448 |
| 10 | 0.574 |
| 11 | 0.402 |

All four algorithms converge successfully. On-policy methods converge faster (~8k episodes) while off-policy methods require ~16k episodes due to importance sampling variance

### Figures

### Learned policies

![Policy comparison - all three control methods](docs/02-results/fig01_mc_policies.png)

Figure 1 compares the q-value heatmaps and policy arrows for all three control methods. All three discover essentially the same optimal path: start (8) → up → 4 → up → 0 → right → 1 → right → 2 → right → goal (3). The off-policy control method has noisier q-values at less-visited states but the policy stays correct.

### Off-policy prediction heatmap

![State-value function from weighted IS](docs/02-results/fig02_mc_prediction.png)

Figure 2 shows the state-value function v(s) estimated by off-policy weighted importance sampling. The target policy is the greedy policy learned by algorithm i. The heatmap clearly shows higher values near the goal, with the wall cell blanked out.

### Learning curves

![Episode reward curves (window=200)](docs/02-results/fig03_mc_learning_curves.png)

Figure 3 plots total reward per episode smoothed over 200 episodes. All three methods converge to stable positive reward:
- **Exploring starts** - Converges fastest, reaching positive reward within ~500 episodes
- **Epsilon-greedy** - Slightly slower start because the 10% random actions add noise, but converges to the same level
- **Off-policy control** - Takes the longest and has the most variance (needs 2x episodes), because the uniform behaviour policy generates lots of irrelevant trajectories

See `docs/02-results/` for the generated visualizations

---

## Report

Full report at [`docs/03-deliverables/01-report.md`](docs/03-deliverables/01-report.md).

Covers methodology, results, exploration strategy breakdown, and challenges encountered.

---

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
