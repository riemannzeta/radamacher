# Second pass: whose genes decide who helps?

The code in the parent folder supported two essays, [Rademacher Complexity and Models of Group Competition](https://www.symmetrybroken.com/group-selection/) and [The Causal Arrow of Altruism](https://www.symmetrybroken.com/the-causal-arrow-of-altruism/). It could not test the question they asked. This folder shows why, and holds a simulation that can.

[PREREGISTRATION.md](PREREGISTRATION.md) describes the model and gives the predictions and decision rules, written before the runs.

## Results

Each cell shows how many extra offspring a helper must add, for each one she gives up, before helping spreads.

| Who decides | 1 mate | 20 mates | 1 mate, half the daughters moved | 1 mate, all moved |
|---|---|---|---|---|
| The daughter (WORKER) | 1.03 | 1.92 | 1.98 | never spread |
| Her birth mother (QUEEN) | 0.50 | 0.50 | 0.98 | never spread |
| The queen of the nest she ends up in (HOST) | 0.51 | 0.49 | 0.25 | 0 |

- When daughters decide, lower relatedness makes helping harder to evolve.
- When a queen decides, her number of mates makes no difference.
- When help pays only if three of four daughters stay (SYNERGY), the threshold also depends on how common helping already is.
- Forcing every daughter to help for 20 seasons leaves sisters' relatedness unchanged. The number of mates is fixed, so this does not test whether helping changes mating habits.
- A model that ignores relatedness predicts as well as one that includes it where relatedness is constant, and has about 12 times its error where relatedness varies (WORKER).

Liao, Rong and Queller ([2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4370713/)) reached the first result, and the reversal in the HOST row, with a different model.

A simulation returns the consequences of its assumptions. This one shows which conclusions follow from which premises, not what happened in ants, bees or wasps.

## What the first pass measured

- `check_first_pass_abm.py`: helping could not be inherited, most runs were nearly extinct when measured, and relatedness and eusociality correlated at -0.81.
- `check_first_pass_complexity.py`: neither model beat guessing the average, and neither did either direction of the causality test.

## Run

From the repository root:

    uv sync
    cd second_pass
    uv run python run_thresholds.py

| Script | Writes | Time on 4 cores |
|---|---|---|
| `run_thresholds.py` | `results/thresholds.csv` | 2 min |
| `run_reverse.py` | `results/reverse.csv` | 5 s |
| `run_discovery.py` | `results/discovery.csv` | 90 s |
| `run_models.py` | `results/models.csv` | 10 s |
| `check_first_pass_abm.py` | prints; saved in `results/` | 2.5 min |
| `check_first_pass_complexity.py` | prints; saved in `results/` | 25 s |

## Departures from the plan

- `run_discovery.py` draws the benefit from 0 to 3 in WORKER but 0 to 1 in QUEEN, so that each range straddles its threshold. It uses 600 nests and 20 seasons, against 3,000 and 30 for the thresholds.
- HOST was added after the main results. Its prediction was written down before it was run.
- The thresholds were first run with seeds that changed between runs. They now use fixed seeds, and the rerun moved no threshold by more than 0.05.
