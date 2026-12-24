# reproducing the results

## 1. software

- Python 3.9.6, macOS on Apple silicon. exact package versions in `requirements.txt` (everything installed: `requirements-full.txt`)
- `python3.9 -m venv .venv && .venv/bin/pip install -r requirements.txt`. SUMO 1.27.1 comes with it, no separate installation
- other platforms: not tested. sums of floating point numbers can differ in the last digits there, simulations and trained agents can differ more

## 2. recordings

the recordings are licensed and are not part of the repository. each user requests or downloads them and places them next to the repository folder, with these names:

| folder | content | source |
|---|---|---|
| `28:9:2026/UAH-DRIVESET-v1/` | UAH-DriveSet, folders D1 to D6 | robesafe.uah.es/personal/eduardo.romera/uah-driveset |
| `28:9:2026/ngsim_*.csv` | NGSIM US-101, I-80, Lankershim, Peachtree | data.transportation.gov |
| `28:9:2026/pneuma/` | pNEUMA, 24 Oct 2018, 08:30, 10 drones | open-traffic.epfl.ch |
| `12-10-2026/` | highD, exiD, inD, rounD, uniD | levelxdata.com (application) |
| `22-12-2026/india_drone_iitd/` | Delhi and Noida drones | doi 10.5281/zenodo.17745347 |

## 3. tables

```
.venv/bin/python scripts/build_clean_tables.py        # recordings -> data/clean/
.venv/bin/python scripts/planted_drivers.py           # simulated drivers, seeds 0 to 9 (then --first-seed 10 --out sumo_planted_fresh)
.venv/bin/python -m pytest -q                         # all tests, those that need a recording are skipped without it
.venv/bin/python scripts/reproduce.py --sim           # every headline table and four simulations against the stored results
```

`reproduce.py` works on a copy of `data/`, removes each output before its script runs, and compares the new file with the stored one. result of the last run: `docs/reproduce_result.csv`.

## 4. order of the scripts behind the UAH results

`build_clean_tables.py` -> `drivesafe_compare.py` -> `drivesafe_windows_fixed.py` -> `ai_opt_*.py`, `signal_study.py` -> `extended_index.py`, `acceleration_study.py`, `constants_audit.py`, `ai_opt_robust.py`, `paper_numbers.py`, `report_numbers.py`, `decision_time.py` -> `ppo_ai_opt.py` (`--reuse` tests the stored agents, without it all 72 are trained again, about 30 minutes) -> `agent_comparison.py`, `local_cutoffs.py` (where every cut off comes from and how many local drivers place it), `simulation_checks.py` (why simulated roads give up to 99%), `ai_opt_states.py` (the states AI_opt shows beside its unchanged label), `paper_figures.py`

## 5. what is random and how it is fixed

- simulations: seed in the SUMO command line, one per run
- trip resampling for the intervals: `default_rng(0)`
- agents: seed of PPO, one CPU thread per training. `ppo_after.py` trained again from zero gives the same label at the same second for all 346 UAH pieces
- starting points: `decision_time.py`, `ppo_ai_opt.py` and `agent_comparison.py` start every 10 s of each trip (2,031 starts). one start per minute gives 346, and the result after 30 s then moves between 84.6 and 88.1% with the second at which the minute begins
- logistic regressions: convex, no random start

## 6. what is not in the repository

tables with one row per car, window, trip or episode of a licensed recording are not published, because the licences do not allow it. the scripts write them again from the recordings. `reproduce.py` reports such an output as `missing` in a fresh copy of the repository: there is no stored file to compare with. every summary table is stored.

raw simulation logs are also left out because of their size. they come back identically from their seeds.

`scripts/check_unpublished_data.py` looks for these tables by name in the tracked files and in the history, and GitHub runs it on every push and pull request and once a day over all branches (`.github/workflows/checks.yml`). it reports, it cannot refuse a push: run it before pushing from an older copy. a table saved under a new name is not recognised, so a new table of this kind needs a line in `.gitignore`.
