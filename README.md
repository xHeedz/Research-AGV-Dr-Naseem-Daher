# An Explainable Driver Aggressiveness Index Adapted across Roads and Countries

Code of the paper by Hadi Shmaissani and Dr. Naseem Daher, Department of Electrical and Computer Engineering, American University of Beirut.

The project scores how aggressively a person drives, from signals that a camera or a drone can measure. The score stays a sum that can be read term by term:

```
AI = 100 (0.35 v² + 0.15 a + 0.40 g² + 0.10 l)
```

| Term | Signal | Reaches 1 at |
|---|---|---|
| v | speed | 150 km/h |
| a | magnitude of the acceleration | 5 m/s² |
| g² | closeness to the vehicle ahead, half in metres and half in seconds | contact (0 from 50 m or 3 s on) |
| l | offset from the lane centre | 1.5 m |

A term that was not measured is left out and the other weights are rescaled.

## Models

| Model | Purpose | Code |
|---|---|---|
| Index | the formula above | `model/final_index.py` |
| Optimised index | the four terms, a memory and four cues, for one known place | `model/ai_opt.py` |
| Transfer model | seven inputs measured against the local traffic | `model/transfer.py` |
| Complete model | 22 inputs measured against the local traffic | `complete_model/` |
| Agent | reads the complete model and decides when enough has been seen (PPO) | `complete_model/agent.py` |

Every input uses only the present and the past seconds. No model or agent sees a later moment, and `tests/test_past_only.py` checks this for every loader and every input.

## Main results

Balanced accuracy (BA) is the mean of the shares of aggressive and of other drivers that are labelled correctly. Always giving the same answer yields 50%. The meaning of "aggressive" depends on the ground truth, which is stated for every result.

**Six real drivers of the UAH DriveSet, each one unseen. Ground truth: the instruction given to the driver.**

| Method | BA (%) |
|---|---|
| Index | 82.4 |
| Optimised index | 90.2 |
| DriveSafe application, last minute | 89.0 |

**The two final models.** The time is the mean time a driver is watched before the label.

| Place | Ground truth | Complete model | Agent |
|---|---|---|---|
| Eleven simulated roads, new drivers | planted driver type | 96.0% after 89 s | 94.1% after 21 s |
| UAH drivers | instruction given to the driver | 87.2% after 112 s | 86.4% after 31 s |
| Motorways (highD) | rule broken later | 92.2% after 7.1 s | 91.9% after 6.5 s |
| Motorway ramps (exiD) | rule broken later | 88.7% after 7.6 s | 88.5% after 7.3 s |
| Intersections (inD) | rule broken later | 85.9% after 6.3 s | 84.0% after 6.1 s |
| Roundabouts (rounD) | rule broken later | 81.9% after 7.2 s | 82.5% after 7.1 s |
| Delhi and Noida | rule broken later | 81.6% after 8.3 s | 81.9% after 7.3 s |
| US 101 and I 80, later minutes | rule broken later | 81.4% after 36 s | 77.2% after 22 s |
| Intersection in Braunschweig, not used for any choice | rule broken later | 85.7% after 8.1 s | 84.8% after 7.7 s |

*Rule broken later*: a car is judged on the first half of its track. The answer is whether, for at least half of the second half, its headway is below 0.9 s or its speed at least 20% above the limit. This is an observable violation and not a label of the driver. A simple limit on the probability of the complete model is about as accurate as the agent.

The test halves of inD and rounD hold only 31 and 33 cars that break the rule, so these two rows are uncertain: the 95% intervals of the complete model are 76% to 93% and 74% to 87%.

## Reproducing the results

The repository holds the code, the trained agents and all summary tables. The recordings are not included, because their licences do not allow it. [docs/datasets.md](docs/datasets.md) links every dataset. Some of them require an access request.

```
python3.9 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pytest                                 # tests on small invented data, about one minute
python scripts/figures.py              # Figures 1 and 2, no data needed
```

[docs/reproduce.md](docs/reproduce.md) names the script and the result table behind every table, figure and number of the paper. Training the agent again may give slightly different numbers. The agents used in the paper are therefore stored in `models/agents/`.

## Folders

| Folder | Content |
|---|---|
| `datasets/` | loaders of the recordings and the cleaning rules |
| `model/` | the index, the optimised index, the transfer model and the measures |
| `complete_model/` | the complete model and the agent |
| `scripts/` | one script for every step and every result |
| `models/agents/` | trained agents: `all` for every road, `D1` to `D6` without that UAH driver, three random seeds each |
| `results/` | summary tables and figures |
| `tests/` | tests with values worked out by hand |
| `docs/` | datasets, reproduction guide and the course report of fall 2026 |

The course report in `docs/reports/` describes an earlier version of the project. Its code is kept in the branch `final-report-and-sumo-data`.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The licence covers the code only:

- The datasets keep the licences of their providers ([docs/datasets.md](docs/datasets.md)).
- The tables and figures in `results/`, the trained agents in `models/agents/` and the report in `docs/reports/` were made with these datasets. They are not covered by the MIT licence and are provided for non commercial research, under the terms of the datasets.
