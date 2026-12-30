# Reproduction guide

## 1. Installation

Python 3.9 with the versions in `requirements.txt`. SUMO is installed with them.

```
python3.9 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pytest
```

## 2. Data

1. Place the recordings in `data/recordings/` as described in [datasets.md](datasets.md).
2. Simulate the drivers of known type. This takes several hours: `python scripts/simulate_drivers.py`
3. Bring everything into the common form: `python scripts/build_clean_tables.py`
4. Add the scores that DriveSafe recorded: `python scripts/drivesafe_windows.py`

A source that is missing is skipped. All tables made here stay in `data/`, which is never published.

## 3. Results

Each script prints its results and writes them to `results/`.

| Paper | Script | Result tables | Data |
|---|---|---|---|
| Figures 1 and 2 | `figures.py` | `figures/overview.pdf`, `figures/terms.pdf` | none |
| Section IV.A, metres or seconds | `closeness_term.py` | `closeness_mix.csv`, `closeness_uah.csv`, `closeness_density.csv` | UAH, simulation |
| Section IV.A, every constant | `index_constants.py` | `index_constants.csv`, `index_constants_nested.csv` | UAH |
| Section IV.A, example of driver D2 | `example_trips.py` | `example_trips.csv` | UAH |
| Section IV.B, learned curves | `learned_curves.py` | `learned_curves_auc.csv`, `learned_curves_shapes.csv`, `figures/learned_curves.pdf` | UAH, simulation |
| Section IV.B, shapes and weights, Table I | `index_shapes_and_weights.py` | `index_shapes.csv`, `index_weights_table.csv`, `index_weights.csv`, `index_weights_without_driver.csv` | UAH, simulation, highD |
| Section V, limits taken from DriveSafe | `drivesafe_windows.py` | `drivesafe_limits.csv` | UAH |
| Section V, Table II; signed acceleration and unknown terms of Section IV.A | `compare_with_drivesafe.py` | `uah_methods.csv`, `uah_differences.csv`, `uah_variants.csv`, `uah_acceleration.csv` | UAH |
| Section VI.A | `unchanged_models.py` | `unchanged_models.csv`, `unchanged_models_cues.csv` | UAH, simulation, highD |
| Sections VI.B to VI.D | `transfer_model.py` | `transfer_levels.csv`, `transfer_labelled_drivers.csv`, `transfer_real_drivers.csv` | simulation, UAH |
| Table III | `complete_model/inputs.py` | list of the 22 inputs | none |
| Tables IV and V | `evaluate_complete_model.py` | `complete_model.csv`, `complete_model_gains.csv`, `complete_model_intervals.csv` | all |
| Section VI.E, fitted weights | `fitted_weights.py` | `complete_model_weights.csv` | all |
| Section VI.E, boosted trees; Section VI.F | `car_reports.py` | `boosted_trees.csv`, `reports.csv`, `report_example.csv` | simulation, highD, exiD, inD, rounD, Delhi and Noida |
| Section VI.G, earlier version with 19 inputs | `evaluate_complete_model.py` | `complete_model.csv` | simulation, NGSIM |
| Section VI.G, row Braunschweig of Table V | `unseen_intersection.py` | `unseen_intersection.csv` | simulation, inD, Braunschweig |
| Section VII, computing time | `computing_time.py` | printed | none |

Table IV joins some rows by their plain mean: the seven US roads, US 101 and I 80 where one number is given, highD and exiD, Lankershim and Athens.

`python scripts/reproduce.py` runs all of them again in `results_check/` and compares every table with the stored one.

## 4. The agent

The stored agents in `models/agents/` produced the results of the paper. `python scripts/train_agents.py` trains them again and replaces them. The numbers may then differ slightly.

## 5. How the data are divided

| Data | Used for fitting and choices | Used for the results |
|---|---|---|
| UAH DriveSet | the five other drivers | the driver left out |
| Simulation, Sections VI.B to VI.D | seeds 0 to 6 | seeds 15 to 19 |
| Simulation, Tables IV and V | seeds 0 to 4 for the fit, 5 and 6 for choices | seeds 40 to 44 |
| highD, exiD, inD, rounD | half of the recordings | the other half |
| pNEUMA | drones 1 to 9 | drone 10 |
| Delhi and Noida | DEL_4, NDA_1 | DEL_5, NDA_2 |
| US 101 and I 80 | the first 5 and 15 minutes | 40 and 30 later minutes, other vehicles |
| Braunschweig | half of the quarters of an hour | the other half |

The test halves of the real recordings were scored several times during the development, so results on them may be optimistic. Afterwards the inputs were limited to the present and the past seconds, all models and agents were fitted again without any other change, and every place was scored once more. Braunschweig had been scored once before this correction. Only the simulated seeds 40 to 44 were unseen when the final version was fixed.

## 6. Random numbers

Simulations, resampling and training use fixed seeds. The intervals come from 2,000 resamples of whole trips (UAH), of cars (Table IV), of whole recordings (inD and rounD) or of quarters of an hour (Braunschweig).

## 7. Unpublished tables

Tables with one row per car, window or trip of a recording are not published, because the licences do not allow it. `scripts/check_unpublished_data.py` looks for them in the files and in the history, and GitHub runs it with every change.
