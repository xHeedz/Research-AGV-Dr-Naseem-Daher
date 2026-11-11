# sun 8 nov 2026: DriveSafe against this index

requests (Dr. Daher, meeting): look into DriveSafe (the UAH app that recorded UAH-DriveSet), how it computes aggressiveness (formulation, parameters), compare against this index, learn from it and improve on it; equations with context; fewer side branches; revisit the weights and reward (non-convex, multi objective); parameters; generalization US to Germany; lessons learned; honest tests should drop accuracy, and the drop must be explained.

## 1. DriveSafe's rules, recovered from its own files

the ITSC 2016 and IV 2014 papers could not be downloaded (TLS error on the robesafe hosts); the reader tool only displays outputs. the rules below are recovered from the 40 trips (`scripts/drivesafe_compare.py`, `data/drivesafe_rules.json`), so they are estimates.

events (EVENTS_INERTIAL type / level, matched to RAW_ACCELEROMETERS, filtered axis peak within 1 s):

| event | axis | low | medium | high |
|---|---|---|---|---|
| braking (type 1) | longitudinal, negative | from about 0.11 g | about 0.19 g | about 0.44 g |
| acceleration (type 3) | longitudinal, positive | about 0.1 g | about 0.12 g | none recorded |
| turning (type 2) | lateral | about 0.12 g | about 0.21 g | none recorded |

sub-scores from events per km (least squares over 40 trips): acceleration 100 - 42 low - 159 medium (R^2 0.96); braking 100 - 45 low - 191 medium - 823 high (0.98); turning 100 - 73 low - 313 medium (0.998). a medium event costs about 4 low ones, a high braking about 18.

aggressive ratio = almost linear in the 7 sub-scores (R^2 0.96); weight share (|coef| x std): overspeeding 0.44, car following 0.44, acceleration 0.04, braking, turning, weaving, drifting 0.02 each. overspeeding best matched by the share of time more than 15% over the limit (r = -0.91 at trip level), car following by the share of time under 0.5 s headway (r = -0.97).

DriveSafe's aggressiveness is mostly speeding and very close following, with event thresholds, not continuous averages.

## 2. head to head (normal vs aggressive, drowsy left out; 1,986 windows of 60 s ending every 10 s, 28 trips)

| method | AUC 60 s windows | AUC trips |
|---|---|---|
| DriveSafe aggressive ratio | 0.992 | 1.000 |
| DriveSafe total score | 0.977 | |
| reference formula | 0.888 | 0.995 |
| extended formula | 0.909 | 0.984 |
| fitted, leave one driver out: DriveSafe sub-scores | 0.988 | |
| fitted, leave one driver out: this index's 8 terms | 0.917 | |
| fitted, leave one driver out: DriveSafe + new signals | 0.989 | |

per driver (DriveSafe / reference / extended): D1 1.00 / 0.73 / 0.89, D6 0.97 / 0.83 / 0.85.

## 3. why DriveSafe wins on windows: memory

- DriveSafe's "last minute" scores are mostly a property of the trip: share of window variance between trips 0.93 (aggressive ratio), 0.91 (overspeeding); correlation of the score with itself 5 min later 0.91. reference formula: 0.59 and 0.45.
- the share of time more than 15% over the limit computed from the same OSM and GPS files reaches only 0.65 on these windows, while DriveSafe's overspeeding sub-score reaches 0.98 (r = 0.59 between them): the window score carries the trip's history.
- the UAH labels are per trip, so a score with memory of the trip fits them.

memory added to this index (exponentially weighted mean of the terms up to the window end, `data/drivesafe_memory.csv`):

| memory | reference | extended |
|---|---|---|
| last 60 s | 0.888 | 0.909 |
| 2 min | 0.937 | 0.948 |
| 5 min | 0.949 | 0.958 |
| 10 min | 0.951 | 0.959 |
| whole trip so far | 0.951 | 0.960 |

memory closes about two thirds of the gap. left: DriveSafe 0.992 vs 0.960. in the first 2 min of a trip DriveSafe still reaches 0.951 against 0.785 for the reference formula, so memory is not the whole story: the threshold design (event counts, close following under 0.5 s) separates better than continuous means. DriveSafe was built and probably tuned by the dataset's authors on these drives.

## 4. weights, parameters, thresholds, other countries (9 nov)

`scripts/daher_nov9.py`, `data/nov9_*.csv`, `data/nov9_summary.json`. 10 s windows; UAH aggressive vs normal; SUMO planted sample of 4,000 fit cars (seeds 0 to 6) and 3,000 test cars (seeds 7 to 9).

weights (1,771 sets, 0.05 grid): no set best on both data sets. best for UAH 0.10 / 0.80 / 0.05 / 0.05 (UAH 0.865, SUMO 0.700); best for SUMO 0.30 / 0.20 / 0.40 / 0.10 (0.811 / 0.818); reference 0.25 / 0.35 / 0.30 / 0.10 on the Pareto front (0.833 / 0.815). 4 grid local maxima of the criterion, 40 sets within 0.01 of the best: non convex, multi objective, grid search instead of gradients.

sensitivity (reference weights fixed, each constant x 0.5 to 1.5): only the speed scale (UAH AUC 0.833 -> 0.717 at 75 km/h) and the cut off (balanced accuracy 0.758 -> 0.57 at 0.75x, 0.69 at 1.25x) matter; gap, headway, lane, accel scales move AUC by about 0.02.

thresholds (6 terms, 0.1 grid, same criterion): reference terms UAH LODO 0.793, SUMO A vs N 0.855; + h05 and o15: 0.851, 0.858 (weights 0.2 / 0.3 / 0.3 / 0.1 / 0 / 0.1; h05 gets 0, the gap term already carries it).

other countries, same formula and cut off 27.5, share of windows flagged: UAH normal 27%, UAH aggressive 79%, NGSIM US-101 11%, I-80 4%, Lankershim 5%, highD 25%, exiD 18%, rounD 1%, pNEUMA Athens 5%. the share follows the road's median speed.

reward (SUMO test, `data/fsm_vs_joint.csv`): plain vs risk reward, balanced accuracy 0.795 vs 0.797, seconds 35.1 vs 31.4, dangerous drivers flagged after 22.3 vs 19.3 s.

deck: `scripts/make_nov9_figures.py`, `scripts/build_nov9_deck.py` -> `../9-11-2026/DriveSafe vs Our Index.pptx` (10 slides), `../9-11-2026/Speaker Notes.pdf`. Lebanon plan on slide 9 (record, relative terms, local percentile cut offs, Beirut SUMO network, rule test).

## 5. the rest of DriveSafe's formulas (9 nov)

fitted on the 40 trips (SEMANTIC_FINAL against EVENTS_LIST_LANE_CHANGES, PROC_LANE_DETECTION, sub-scores):

| output | formula | fit |
|---|---|---|
| weaving | 100 x max(0, 1 - 2 n_slow / n_all); n_slow = lane changes marked +-2 (mean 2.0 s, against 0.8 s for +-1) | exact on 38 of 40 trips |
| drifting | about 91 - 117 x share of time more than 30% of the half lane width off centre (about 0.5 m in a 3.5 m lane); equals 10 x Lanex (line 6) | R^2 0.91 |
| overspeeding | about 95 - 1.7 x % of time more than 15% over the limit | R^2 0.83 |
| car following | about 100 - 2.9 x % of time under 0.5 s headway | R^2 0.95 |
| total | mean of the 7 sub-scores | exact on 39 of 40 |
| aggressive ratio | about 1.02 - 0.0048 S_speed - 0.0044 S_follow | R^2 0.95 |
| drowsy ratio | about 0.91 - 0.0036 S_weave - 0.0055 S_drift | R^2 0.98 |
| normal ratio | 1 - drowsy - aggressive | exact on 38 of 40 |

## 6. correction: the README swaps the SEMANTIC_ONLINE columns (9 nov)

the README calls columns 4 to 14 the "last minute" (WINDOW) scores and 16 to 26 the "since the route start" scores. the data says the opposite: the last row of columns 4 to 14 equals SEMANTIC_FINAL on all 40 trips (mean difference 0.00), columns 16 to 26 differ by 12.1 on average. around a single low brake (D1 normal motorway, 14.6 s) columns 16 to 26 drop to 0 and return to 100 exactly 60 s later; columns 4 to 14 drop and recover slowly with the distance driven.

so sections 2 and 3 compared DriveSafe's trip so far score with this index's 60 s window. the "memory" is DriveSafe's cumulative score: every event since the start stays in the count, divided by the km driven since the start (braking so far = 100 - 45 low / km so far - 191 medium / km so far - ...), so an early event fades only as distance grows.

recomputed on the same 1,986 windows (`data/drivesafe_windows_fixed.csv`):

| score | AUC 60 s windows | same score 5 min later (r) | first 2 min |
|---|---|---|---|
| DriveSafe trip so far (used before) | 0.992 | 0.91 | 0.951 |
| DriveSafe real last minute | 0.942 | 0.56 | 0.932 |
| reference formula, 60 s | 0.888 | 0.45 | 0.785 |
| extended formula, 60 s | 0.909 | | |
| reference + 5 min memory | 0.949 | | |
| reference + whole trip memory | 0.951 (DriveSafe trip so far 0.992) | | |

fair comparisons: last minute against last minute, DriveSafe 0.942 against 0.888 / 0.909; trip so far against trip so far, 0.992 against 0.951 / 0.960. the deck (slides 4, 5, 10) still uses the swapped numbers.

## status

- [x] DriveSafe rules recovered, head to head, memory test
- [x] thresholded terms inside the formula (o15 helps real drivers, h05 adds nothing)
- [x] weights: multi objective, non convex; sensitivity to parameters
- [x] reward dissected
- [x] US to Germany, Lebanon plan
- [x] lessons learned; 10 slide deck
- [ ] implement memory + o15 + KAN shapes in the reference formula, rerun the DriveSafe comparison
- [ ] cut offs as percentiles per road and traffic
- [ ] event level labels from EVENTS_INERTIAL
