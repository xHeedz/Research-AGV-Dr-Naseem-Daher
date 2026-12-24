# sun 1 nov 2026: the six next steps of the 26 oct deck

requests (Hadi, 1 nov): run the six next steps of the progress presentation and add them to the deck (`../26-10-2026/Progress Presentation.pptx`, slides "next steps, done"); Hadi picks what to present. also: opening video and vocabulary slides.

## 0. deck additions

- opening video `scripts/make_motivation_video.py` -> `../26-10-2026/motivation_video.mp4` (83 s, 1280 x 720, 15 fps): "normal or aggressive?", three UAH windows (audit ids 10, 02, 17), live speed and gap, countdown, dataset label vs index. frames via AVFoundation (`scripts/video/frames.swift`, `encode.swift`, compiled with swiftc; no ffmpeg on the laptop).
- vocabulary slides (3 x 8 terms) and an appendix glossary (18 terms), plain definitions; simple speaker notes `scripts/speaker_notes_long.py`, printable `../26-10-2026/Speaker Notes.pdf`.

## 1. smoothing on a second dataset

`scripts/smooth_labels.py --data planted` (probability fitted leave one seed out), `data/smoothing_summary_planted.csv`.

| method | UAH accuracy | SUMO accuracy |
|---|---|---|
| hard cut off 27.5 | 0.755 | 0.874 |
| probability >= 0.5 | 0.786 | 0.878 |
| borderline band 25 to 30 (decided only) | 0.811 (76% decided) | 0.911 (88% decided) |
| hysteresis, 2 windows | 0.769 | 0.870 |

P(aggressive) = 0.5 at 30.3 on UAH, 26.9 on SUMO: the cut off fits the simulator, too low for real drivers. on SUMO, hysteresis leaves 8.5% of the false alarms aggressive but also drops caught aggressive windows (73.5% vs 100%).

## 2. formula with the KAN shapes

`scripts/kan_shapes_formula.py`, `data/kan_shapes_formula.csv`, `data/kan_shapes_weights.json`. window means as the KAN saw them; weights refitted per variant (0.05 grid, same criterion as the reference fit).

| variant | weights (v, a, g, lane) | UAH LODO | SUMO A vs N | SUMO N vs C |
|---|---|---|---|---|
| reference (v linear, a squared) | 0.25 / 0.35 / 0.30 / 0.10 | 0.841 | 0.858 | 0.787 |
| accel straight | 0.30 / 0.25 / 0.35 / 0.10 | 0.855 | 0.859 | 0.779 |
| speed cubed | 0.35 / 0.20 / 0.35 / 0.10 | 0.861 | 0.878 | 0.774 |
| both (KAN shapes) | 0.40 / 0.10 / 0.40 / 0.10 | 0.865 | 0.878 | 0.772 |

decision for Dr. Daher (it reverses the "speed linear, accel squared" change of 20 oct).

## 3. RAG context in the agent state

`scripts/rag_agent.py`, new state input `ctx_pct` (`env/labeling_ref.py` CONTEXT_FEATURES): rank of the driver's score so far among normal training drivers of the same context after the same number of seconds. context = SUMO scenario (road type and density) | traffic state (median traffic speed / limit: congested < 0.6, dense < 0.85, free). 16 contexts, every test driver has a reference. PPO, extended state, risk reward, 3 seeds, test seeds 7 to 9: without 0.793 +- 0.004 (highway 0.809, urban 0.820, weather 0.702), with ctx_pct 0.788 +- 0.007 (0.800 / 0.822 / 0.712). no gain: the state already carries road type one hot and speed vs limit and traffic.

## 4. German transfer, three seeds; highD rules one at a time

`scripts/german_seeds.py`, `data/german_seeds.csv`, `data/german_highd_rules.csv`. autobahn test, 3 seeds: A 0.729 +- 0.002, B 0.807 +- 0.001, C 0.738 +- 0.002, D 0.708 +- 0.016 (seed 0 reproduces 26 oct). highD, one rule at a time, extended formula without the rule's own term: tailgating (24.8% of 80,420 windows) 0.804 (reference 0.600), speeding (1.6% of 61,428) 0.686 (reference 0.324); IDM single 0.938 / 0.843.

## 5. DriveDNA

still gated (manual approval on Hugging Face, HenryYHW/DriveDNA); no token on the laptop (`.venv/bin/hf` points to the old repo path). nothing run.

## 6. intervention from the components (SUMO what-if, no ego)

`scripts/intervention_sumo.py`, `data/intervention_sumo*.csv`, `data/intervention_flags.csv`. every second, reference score of the last 10 s per car; flagged at 27.5; largest component picks the action for 10 s (accel: max accel 1.5 m/s2; prox: tau 1.26 s; speed: speedFactor 1.0). highway and merge, medium demand, seeds 0 to 2, off vs on.

flags (off): aggressive 97% (highway) / 98% (merge) of cars, normal 29%, conservative 2% / 1%. dominant part: speed on the highway, proximity on the merge.

| run | TTC < 3 s share | hard brakes / car h | mean speed |
|---|---|---|---|
| highway off | 0.34% | 20.4 | 101 km/h |
| highway all actions | 0.68% | 22.2 | 88 km/h |
| highway no slow-down | 0.75% | 27.2 | 94 km/h |
| merge off | 1.53% | 18.9 | 53 km/h |
| merge all actions | 1.93% | 21.6 | 57 km/h |
| merge no slow-down | 1.39% | 23.1 | 67 km/h |

sudden parameter switches make the damped car (and its followers) brake; the merge flows faster without the slow-down. next: ramp the parameters over several seconds, smaller steps.

## 7. continuous drivers, Gaussian output (no cut-offs)

request (Hadi, 1 nov, from a discussion with a friend): replace wait / three labels by a mean and a variance, drop the cut-offs; rework inverse RL. choices: continuous SUMO truth, IRL with a band per driver, deck of 12 slides + backup.

`scripts/continuous_drivers.py`: every car draws z ~ U(0, 1); tau, accel, decel, speedFactor, sigma, lcAssertive piecewise linear through conservative (0) / normal (0.5) / aggressive (1), set through TraCI at departure; highway, merge, urban, weather (medium demand), 10 seeds; 18,840 cars, `data/clean/continuous.csv.gz` (columns z, true_*).

`env/gaussian_ref.py` (tests `tests/test_gaussian.py`): action (mu, sigma), sigma 0.02 to 0.5 on a log scale; reward each second = Gaussian log likelihood of z, floored at -10, / 10 (proper scoring rule). `scripts/gaussian_agent.py`, `data/gaussian_agent.csv`, `data/gaussian_traces.csv.gz`; train seeds 0 to 6 (13,090 cars), test 7 to 9 (5,605), PPO gamma 0, 1M steps, 2 seeds:

| after 60 s | Spearman mu vs z | MAE | mean sigma | in 90% band |
|---|---|---|---|---|
| PPO Gaussian | 0.881 | 0.092 | 0.098 | 0.877 |
| direct (NLL network, same state) | 0.892 | 0.083 | 0.116 | 0.928 |
| formula + calibration | 0.684 | 0.176 | 0.204 | 0.875 |

after 5 s: PPO 0.792, formula 0.347. RL and the direct fit are equal: the gain is the Gaussian output and the state, not RL. PPO slightly overconfident (88% in the 90% band).

## 8. inverse RL with a band per driver

`scripts/irl_continuous.py`, `data/irl_continuous_cars.csv`, `data/irl_continuous_summary.csv`. 17,989 cars with >= 30 decisions (median 95, of which 70 while following). MAP theta with an isotropic prior (strength 2) around the training population fit; mu = least squares map theta -> z (training cars).

- test: Spearman mu vs z 0.705, MAE 0.167; desired headway vs true tau 0.476; desired speed vs true speed factor 0.494.
- Laplace band (inverse Hessian): sigma about 1.29 for every car, 100% coverage, independent of the number of decisions: about 100 decisions (mostly keep speed) do not pin theta down; the progress and progress^2 weights are nearly collinear. a ridge map (alpha chosen on training seed 6) gave sigma 0.31 for everyone (coverage 98%, Spearman 0.634); an empirical Bayes prior (between driver spread) over shrank (Spearman 0.332). kept as diagnostics (`--prior-mode eb`).
- calibrated band: spread of training residuals among cars with a similar number of informative decisions (quartiles): coverage 0.902; sigma 0.252 / 0.210 / 0.185 / 0.180 and Spearman 0.536 / 0.697 / 0.698 / 0.742 from fewest to most informative decisions.

## 9. deck

12 presented slides + 22 backup (`PRESENTED`, `BACKUP` in `scripts/build_long_deck.py`): title, video, 8 words, pipeline, audit, cut-off problem, KAN shapes formula, agent ceiling, Gaussian output, inverse RL with band, German seeds, next steps. figures `scripts/make_gaussian_figures.py`. notes matched by slide function (`fn` in `scripts/speaker_notes_long.py`); printable notes in deck order.

## status

- [x] smoothing on SUMO
- [x] KAN shapes in the closed form formula
- [x] RAG context percentile in the agent state
- [x] German transfer with 3 seeds, highD rules one at a time
- [ ] DriveDNA (access)
- [x] intervention what-if (worse with sudden switches)
- [ ] Dr. Daher: adopt the KAN shapes? smoothing band in the agents?
- [ ] gradual intervention
- [x] continuous SUMO drivers, Gaussian agent, IRL with a band
- [ ] Gaussian agent on real drivers (continuous truth: DriveSafe, rule violations)
- [ ] IRL reward as input to the Gaussian agent

## 10. real German data (2 nov)

`scripts/german_real.py`, `data/german_real.csv`, `data/german_real_data.csv`. no driver labels in highD, exiD, inD, rounD, uniD, so a prediction: first half of a track as input (median 6 to 8 s), truth = share of second half seconds with a rule broken (headway under 0.9 s or 20% over the limit), violator from 0.5. every third recording held out; PPO Gaussian, 1M steps, 2 seeds. the 80.7% of section 4 is on the simulated autobahn, not on these datasets.

| AUC for violators | highD | exiD | inD | rounD | uniD |
|---|---|---|---|---|---|
| persistence (first half share) | 0.908 | 0.878 | 0.866 | 0.729 | 0.882 |
| reference formula | 0.923 | 0.869 | 0.939 | 0.795 | 0.958 |
| agent, simulator only | 0.892 | 0.854 | 0.884 | 0.791 | 0.953 |
| agent, all German | 0.908 | 0.817 | 0.743 | 0.547 | 0.645 |
| agent, this dataset | 0.916 | 0.820 | 0.500 | 0.499 | 0.597 |
| test cars (violators) | 9,575 (1,617) | 9,799 (1,320) | 993 (17) | 3,717 (88) | 445 (5) |

simulator only holds up; no agent beats the best baseline on any dataset (both baselines see the rule in the first half through the gap); training on rare violators collapses to a constant in the urban sets; inD and uniD too few violators to trust. rule breaking is a stand in, not aggressiveness.

deck: Hadi's `../26-10-2026/Progress Presentation FINALIZED EDITED.key` exported and polished by `scripts/polish_final_deck.py` -> `Progress Presentation FINALIZED POLISHED.pptx` (23 slides), `Speaker Notes FINALIZED.pdf`.
