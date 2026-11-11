# wed 11 nov 2026: US to Germany on real data

requests (Dr. Daher, 11 nov meeting): reward terms (DriveSafe vs this index vs a middle, KAN direction, order of the speed), a publishable RL agent that is accurate and generalizable, tuning knobs through the reward instead of full retraining, autobahn handling (rain, queues, open speed: go with the flow; fast lane: own weights for absolute speed and waviness), csv and ray casting instead of video. deadline 9 or 10 dec. Hadi (11 nov): Lebanon later, US to Germany first.

`scripts/us_to_german.py`, `data/us_to_german.csv`, `data/us_to_german_weights.csv`. clean tables now carry lane and direction (`scripts/build_clean_tables.py`). task of `scripts/german_real.py`: first half of a track -> rule broken in the second half (headway under 0.9 s or 20% over the limit in at least half of the seconds). logistic regression fitted on NGSIM US-101 + I-80 (2,712 cars), tested on held out highD and exiD recordings; ceiling = fitted on highD training recordings.

| features | US -> highD | US -> exiD | highD -> highD |
|---|---|---|---|
| persistence | 0.903 | 0.880 | |
| reference formula, fixed weights | 0.923 | 0.874 | |
| v, a^2, gap, lane | 0.928 | 0.874 | 0.935 |
| v^2 | 0.837 | 0.803 | 0.935 |
| v^3 | 0.739 | 0.743 | 0.935 |
| v^3, |a| (KAN) | 0.745 | 0.750 | 0.935 |
| flow instead of speed | 0.743 | 0.674 | 0.933 |
| v + flow + limit | 0.750 | 0.664 | 0.939 |
| v + flow + limit + context | 0.741 | | 0.939 |

why: the US tracks are all congested (traffic under 60 km/h for every car, median 27 to 42 km/h, 99th percentile 79 km/h); highD median 109 km/h, 76% of highD cars faster than any US car. on the speed term highD sits 5 US standard deviations away (v), 13 (v^3): the curved terms extrapolate and swamp the score. the US data never shows anyone over the limit, so the limit term gets no weight there (-0.02) against 0.25 to 0.35 when fitted on highD; queue is constant in the US data, so its weight cannot be learned there.

fitted on highD (standardized coefficients, speed + flow + context): gap 1.64, speed 0.28, limit 0.26, flow 0.15, queue -0.16, fast lane -0.08, speed x fast 0.04, lane -0.02. on German data every variant reaches 0.93 to 0.94: the extra terms add at most 0.004 for this rule task.

## status

- [x] US -> Germany, formula level, real data
- [ ] same with a free flow US source (NGSIM is jam only), or SUMO US-calibrated free flow
- [ ] agent level with tunable reward knobs (weights as inputs, no retraining)
- [ ] rain on the simulated autobahn

## free flow added (11 nov, later)

US-style SUMO roads (planted highway low / medium, jam, merge, seeds 0 to 6, 7,950 cars, median 82 km/h; clean tables now carry lane) added to the US training data. US real + SUMO -> highD: v 0.933, v^2 0.923, v^3 0.911, KAN shapes 0.909, flow instead of speed 0.904, v + flow 0.929, v + flow + context 0.930 (exiD 0.879 to 0.904). with free flow the weights take the German signs (flow +0.23, limit +0.36, queue -0.33). conclusion: the jam only US data, not the terms, broke the transfer; for this rule test the speed order matters little once the speeds are covered.

## knob agent (11 nov)

`env/knob_ref.py`, `scripts/knob_agent.py`, `data/knob_agent.csv`, `data/knob_agent_*.zip`. knobs drawn per episode (wait cost 0.0005 to 0.008 log, danger 0 to 10, miss 0 to 4, speed and lane weight multipliers 0.25 to 4 log), shown in the state; PPO 2M steps, 2 seeds, trained on the US-style roads (planted seeds 0 to 6), tested on the autobahn (planted_de seeds 7 to 9, 1,545 cars) and the other roads (8,863 cars).

| setting | retrained for it | knob agent (seed 0 / 1) |
|---|---|---|
| default, autobahn | 0.808, 35.5 s | 0.787 / 0.773, 23.5 / 20.5 s |
| default, other roads | 0.797 | 0.754 / 0.749 |
| wait 0.008, autobahn | 0.748, 17.4 s | 0.755 / 0.759, 14.5 / 17.1 s |
| miss 4, autobahn | 0.808, 28.7 s | 0.779 / 0.776 |

sweeps (seed 0, autobahn): wait cost 0.0005 / 0.001 / 0.002 / 0.004 / 0.008 -> 0.812 / 0.804 / 0.787 / 0.768 / 0.755, 32.4 / 28.2 / 23.5 / 18.8 / 14.5 s. miss 0 to 4: 0.799 to 0.779 (normal correct 58.5 to 54.2%). danger 0 to 10: 0.785 to 0.790. speed weight x 0.25 to 4: 0.783 to 0.793. lane weight x 0.25 to 4: 0.796 to 0.777. only one autobahn test car reaches danger 0.5, so the danger knob cannot show there. tuned on autobahn seeds 0 to 6 (speed x 2, lane x 0.25): 0.796 / 0.788 on seeds 7 to 9 (default 0.787 / 0.773); same setting on the other roads 0.772 / 0.770 (default 0.754 / 0.749).

reading: one agent for every setting costs 2 to 3 points at the default and decides sooner at equal knob values; on the speed against accuracy curve it matches the retrained agent (wait 0.0005: 81.2% after 32 s against 80.8% after 35.5 s). the wait cost is the only strong knob.

deck: `scripts/make_us_de_figures.py`, `scripts/build_us_de_deck.py` -> `../11-11-2026/US to Germany and Reward Knobs.pptx` (8 slides).

- [x] free flow source, knob agent, deck
