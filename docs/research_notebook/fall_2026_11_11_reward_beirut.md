# wed 11 nov 2026: reward explained, US to Germany to a simulated Beirut

requests (Hadi, 11 nov): explain the existing reward (new reward runs next week), generalization US to Germany to Lebanon in detail with a simulated Beirut; about 5 slides.

## 1. reward (existing runs only)

per second watched: -0.002 (1 + 5 d_t), d_t = max[(1 - TTC/4 s)^2, (1 - headway/1 s)^2]; label: +1 right, -1 wrong; missed aggressive: -(1 + 2 max d_t); no label after 60 s: -1.

| change | accuracy | decision time | source |
|---|---|---|---|
| wait cost 0.001 / 0.002 / 0.005 | 77.3 / 77.6 / 77.9% | 8.6 / 9.1 / 5.5 s | UAH LODO, earlier index (`data/labeling_rl_summary_wait*.csv`) |
| growing wait +0.0001 per s | 71.0 -> 69.3% | 29.0 -> 30.0 s | SUMO (`data/ablation_state_reward.csv`) |
| ordinal wrong cost | 71.0 -> 69.9% | 29.0 -> 30.4 s | SUMO |
| missed aggressive -2 | aggressive 65 -> 69%, normal 90 -> 79% | 9.1 -> 17.1 s | UAH, earlier index |
| wait 5 s action | 71.0 -> 72.2% | 29.0 -> 32.7 s | SUMO |
| risk reward | 79.5 -> 79.7% | 35.1 -> 31.4 s; dangerous flagged 22.3 -> 19.3 s | SUMO (`data/fsm_vs_joint.csv`) |

## 2. simulated Beirut

`scripts/planted_drivers.py` scenario beirut (4 x 4 grid of 150 m blocks, 2 lanes, 50 km/h, no traffic lights, 2,400 veh/h, mix 10 / 45 / 45, minGap 1.5 m, lcSigma 0.5, lcAssertive x 1.5, lcCooperative 0.5, sigma + 0.1; types unchanged), 10 seeds, about 4,500 cars, `data/sumo_planted_lb/`, clean `data/clean/planted_lb.csv.gz`. evaluation `scripts/beirut_transfer.py`, `data/beirut_transfer.csv`, `data/beirut_cutoffs.csv`; test seeds 7 to 9 (1,048 cars with at least 30 s).

formula AUC aggressive vs normal (reference / extended): US-style SUMO 0.858 / 0.889, autobahn 0.855 / 0.839, Beirut 0.852 / 0.917; normal vs conservative Beirut 0.733 / 0.673.

median speed 43 km/h (US-style 80, autobahn 106); median reference score Beirut conservative 8.6, normal 10.1, aggressive 15.6. cut-off 27.5 flags 0% of normal and 28% of aggressive drivers; balanced accuracy fixed cut-offs 0.45, local cut-offs 9.0 / 11.5 (fitted on seeds 0 to 6) 0.63.

agents (PPO, risk reward, balanced accuracy): plain inputs, other roads only 0.586; relative inputs, other roads only 0.640 (normal correct 19% and 27%); relative, other roads + Beirut seeds 0 to 6 0.705; Beirut only 0.906. the Beirut types separate strongly (aggressive median gap 9 m vs normal 27 m): an easy simulated case.

deck: `scripts/make_nov11_figures.py`, `scripts/build_nov11_deck.py` -> `../11-11-2026/Reward and Generalization.pptx` (6 slides), `../11-11-2026/Speaker Notes.pdf`.

## status

- [x] reward explained with existing runs
- [x] simulated Beirut, formula, cut-offs, agents
- [ ] new reward runs: vary 0.002, 5 and 2 one at a time, same data and seeds
- [ ] Beirut network from OpenStreetMap, real Lebanese recordings
