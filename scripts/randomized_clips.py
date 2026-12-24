"""
Randomized check of the model on single drivers, for the final presentation: cars are drawn at random (fixed seed 2026,
never picked by hand) and replayed as short clips with what the model saw and what it decided.

    python scripts/randomized_clips.py select      # draw the cars, store the model output second by second
    python scripts/randomized_clips.py simulate    # replay the simulated runs with positions (same seed, same result)
    python scripts/vipp301_docs/render_clips.py    # draw the clips (GIF)

Simulated drivers (known type): seed 15 of the final test (scripts/transfer_three_countries.py, never used for fitting
or choosing), six roads (US highway, US merge, US roundabout, German autobahn, Indian arterial, Indian junction), three
aggressive and three other drivers, the road of each class drawn at random. Model: index + three cues at the adaptation
level of the report (L3: US weights on US roads, refit with equal country weights abroad, local cut off), decision after
the first 60 moving seconds.

Real drivers (no labels): NGSIM US-101 (United States) and the IIT Delhi drone data (India). The truth is what the car
does later (scripts/transfer_real_roads.py): a rule broken (time headway under 0.9 s or 20% over the limit) in at least
half of the seconds of the second half of its track. The model sees only the first half. On real recordings the plain index
ranks future violators better than index + cues (backup table of the report: AUC 0.83 against 0.75 on US-101), so the
plain index is used, and a car is flagged when its score is in the top 20% of that road's cars (20% is the share of
aggressive drivers in the simulation, not a number taken from the truth). Three cars per road.

Output: data/clips/selection.json (+ the positions of the simulated runs in data/clips/*.positions.csv.gz).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
from paths import DATA_DIR  # noqa: E402
from model.final_index import ALPHA, WEIGHTS, closeness  # noqa: E402
import transfer_three_countries as T3  # noqa: E402

OUT = os.path.join(DATA_DIR, "clips")
SEED, FINAL_SEED, T_WATCH = 2026, 15, 60
SIM_ROADS = ["highway_medium", "merge_medium", "roundabout_medium", "autobahn_medium", "india_medium", "indiajn_medium"]
ROAD_NAME = {"highway_medium": "US highway", "merge_medium": "US merge", "roundabout_medium": "US roundabout",
             "autobahn_medium": "German autobahn", "india_medium": "Indian arterial", "indiajn_medium": "Indian junction"}
REAL_ROADS = [("ngsim_us_101", "US-101, Los Angeles (real)"), ("india_drone", "Delhi (real)"),
              ("highd", "highD motorway, Germany (real)")]
DRAWS = {"ngsim_us_101": [1, 0, 1], "india_drone": [0, 1, 0], "highd": [0, 1]}
FLAG_SHARE = 0.20


def terms_per_second(d):
    """per second contribution of each index term (points of 100), for the display"""
    v = (d["speed_kmh"] / 150).clip(upper=1).to_numpy()
    alpha = d["environment"].map(ALPHA).fillna(0.5).to_numpy()
    gap = d["gap_m"].where(d["gap_m"] > 0, 1e9).to_numpy(float)
    g = np.where(d["gap_m"].isna(), 0.0, closeness(gap, (d["speed_kmh"] / 3.6).to_numpy(), alpha))
    tl = (d["wave_m"].abs() / 1.5).clip(upper=1).fillna(0).to_numpy()
    ta = (d["accel"].abs() / 5).clip(upper=1).to_numpy()
    t = np.c_[v ** 2, ta, np.nan_to_num(g), tl] * WEIGHTS * 100
    return np.round(t, 3).tolist()


def rel_inputs(c, med, iqr, key):
    return np.column_stack([((c[x] - med.loc[key, x]) / (iqr.loc[key, x] if iqr.loc[key, x] else np.nan))
                            .fillna(0).clip(-10, 10) for x in T3.INPUTS])


def select_simulated(rng):
    raw = T3.load(T_WATCH)
    cars = T3.relative(raw)
    R = [c + "_r" for c in T3.INPUTS]
    key = raw["scen"] + "|" + raw["vclass"]
    ref = raw[raw["group"].isin(T3.FIT)].groupby(key[raw["group"].isin(T3.FIT)])[T3.INPUTS]
    med, iqr = ref.median(), ref.quantile(0.75) - ref.quantile(0.25)
    iqr = iqr.where(iqr > 0, ref.std())
    us_fit = cars[(cars["country"] == "US") & cars["group"].isin(T3.FIT)]
    w_rel = T3.logit_fit(us_fit[R].to_numpy(), us_fit["y"].to_numpy())
    clean = pd.read_csv(os.path.join(T3.CLEAN, "planted_fresh.csv.gz"), usecols=lambda c: c in T3.COLS)
    clean = clean[clean["group"] == FINAL_SEED]
    is_agg = rng.permutation([1, 1, 1, 0, 0, 0])           # which roads get an aggressive driver
    out, check = [], []
    for scen, agg in zip(SIM_ROADS, is_agg):
        g = cars[cars["scen"] == scen]
        local_fit = g[g["group"].isin(T3.FIT)]
        w = w_rel
        if T3.country(scen) != "US":
            both = pd.concat([us_fit, local_fit])
            rw = np.r_[np.full(len(us_fit), 1.0 / len(us_fit)), np.full(len(local_fit), 1.0 / len(local_fit))]
            w = T3.logit_fit(both[R].to_numpy(), both["y"].to_numpy(), rw=rw)
        cut = T3.best_cut(T3.logit(w, local_fit[R].to_numpy()), local_fit["y"].to_numpy())
        test = g[g["group"] == FINAL_SEED]
        s_all = T3.logit(w, test[R].to_numpy())
        check.append((scen, T3.balanced(test["y"].to_numpy(), s_all, cut)[0]))
        pool = test[test["y"] == agg]
        vid = str(pool.index[rng.integers(len(pool))])
        d = clean[clean["vid"] == vid].sort_values("t")
        mov = d[d["speed_kmh"] >= 5].head(T_WATCH)
        run = []
        for k in range(30, len(mov) + 1):
            c = T3.per_car(d, T=k, min_s=min(30, k))
            if len(c):
                run.append(float(T3.logit(w, rel_inputs(c, med, iqr, scen + "|" + c["vclass"].iloc[0]))[0]))
        s_final = float(s_all[list(test.index).index(vid)])
        out.append(dict(kind="simulated", road=scen, road_name=ROAD_NAME[scen], vid=vid, seed=FINAL_SEED,
                        truth="aggressive" if agg else ("conservative" if test.loc[vid, "label"] == "conservative"
                                                        else "normal"),
                        vclass=str(test.loc[vid, "vclass"]), t=mov["t"].tolist(), speed=mov["speed_kmh"].round(4).tolist(),
                        terms=terms_per_second(mov), run_from=30, run=run, score=s_final, cut=cut,
                        decision="aggressive" if s_final > cut else "not aggressive",
                        correct=bool((s_final > cut) == bool(agg))))
    return out, check


def select_real(rng):
    import transfer_real_roads as TR
    w = json.load(open(os.path.join(DATA_DIR, "transfer_three_countries_weights.json")))["T120 US relative"]
    wv = np.array([w["bias"]] + [w[c] for c in T3.INPUTS])
    out, check = [], []
    for name, label in REAL_ROADS:
        d = TR.load(name)
        first, y, past = TR.halves(d)
        cars = T3.per_car(first.assign(scenario="real_" + name), T=10 ** 6, min_s=TR.MIN_S // 2)
        vc = d.groupby("vid")["vclass"].first() if "vclass" in d else None
        cars["vclass"] = vc.reindex(cars.index).fillna("car") if vc is not None else "car"
        key = cars["vclass"]
        med = cars.groupby(key)[T3.INPUTS].median()
        iqr = cars.groupby(key)[T3.INPUTS].quantile(0.75) - cars.groupby(key)[T3.INPUTS].quantile(0.25)
        iqr = iqr.where(iqr > 0, cars.groupby(key)[T3.INPUTS].std())
        X = np.column_stack([((cars[c].fillna(key.map(med[c])) - key.map(med[c])) / key.map(iqr[c]).replace(0, np.nan))
                             .fillna(0).clip(-10, 10) for c in T3.INPUTS])
        s = cars["score"].astype(float)                 # the plain index: the better model on real recordings
        yy = y.reindex(cars.index)
        ok = yy.notna()
        s, yy = s[ok], yy[ok].astype(int)
        cut = float(np.quantile(s, 1 - FLAG_SHARE))
        check.append((name, T3.balanced(yy.to_numpy(), s.to_numpy(), cut)[0], T3.auc(yy.to_numpy(), s.to_numpy()),
                      int(len(yy)), int(yy.sum())))
        # three cars per road, about half violators; tracks of at least 20 s so the clip shows something
        n = d.groupby("vid").size()
        long_ = n[n >= 20].index
        for viol in rng.permutation(DRAWS[name]):
            pool = yy[(yy == viol) & yy.index.isin(long_)].index
            vid = pool[rng.integers(len(pool))]
            dc = d[d["vid"] == vid].sort_values("t").copy()
            dc["k"] = np.arange(len(dc))
            half = len(dc) // 2
            v = dc["speed_kmh"] / 3.6
            thw = (dc["gap_m"] / np.maximum(v, 0.5)).where(dc["gap_m"] > 0)
            over = (dc["speed_kmh"] - dc["speed_limit_kmh"]) / dc["speed_limit_kmh"] >= TR.OVER_LIMIT
            broken = ((thw < TR.HEADWAY_S).fillna(False) | over.fillna(False)).astype(int).tolist()
            run = []
            fh = dc.iloc[:half].assign(scenario="real_" + name)
            for k in range(5, half + 1):
                c = T3.per_car(fh, T=k, min_s=5)
                if len(c):
                    run.append(float(c["score"].iloc[0]))
            out.append(dict(kind="real", road=name, road_name=label, vid=str(vid), truth="violator" if viol else
                            "no violation", vclass=str(cars.loc[vid, "vclass"]), t=dc["t"].tolist(), half=half,
                            terms=terms_per_second(dc), broken=broken, run_from=5, run=run, score=float(s[vid]),
                            cut=cut, decision="flagged" if s[vid] > cut else "not flagged",
                            correct=bool((s[vid] > cut) == bool(viol))))
    return out, check


def select():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    sim, c1 = select_simulated(rng)
    real, c2 = select_real(rng)
    print("final test seed 15, balanced accuracy per road (model as in the report):")
    for scen, b in c1:
        print(f"  {scen:20s} {b:.3f}")
    print("real roads, flag top 20%: balanced accuracy, AUC, cars, violators:")
    for r in c2:
        print("  ", r[0], round(r[1], 3), round(r[2], 3), r[3], r[4])
    for c in sim + real:
        print(f"  {c['road_name']:28s} {c['vid']:38s} truth {c['truth']:13s} model {c['decision']:15s} "
              f"{'correct' if c['correct'] else 'WRONG'}")
    json.dump(dict(seed=SEED, cars=sim + real, check_sim=c1, check_real=[list(r) for r in c2]),
              open(os.path.join(OUT, "selection.json"), "w"))


def simulate():
    """replay each selected simulated run with the same seed and log positions around the selected car"""
    import planted_drivers as P
    import traci
    import traci.constants as tc
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    nets = P.networks()
    for c in sel["cars"]:
        if c["kind"] != "simulated":
            continue
        scen, dens = c["road"].rsplit("_", 1)
        tag = f"clip_{scen}_{dens}_s{c['seed']}"
        target = c["vid"].split("/", 1)[1]
        t_lo, t_hi = c["t"][0] - 2, c["t"][-1] + 4
        net = nets["highway" if scen in ("jam", "weather") else scen]
        rou = os.path.join(P.NET_DIR, f"{tag}.rou.xml")
        P.write_routes(rou, scen, dens)
        traci.start([P.SUMO_BIN, "-n", net, "-r", rou, "--step-length", str(P.STEP), "--seed", str(c["seed"]),
                     "--lateral-resolution", str(P.INDIA_LAT_RES if scen in P.INDIA else 0.8), "--no-step-log", "true",
                     "--no-warnings", "true", "--collision.action", "warn",
                     "--time-to-teleport", str(P.INDIA_TELEPORT.get(scen, 300)),
                     *(["--ignore-junction-blocker", "10"] if scen == "indiajn" else [])], label=tag)
        con = traci.getConnection(tag)
        vars_ = [tc.VAR_SPEED, tc.VAR_ACCELERATION, tc.VAR_LANEPOSITION_LAT, tc.VAR_LANE_INDEX, tc.VAR_ROAD_ID]
        extra = [tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_LENGTH, tc.VAR_WIDTH]
        rows, check = [], []
        try:
            while con.simulation.getTime() < t_hi:
                con.simulationStep()
                for vid in con.simulation.getDepartedIDList():
                    con.vehicle.subscribe(vid, vars_)          # same subscriptions as the original run
                    con.vehicle.subscribeLeader(vid, 100.0)
                t = round(con.simulation.getTime(), 1)
                if t < t_lo:
                    continue
                every = abs(t * 10 % 5) < 1e-6
                if not every and target not in con.vehicle.getIDList():
                    continue
                for vid in con.vehicle.getIDList():
                    if not every and vid != target:
                        continue
                    x, y = con.vehicle.getPosition(vid)
                    rows.append((t, vid, x, y, con.vehicle.getAngle(vid), con.vehicle.getLength(vid),
                                 con.vehicle.getWidth(vid)))
                    if vid == target and abs(t - round(t)) < 1e-6:
                        check.append((t, con.vehicle.getSpeed(vid)))
        finally:
            con.close()
        pd.DataFrame(rows, columns=["t", "vid", "x", "y", "angle", "length", "width"]).to_csv(
            os.path.join(OUT, f"{tag}.positions.csv.gz"), index=False)
        # identical run? the 3 s smoothed speed of the replay against the stored per second table
        ck = pd.DataFrame(check, columns=["t", "v"]).drop_duplicates("t")
        sm = ck["v"].rolling(3, center=True, min_periods=1).mean() * 3.6
        rep = dict(zip(ck["t"], sm))
        diff = [abs(rep[t] - v) for t, v in zip(c["t"][2:-2], c["speed"][2:-2]) if t in rep]
        print(f"{tag}: {len(rows):,} positions, target {target}, largest speed difference against the stored run "
              f"{max(diff) if diff else float('nan'):.4f} km/h over {len(diff)} s", flush=True)


if __name__ == "__main__":
    {"select": select, "simulate": simulate}[sys.argv[1]]()
