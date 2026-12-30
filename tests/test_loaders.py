"""Loaders of the recordings on small invented files in the original formats."""
import os

import numpy as np
import pandas as pd
import pytest

from datasets import exid, highd, ngsim, pneuma, uah
from datasets.cleaning import clean
from datasets.sumo_log import per_second as simulated_per_second
from fixtures import make_ngsim, make_uah


def test_uah_trips(tmp_path):
    trips = uah.find_trips(make_uah(str(tmp_path)))
    assert len(trips) == 6 * 7 and {t["behavior"] for t in trips} == {"normal", "aggressive", "drowsy"}
    d = uah.load_trip(trips[0])
    assert {"t", "speed_kmh", "accel", "gap_m", "wave_m", "lane_valid"} <= set(d.columns) and len(d) == 240


@pytest.mark.parametrize("header", [True, False])
def test_ngsim_formats(tmp_path, header):
    path = make_ngsim(str(tmp_path / ("n.csv" if header else "n.txt")), header=header)
    d = ngsim.trajectories(ngsim.read_raw(path, "us-101" if header else None, minutes=1))
    assert d["t"].max() <= 60 and d["speed"].dropna().between(0, 40).all() and (d["gap"] >= 0).all()
    gap = d.loc[(d["lane"] == 2) & (d["gap"] > 0), "gap"]
    assert gap.median() == pytest.approx((60 - 15) * 0.3048, rel=0.5)


def test_split_periods_separates_reused_ids():
    # vehicle 63 appears in two periods 17 min apart with the same Frame_IDs (as in Lankershim)
    t0a, t0b = 1118935679900, 1118936699900
    rows = [(63, f, t0a + 100 * f, 0) for f in (304, 305)] + [(63, f, t0b + 100 * f, 7) for f in (304, 305)]
    df = pd.DataFrame(rows, columns=["Vehicle_ID", "Frame_ID", "Global_Time", "Preceding"])
    out = ngsim._split_periods(df)
    assert out["Vehicle_ID"].nunique() == 2
    assert not out.duplicated(["Vehicle_ID", "Frame_ID"]).any()
    assert set(out["Preceding"]) == {0, 200007}          # leader id moved into the same period


def test_split_periods_single_period_unchanged():
    df = pd.DataFrame({"Vehicle_ID": [983, 983], "Frame_ID": [1, 2], "Global_Time": [1000100, 1000200], "Preceding": [979, 979]})
    assert ngsim._split_periods(df)["Vehicle_ID"].tolist() == [983, 983]


def _car(vid, x0, y, speed_ms=10.0, typ="Car", n=12):
    t = np.arange(0, n, 0.04)
    return pd.DataFrame({"vehicle_id": vid, "type": typ, "t": np.round(t, 2), "x": x0 + speed_ms * t, "y": y,
                         "speed_kmh": speed_ms * 3.6, "lon_acc": 0.0, "lat_acc": 0.0})


def test_pneuma_gap_to_car_ahead_in_cone():
    raw = pd.concat([_car(1, 0.0, 0.0), _car(2, 20.0, 0.5), _car(3, 10.0, 3.5)])   # 2 ahead in lane, 3 in next lane
    ps = pneuma.per_second(raw)
    g = ps[(ps["vehicle_id"] == 1) & (ps["t"] == 5)]["gap_m"].iloc[0]
    assert np.isclose(g, 20.0 - 4.5)                     # centre distance minus half of two 4.5 m cars
    assert (ps.loc[ps["vehicle_id"] == 2, "gap_m"].iloc[1:] == 0).all()   # nobody ahead of car 2
    assert (ps["wave_m"] == 0).all()


def make_highd(root):
    """one recording, 10 s at 25 Hz: a pair on each carriageway, leader 25.5 m (right) and 26 m (left) ahead"""
    pd.DataFrame([{"id": 1, "frameRate": 25, "speedLimit": -1, "upperLaneMarkings": "5;8.5;12",
                   "lowerLaneMarkings": "20;23.5;27"}]).to_csv(os.path.join(root, "01_recordingMeta.csv"), index=False)
    pd.DataFrame({"id": [1, 2, 3, 4], "class": ["Car"] * 4, "drivingDirection": [2, 2, 1, 1]}).to_csv(
        os.path.join(root, "01_tracksMeta.csv"), index=False)
    rows = []
    for f in range(251):
        t = f / 25
        # id, x, y, width (length), height (width), xVelocity, precedingId
        for vid, x, y, L, W, vx, pre in [(1, 100 + 30 * t, 21.0, 4.5, 2.0, 30.0, 2), (2, 130 + 30 * t, 20.5, 5.0, 2.0, 30.0, 0),
                                          (3, 500 - 25 * t, 9.0, 4.0, 2.0, -25.0, 4), (4, 470 - 25 * t, 5.5, 4.0, 2.0, -25.0, 0)]:
            rows.append({"frame": f, "id": vid, "x": x, "y": y, "width": L, "height": W, "xVelocity": vx, "yVelocity": 0.0,
                         "precedingId": pre, "laneId": 0})
    pd.DataFrame(rows).to_csv(os.path.join(root, "01_tracks.csv"), index=False)


def test_highd_gap_wave_speed(tmp_path):
    make_highd(str(tmp_path))
    assert highd.recordings(str(tmp_path)) == ["01"]
    ps = highd.per_second(str(tmp_path), "01")
    assert len(ps) == 4 * 11                                    # whole seconds 0..10
    v1, v3 = ps[ps["vehicle_id"] == "01_1"], ps[ps["vehicle_id"] == "01_3"]
    # right: leader rear 130 + 30t, own front 100 + 30t + 4.5 -> 25.5 m; centre y 22.0 in lane 20..23.5 (21.75) -> 0.25
    assert np.allclose(v1["gap_m"], 25.5) and np.allclose(v1["wave_m"], 0.25) and np.allclose(v1["speed_kmh"], 108.0)
    # left: own front 500 - 25t, leader rear 470 - 25t + 4 -> 26 m; centre y 10.0 in lane 8.5..12 (10.25) -> 0.25
    assert np.allclose(v3["gap_m"], 26.0) and np.allclose(v3["wave_m"], 0.25) and np.allclose(v3["accel"].iloc[1:], 0.0)
    assert (ps.loc[ps["vehicle_id"].isin(["01_2", "01_4"]), "gap_m"] == 0).all()   # leaders: no car ahead


def test_exid_reads_lead_gap_and_lane_offset(tmp_path):
    root = str(tmp_path)
    pd.DataFrame([{"recordingId": 0, "locationId": 2, "frameRate": 25, "speedLimit": 27.7778}]).to_csv(
        os.path.join(root, "00_recordingMeta.csv"), index=False)
    pd.DataFrame({"trackId": [0, 1, 2], "class": ["car", "car", "pedestrian"]}).to_csv(
        os.path.join(root, "00_tracksMeta.csv"), index=False)
    rows = []
    for f in range(251):
        # follower 0 at 25 m/s, 30 m behind leader 1; pedestrian 2 not scored
        for vid, lead, dhw, off in [(0, 1, 30.0, -0.4), (1, -1, -1.0, 0.1), (2, -1, -1.0, 0.0)]:
            rows.append({"frame": f, "trackId": vid, "lonVelocity": 25.0 if vid < 2 else 1.0, "latLaneCenterOffset": off,
                         "leadId": lead, "leadDHW": dhw})
    pd.DataFrame(rows).to_csv(os.path.join(root, "00_tracks.csv"), index=False)
    assert exid.recordings(root) == ["00"]
    ps = exid.per_second(root, "00")
    assert set(ps["vehicle_id"]) == {"00_0", "00_1"} and len(ps) == 2 * 11
    behind, ahead = ps[ps["vehicle_id"] == "00_0"], ps[ps["vehicle_id"] == "00_1"]
    assert np.allclose(behind["gap_m"], 30.0) and np.allclose(behind["wave_m"], 0.4) and np.allclose(behind["speed_kmh"], 90.0)
    assert (ahead["gap_m"] == 0).all() and abs(ps["speed_limit_kmh"].iloc[0] - 100.0) < 1e-3


def test_simulation_log():
    t = np.round(np.arange(200) * 0.1, 1)
    log = pd.DataFrame({"t": t, "speed_ms": 10 + t, "gap_m": 20.0, "lat_m": -0.3, "lane": 0, "edge": "hw1"})
    d = simulated_per_second(log)
    assert np.allclose(np.diff(d["t"]), 1) and np.isnan(d["accel"].iloc[0]) and np.allclose(d["accel"].iloc[1:], 1) and np.allclose(d["wave_m"], 0.3)


def test_cleaning_rules():
    d = pd.DataFrame({"t": range(5), "speed_kmh": 72.0, "accel": [0, 8.5, 0, 0, 0], "gap_m": [20.0, 20.0, 1.0, 0.0, 30.0],
                      "wave_m": [0.2, 0.2, 0.2, 0.2, 3.0]})
    camera, drone = clean(d, "uah")[0], clean(d, "highD")[0]
    assert list(drone["t"]) == [0, 2, 3, 4]                             # 8.5 m/s2 is dropped
    assert np.isnan(drone["gap_m"].iloc[1])                             # 1 m at 72 km/h is impossible
    assert drone["leader"].iloc[2] == 0 and np.isnan(camera["leader"].iloc[2])
    assert np.isnan(drone["wave_m"].iloc[3])                            # 3 m is outside the lane
