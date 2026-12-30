"""
No value may use a later second. Every recording is loaded twice, the second time with everything after second LAST
replaced by other movements. All values up to second LAST must stay the same.
"""
import io
import os
import zipfile

import numpy as np
import pandas as pd
import pytest

from build_clean_tables import map_limit, traffic_speed
from complete_model.inputs import INPUTS, relative, watch
from complete_model.vehicle_ahead import inputs_from_positions
from datasets import braunschweig, exid, highd, india_drone, levelx_urban, ngsim, past, pneuma, uah
from datasets.cleaning import clean
from datasets.sumo_log import per_second as simulated_per_second
from drivesafe_windows import TRIP_SO_FAR, windows

LAST, SECONDS, CARS = 14, 30, 6


def tracks(rate, changed, seed=0):
    """cars on one straight road (x along it) with changing speeds; `changed`: other speeds after second LAST"""
    random, other, rows = np.random.default_rng(seed), np.random.default_rng(99), []
    for car in range(CARS):
        t = np.round(np.arange(0, SECONDS + 1e-9, 1 / rate), 4)
        speed = 9 + np.cumsum(random.normal(0, 3 / np.sqrt(rate), len(t)))
        if changed:
            speed = np.where(t > LAST, other.uniform(0, 30, len(t)), speed)
        speed = np.clip(speed, 0, 30)
        x = 25.0 * (CARS - car) + np.r_[0, np.cumsum(speed[:-1])] / rate
        rows.append(pd.DataFrame({"car": car + 1, "t": t, "x": x, "y": 0.3 * np.sin(x / 9), "v": speed, "ahead": car}))
    d = pd.concat(rows, ignore_index=True)
    lead = d[["car", "t", "x"]].rename(columns={"car": "ahead", "x": "lead_x"})
    return d.merge(lead, on=["ahead", "t"], how="left")


def same_until_last(load, key, *arguments):
    first, second = (load(changed, *arguments) for changed in (False, True))
    a, b = (d[d["t"] <= LAST].sort_values([key, "t"]).reset_index(drop=True) for d in (first, second))
    assert len(a) > CARS and not first["speed_kmh"].equals(second["speed_kmh"])
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-7, rtol=0)


def test_acceleration_and_latest_reading():
    assert np.allclose(past.acceleration(np.array([1.0, 3.0, 4.0]), np.array([0.0, 1.0, 3.0]))[1:], [2, 0.5])
    i, known = past.latest(np.array([1.0, 2.0, 5.0]), np.array([0.5, 2.0, 4.9, 5.0]), 1.0)
    assert list(known) == [False, True, False, True] and list(i[1:]) == [1, 1, 2]


def test_simulation():
    def load(changed):
        d = tracks(10, changed).rename(columns={"v": "speed_ms"}).assign(gap_m=20.0, lat_m=0.1, lane=0, edge="hw")
        return pd.concat([simulated_per_second(g).assign(vid=v) for v, g in d.groupby("car")])
    same_until_last(load, "vid")


def write(folder, name, **columns):
    pd.DataFrame(columns).to_csv(os.path.join(folder, name), index=False)


def test_highd(tmp_path):
    def load(changed):
        d = tracks(25, changed)
        write(tmp_path, "01_recordingMeta.csv", id=[1], frameRate=[25], speedLimit=[-1], upperLaneMarkings=["5;9"],
              lowerLaneMarkings=["-2;2"])
        cars = range(1, CARS + 1)
        write(tmp_path, "01_tracksMeta.csv", id=cars, **{"class": ["Car"] * CARS}, drivingDirection=[2] * CARS)
        write(tmp_path, "01_tracks.csv", frame=(d["t"] * 25).round().astype(int), id=d["car"], x=d["x"], y=d["y"], width=4.5,
              height=2.0, xVelocity=d["v"], yVelocity=0.0, precedingId=d["ahead"], laneId=1)
        return highd.per_second(str(tmp_path), "01")
    same_until_last(load, "vehicle_id")


def test_exid(tmp_path):
    def load(changed):
        d = tracks(25, changed)
        write(tmp_path, "00_recordingMeta.csv", frameRate=[25], speedLimit=[-1])
        write(tmp_path, "00_tracksMeta.csv", trackId=range(1, CARS + 1), **{"class": ["car"] * CARS})
        write(tmp_path, "00_tracks.csv", frame=(d["t"] * 25).round().astype(int), trackId=d["car"], lonVelocity=d["v"],
              latLaneCenterOffset=d["y"], leadId=d["ahead"].where(d["ahead"] > 0, -1), leadDHW=d["lead_x"] - d["x"])
        return exid.per_second(str(tmp_path), "00")
    same_until_last(load, "vehicle_id")


@pytest.mark.parametrize("parked", [False, True])
def test_intersections_and_roundabouts(tmp_path, parked):
    def files(changed):
        d = tracks(25, changed)
        if parked:                           # one car stands until second LAST and drives off afterwards, or never does
            still = d["car"] == 2
            d.loc[still, "x"] = 130.0 + (np.maximum(d["t"] - LAST, 0) * 5 if changed else 0)
            d.loc[still, "v"] = 5.0 * (d["t"] > LAST) * changed
        write(tmp_path, "00_recordingMeta.csv", frameRate=[25], speedLimit=[13.9])
        write(tmp_path, "00_tracksMeta.csv", trackId=range(1, CARS + 1), **{"class": ["car"] * CARS})
        write(tmp_path, "00_tracks.csv", frame=(d["t"] * 25).round().astype(int), trackId=d["car"], xCenter=d["x"],
              yCenter=d["y"], heading=0.0, xVelocity=d["v"], yVelocity=0.0)

    def load(changed):
        files(changed)
        d = levelx_urban.per_second(str(tmp_path), "00")
        return d[d["vehicle_id"] != "00_2"]
    same_until_last(load, "vehicle_id")

    def ahead(changed):
        files(changed)
        p = levelx_urban.positions(str(tmp_path), "00")
        own = p[p["vid"] != "00_2"][["vid", "t"]].assign(k=lambda d: d["t"].astype(int), speed_kmh=30.0)
        out = inputs_from_positions(p, own, roundabout=True)
        return out[out["k"] <= LAST].sort_values(["vid", "k"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ahead(False), ahead(True))


def test_pneuma():
    def load(changed):
        d = tracks(25, changed).rename(columns={"car": "vehicle_id"}).assign(type="Car")
        return pneuma.per_second(d.assign(speed_kmh=d["v"] * 3.6))
    same_until_last(load, "vehicle_id")


def test_braunschweig(tmp_path):
    def load(changed):
        d = tracks(20, changed)
        when = (braunschweig.START + pd.to_timedelta(d["t"], unit="s")).dt.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
        table = pd.DataFrame({"timestamp": when, "id": d["car"], "center_easting": d["x"], "center_northing": d["y"],
                              "velocity_easting": d["v"], "velocity_northing": 0.0,
                              **{"classifications_" + c: float(c == "car") for c in braunschweig.CLASSES}})
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w") as z:
            z.writestr("data/trajectories/a.csv", table.to_csv(index=False))
        return braunschweig.per_second(zipfile.ZipFile(memory))
    same_until_last(load, "vehicle_id")


@pytest.mark.parametrize("street", [False, True])
def test_ngsim(tmp_path, street):
    def load(changed):
        d = tracks(10, changed)
        ft = 1 / ngsim.FT
        d = pd.DataFrame({"Vehicle_ID": d["car"], "Frame_ID": (d["t"] * 10).round().astype(int), "t": d["t"],
                          "Local_X": 6.0 if street else 6 + d["y"] * ft, "Local_Y": d["x"] * ft, "v_Length": 15.0, "Lane_ID": 1,
                          "Preceding": d["ahead"], "Space_Headway": ((d["lead_x"] - d["x"]) * ft).fillna(0)})
        return ngsim.per_second(ngsim.trajectories(d, planar=street, centres=None if street else pd.Series({1: 1.8})))
    same_until_last(load, "vehicle_id")


def test_delhi_and_noida(tmp_path):
    def load(changed):
        d = tracks(10, changed)
        write(tmp_path, "a.csv", **{"Track ID": d["car"], "Type": "Car", "x [m]": d["x"].clip(upper=400), "y [m]": 0.0,
                                    "Speed [km/h]": d["v"] * 3.6, "Time [s]": d["t"]})
        with open(tmp_path / "a.csv", "a") as f:                       # two bicycles mark the ends of the road
            f.writelines(f"{k},Bicycle,{x},0.0,0,{t}\n" for k, x in ((90, -900.0), (91, 900.0)) for t in range(SECONDS))
        return india_drone.per_second(str(tmp_path / "a.csv"), "DEL_4")
    same_until_last(load, "vid")
    d = load(False)
    assert d["gap_m"].isna().any() and (d["gap_m"] > 0).any()


def uah_trip(folder, changed):
    """one trip whose camera, map and DriveSafe readings lie between the full seconds"""
    path, later = os.path.join(folder, "20151110175712-16km-D1-NORMAL1-SECONDARY"), 7.0 * changed
    os.makedirs(path, exist_ok=True)

    def save(name, t, *columns):
        rows = np.column_stack([t, *columns])
        rows[t > LAST, 1:2] += later / 10
        np.savetxt(os.path.join(path, name + ".txt"), rows, fmt="%.4f")
    t, half = np.arange(100.0), np.arange(0.4, 100, 0.7)
    save("RAW_GPS", t, 60 + 5 * np.sin(t))
    save("PROC_LANE_DETECTION", half, np.sin(half), 0 * half, 0 * half + 3.5, 0 * half + 2)
    save("PROC_VEHICLE_DETECTION", half, 20 + np.sin(half), 0 * half + 1)
    save("PROC_OPENSTREETMAP_DATA", half[::4], 50 + np.arange(len(half[::4])))
    save("SEMANTIC_ONLINE", half, *[np.sin(half + k) for k in range(26)])
    return uah.find_trips(folder)[0]


def test_uah(tmp_path):
    def load(changed):
        trip = uah_trip(str(tmp_path), changed)
        d = uah.load_trip(trip)
        return d.assign(vid="a", limit=map_limit(trip, d["t"].to_numpy()))
    same_until_last(load, "vid")


def test_drivesafe_scores_are_the_latest_ones(tmp_path, monkeypatch):
    trip = uah_trip(str(tmp_path), False)
    uah.load_trip(trip).assign(vid=trip["trip"]).to_csv(tmp_path / "uah.csv", index=False)
    monkeypatch.setattr("drivesafe_windows.clean_table", lambda name: str(tmp_path / "uah.csv"))
    w, online = windows([trip]), np.loadtxt(os.path.join(trip["path"], "SEMANTIC_ONLINE.txt"))
    for end, value in zip(w["end"], w["drivesafe_trip_so_far"]):
        assert value == online[online[:, 0] <= end][-1, TRIP_SO_FAR]


def test_the_22_inputs():
    def load(changed):
        d = tracks(1, changed).rename(columns={"car": "vid"})
        d["speed_kmh"], d["gap_m"] = d["v"] * 3.6, (d["lead_x"] - d["x"] - 4.5).clip(lower=0.1).fillna(0)
        d["accel"] = np.concatenate([past.acceleration(g["v"].to_numpy(), g["t"].to_numpy()) for _, g in d.groupby("vid")])
        d = clean(d.assign(wave_m=d["y"], environment="highway", speed_limit_kmh=50.0, place=0), "highD")[0]
        return watch(d.assign(traffic_kmh=traffic_speed(d, d["place"])), SECONDS)
    a, b = (load(changed).inputs for changed in (False, True))
    assert a.shape == (CARS, SECONDS, len(INPUTS)) and not np.allclose(a, b, equal_nan=True)
    assert np.allclose(a[:, :LAST + 1], b[:, :LAST + 1], equal_nan=True)


def test_tested_cars_do_not_change_the_local_median():
    x = np.random.default_rng(0).normal(size=(40, 3, 2)).astype(np.float32)
    reference, other = np.arange(40) < 30, x.copy()
    other[31:] *= 100
    seconds, place = np.full(40, 3), np.zeros(40)
    assert np.array_equal(relative(x, seconds, place, reference)[:31], relative(other, seconds, place, reference)[:31])
