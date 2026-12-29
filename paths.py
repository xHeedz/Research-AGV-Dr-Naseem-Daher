"""File locations shared by every script."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.environ.get("AGV_DATA_DIR") or os.path.join(ROOT, "data")
RECORDINGS_DIR = os.environ.get("AGV_RECORDINGS_DIR") or os.path.join(DATA_DIR, "recordings")
CLEAN_DIR = os.path.join(DATA_DIR, "clean")
SIMULATION_DIR = os.path.join(DATA_DIR, "simulated")

RESULT_DIR = os.environ.get("AGV_RESULT_DIR") or os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
AGENT_DIR = os.path.join(ROOT, "models", "agents")


def result(name):
    """path of a result table"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    return os.path.join(RESULT_DIR, name)


def clean_table(name):
    """path of a cleaned table with one row per vehicle and second"""
    return os.path.join(CLEAN_DIR, name + ".csv.gz")
