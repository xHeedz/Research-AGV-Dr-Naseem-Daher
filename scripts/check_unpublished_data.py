"""
Fails when git holds a table that must not be published. The licences of the recordings do not allow it.

    python scripts/check_unpublished_data.py            # tracked files and the history of HEAD
    python scripts/check_unpublished_data.py --all      # tracked files and the history of every branch and tag

No file of the folder data/ may be tracked. The tables and folders listed below may not appear in the history either; a
table is recognised by its name in any folder, compressed or not. Its contents are not read, so a table under a new name
is not recognised.

Exit code 0: clean, 1: a blocked table was found, 2: the check could not run.
"""
import argparse
import os
import subprocess
import sys
from fnmatch import fnmatchcase

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FOLDERS = ["data/clean/", "data/recordings/", "data/simulated/", "data/clips/", "data/sumo_continuous/", "data/sumo_neighbours/",
           "data/sumo_planted/", "data/sumo_planted_de/", "data/sumo_planted_equal/", "data/sumo_planted_fresh/",
           "data/sumo_planted_in/", "data/sumo_planted_lb/"]
TABLES = ["uah_windows.csv", "smoothing_windows.csv", "smoothing_windows_planted.csv", "drivesafe_windows.csv",
          "drivesafe_windows_fixed.csv", "drivesafe_windows_memory.csv", "drivesafe_trips.csv", "drivedna_windows.csv",
          "german_windows.csv", "unlabelled_windows.csv", "signal_study_windows.csv", "state_vector_windows.csv",
          "labeling_rl_episodes_*.csv", "ppo_*_cars.csv", "ppo_*_episodes.csv", "gaussian_traces.csv",
          "ai_opt_states_examples.csv", "human_labels_argoverse_cars.csv", "human_ratings_i80.csv", "ahead_*.csv"]
PACKED = (".gz", ".zip", ".bz2", ".xz")


def git(root, *args):
    r = subprocess.run(["git", "-C", root, "-c", "core.quotepath=off", *args], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout


def plain(name):
    """lower case file name without the ending of a compressed file"""
    name = name.lower()
    for end in PACKED:
        if name.endswith(end):
            return name[:-len(end)]
    return name


def blocked(path):
    """the rule that forbids this path, or None"""
    for folder in FOLDERS:
        if path.lower().startswith(folder):
            return folder
    for table in TABLES:
        if fnmatchcase(plain(path.rsplit("/", 1)[-1]), table):
            return table
    return None


def tracked(root):
    return [("tracked", x) for x in git(root, "ls-files", "-z").split("\0") if x]


def history(root, everything=False):
    """(commit, path) for every file that a commit adds or changes, merges included"""
    if git(root, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise RuntimeError("the clone is shallow, older commits cannot be checked (git fetch --unshallow)")
    out, commit = [], ""
    for line in git(root, "log", "--all" if everything else "HEAD", "-m", "--root", "--no-renames", "--diff-filter=d",
                    "--name-only", "--format=commit:%H").splitlines():
        if line.startswith("commit:"):
            commit = line[len("commit:"):][:10]
        elif line:
            out.append((commit, line.strip('"')))
    return out


def find(root, everything=False):
    now = tracked(root)
    hits = {(where, path, blocked(path)) for where, path in now + history(root, everything)}
    hits |= {(where, path, "data/") for where, path in now if path.lower().startswith("data/") and not blocked(path)}
    return sorted(h for h in hits if h[2])


def main():
    ap = argparse.ArgumentParser(description="fails when git holds a table that must not be published")
    ap.add_argument("--all", action="store_true", help="history of every branch and tag, not only of HEAD")
    ap.add_argument("--root", default=ROOT, help="repository to check")
    a = ap.parse_args()
    try:
        hits = find(a.root, a.all)
    except (RuntimeError, OSError) as e:
        print(f"check not completed: {e}")
        return 2
    for where, path, rule in hits:
        print(f"BLOCKED  {where:10s}  {path}  (rule {rule})")
    if hits:
        print("These tables must not be published. Deleting the file in a new commit is not enough, because the earlier commit "
              "still holds it.")
        return 1
    print("no blocked table in the tracked files or in the history")
    return 0


if __name__ == "__main__":
    sys.exit(main())
