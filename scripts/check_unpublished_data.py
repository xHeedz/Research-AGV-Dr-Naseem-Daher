"""
Fails when git holds a table that must not be published (docs/reproduce.md section 6).

    python scripts/check_unpublished_data.py            # tracked files and the history of HEAD
    python scripts/check_unpublished_data.py --all      # tracked files and the history of every branch and tag

Rules: every table and folder under data/ in .gitignore (the .zip lines there are trained agents, not tables), plus
the tables removed from the history in December 2026, which stay blocked even if a line of .gitignore is lost.
A file name is recognised in any folder, compressed or not.
A table saved under a new name is not recognised: the check reads names, not contents.
Only the standard library is used. Exit code 0: clean, 1: a blocked table was found, 2: the check could not run.
"""
import argparse
import os
import subprocess
import sys
from fnmatch import fnmatchcase

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REMOVED = ["data/uah_windows.csv", "data/smoothing_windows.csv", "data/drivesafe_windows.csv",
           "data/drivesafe_windows_fixed.csv", "data/drivesafe_windows_memory.csv", "data/drivedna_windows.csv.gz",
           "data/unlabelled_windows.csv.gz", "data/drivesafe_trips.csv", "data/labeling_rl_episodes_*.csv.gz"]
PACKED = (".gz", ".zip", ".bz2", ".xz")


def git(root, *args):
    r = subprocess.run(["git", "-C", root, "-c", "core.quotepath=off", *args], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout


def rules(root):
    with open(os.path.join(root, ".gitignore"), encoding="utf-8") as f:
        lines = [x.strip().lstrip("/") for x in f]
    tables = {x for x in lines if x.startswith("data/") and (x.endswith("/") or plain(x).endswith(".csv"))}
    return sorted(tables | set(REMOVED))


def plain(name):
    """lower case file name without the ending of a compressed file"""
    name = name.lower()
    for end in PACKED:
        if name.endswith(end):
            return name[:-len(end)]
    return name


def blocked(path, patterns):
    """the rule that forbids this path, or None"""
    for p in patterns:
        if p.endswith("/"):
            if path.lower().startswith(p.lower()):
                return p
        elif fnmatchcase(plain(path.rsplit("/", 1)[-1]), plain(p.rsplit("/", 1)[-1])):
            return p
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
    patterns = rules(root)
    hits = {(where, path, blocked(path, patterns)) for where, path in tracked(root) + history(root, everything)}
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
        print("these tables must not be published, see docs/reproduce.md section 6. a new commit that deletes the file is "
              "not enough: the earlier commit still holds it and has to leave the history before the push or merge.")
        return 1
    print("no blocked table in the tracked files or in the history")
    return 0


if __name__ == "__main__":
    sys.exit(main())
