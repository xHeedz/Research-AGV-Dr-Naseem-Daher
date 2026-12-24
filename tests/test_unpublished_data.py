"""The data check on small throwaway repositories with dummy files, no real table is involved."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "check_unpublished_data.py")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from check_unpublished_data import REMOVED, blocked, rules  # noqa: E402


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "-c", "commit.gpgsign=false", *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def commit(repo, path, text="a,b\n1,2\n"):
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    git(repo, "add", "-f", path)
    git(repo, "commit", "-m", "add " + path)


def check(repo, *args):
    r = subprocess.run([sys.executable, SCRIPT, "--root", str(repo), *args], stdout=subprocess.PIPE, encoding="utf-8")
    return r.returncode, r.stdout


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init")
    git(r, "checkout", "-b", "work")
    shutil.copy(os.path.join(ROOT, ".gitignore"), str(r / ".gitignore"))
    git(r, "add", ".gitignore")
    git(r, "commit", "-m", "start")
    commit(r, "data/uah_summary.json", "{}")
    return r


def test_clean_repository_passes(repo):
    assert check(repo)[0] == 0


@pytest.mark.parametrize("path", REMOVED[:-1] + ["data/labeling_rl_episodes_wait0.002.csv.gz", "data/ppo_new_cars.csv", "data/clean/uah.csv.gz"])
def test_tracked_table_fails(repo, path):
    commit(repo, path)
    code, out = check(repo)
    assert code == 1 and path in out


def test_table_deleted_later_still_fails(repo):
    commit(repo, "data/uah_windows.csv")
    git(repo, "rm", "data/uah_windows.csv")
    git(repo, "commit", "-m", "delete")
    code, out = check(repo)
    assert code == 1 and "tracked" not in out


def test_table_brought_back_by_a_merge_fails(repo):
    git(repo, "checkout", "-b", "old")
    commit(repo, "data/uah_windows.csv")
    git(repo, "checkout", "work")
    assert check(repo)[0] == 0 and check(repo, "--all")[0] == 1
    commit(repo, "notes.md")
    git(repo, "merge", "--no-ff", "-m", "merge old copy", "old")
    assert check(repo)[0] == 1


def test_removed_tables_stay_blocked_without_gitignore_lines(repo):
    commit(repo, ".gitignore", "__pycache__/\n")
    commit(repo, "data/uah_windows.csv")
    assert check(repo)[0] == 1


def test_shallow_clone_is_not_called_clean(repo, tmp_path):
    git(tmp_path, "clone", "--depth", "1", repo.as_uri(), "shallow")
    assert check(tmp_path / "shallow")[0] == 2


def test_names():
    p = rules(ROOT)
    for path in ("other/UAH_windows.csv", "data/uah_windows.csv.gz", "data/drivedna_windows.csv"):
        assert blocked(path, p)
    for path in ("data/uah_summary.json", "data/uah_relabel.csv", "scripts/drivesafe_windows_fixed.py",
                 "data/ppo_after_seeds.csv", "data/labeling_rl_planted_episodes_seed0.csv.gz"):
        assert blocked(path, p) is None


def test_gitignore_still_lists_the_removed_tables():
    with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as f:
        assert set(REMOVED) <= set(f.read().split())
