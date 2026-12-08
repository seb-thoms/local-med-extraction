# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the rule baseline's freeze check, in a throwaway git repo.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for the E3 runner's freeze check (scripts/run_rules.py, SPEC D29).

The freeze check runs against a throwaway git repo in tmp_path, never against this checkout.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_rules.py"


@pytest.fixture(scope="module")
def run_rules():
    spec = importlib.util.spec_from_file_location("run_rules", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false",
         "-c", "tag.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch, run_rules):
    """A repo whose frozen files are committed and tagged, then one unrelated commit on top (HEAD != tag)."""
    for rel in run_rules.FROZEN_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"# {rel}\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "rules")
    _git(tmp_path, "tag", run_rules.FREEZE_TAG)
    (tmp_path / "loader.py").write_text("# a later dataset loader\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "later work")
    monkeypatch.setattr(run_rules, "REPO_ROOT", tmp_path)
    return tmp_path


def test_newer_head_with_unchanged_rule_files_passes(run_rules, repo):
    run_rules.check_frozen()  # no SystemExit


def test_committed_change_to_a_rule_file_refuses(run_rules, repo):
    (repo / "src/medext/backends/rules.py").write_text("# tuned on test\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "change rules")
    with pytest.raises(SystemExit, match="rule files differ.*rules.py"):
        run_rules.check_frozen()


def test_change_to_normalize_refuses(run_rules, repo):
    (repo / "src/medext/eval/normalize.py").write_text("# changed\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "change normalize")
    with pytest.raises(SystemExit, match="normalize.py"):
        run_rules.check_frozen()


def test_dirty_tree_refuses(run_rules, repo):
    (repo / "loader.py").write_text("# uncommitted\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not clean"):
        run_rules.check_frozen()


def test_missing_tag_refuses(run_rules, repo):
    _git(repo, "tag", "-d", run_rules.FREEZE_TAG)
    with pytest.raises(SystemExit, match="does not exist"):
        run_rules.check_frozen()



def _with_header(run_rules, body: str) -> str:
    mark = run_rules.HEADER_MARK
    return f"{mark}\n# Group: test\n# What it does: test\n{mark}\n{body}"


def test_header_only_change_passes(run_rules, repo):
    rel = "src/medext/backends/rules.py"
    (repo / rel).write_text(_with_header(run_rules, f"# {rel}\n"), encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "add course header")
    run_rules.check_frozen()  # no SystemExit


def test_header_plus_code_change_refuses(run_rules, repo):
    rel = "src/medext/backends/rules.py"
    (repo / rel).write_text(_with_header(run_rules, f"# {rel}\nTUNED = True\n"), encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "header and a change")
    with pytest.raises(SystemExit, match="rule files differ.*rules.py"):
        run_rules.check_frozen()


def test_strip_header_only_removes_a_leading_block(run_rules):
    mark = run_rules.HEADER_MARK
    assert run_rules.strip_header(f"{mark}\n# x\n{mark}\ncode\n") == "code\n"
    assert run_rules.strip_header(f"code\n{mark}\n# x\n{mark}\n") == f"code\n{mark}\n# x\n{mark}\n"  # not at the top
    assert run_rules.strip_header(f"{mark}\nno closing mark\n") == f"{mark}\nno closing mark\n"
