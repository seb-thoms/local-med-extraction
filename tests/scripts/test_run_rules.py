"""Tests for the E3 runner's freeze check and lexicon warning (scripts/run_rules.py, SPEC D29).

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


def test_frozen_lexicon_gives_no_warning(run_rules, tmp_path, monkeypatch):
    lex = tmp_path / "lexicon.txt"
    lex.write_text("aspirin\n", encoding="utf-8")
    monkeypatch.setattr(run_rules, "FROZEN_LEXICON_SHA256", run_rules.file_sha256(lex))
    assert run_rules.lexicon_warning(lex) is None


def test_other_lexicon_warns_but_does_not_stop(run_rules, tmp_path):
    lex = tmp_path / "lexicon.txt"
    lex.write_text("aspirin\n", encoding="utf-8")
    warning = run_rules.lexicon_warning(lex)  # returns a message, never raises
    assert warning.startswith("WARNING")
    assert run_rules.file_sha256(lex) in warning and run_rules.FROZEN_LEXICON_SHA256 in warning


def test_main_runs_with_a_different_lexicon(run_rules, tmp_path, monkeypatch, capsys):
    """End to end on the dev split: a non-frozen lexicon prints the warning and the run still completes."""
    from medext.backends import rules

    lex = tmp_path / "lexicon.txt"
    lex.write_text("aspirin\n", encoding="utf-8")
    monkeypatch.setenv(rules.LEXICON_ENV, str(lex))
    rules._lexicon.cache_clear()
    rules._nlp.cache_clear()
    monkeypatch.setattr(run_rules, "load_examples", lambda source, split: [])
    monkeypatch.setattr(run_rules, "run_dataset", lambda *a, **k: None)
    try:
        code = run_rules.main(["--split", "dev", "--datasets", "casi_attr", "--runs-dir", str(tmp_path / "runs")])
    finally:
        rules._lexicon.cache_clear()
        rules._nlp.cache_clear()
    assert code == 0
    assert "WARNING: lexicon" in capsys.readouterr().err
