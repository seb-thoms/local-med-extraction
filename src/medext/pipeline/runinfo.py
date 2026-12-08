# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Collects the git commit and a hardware description recorded with every run.
# Output: None (library code, imported by other modules).
# Pipeline stage: 6. Save (run metadata).
# ==================================================================================================
"""Facts recorded with every run (SPEC.md §9): git commit and a description of the hardware."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True)
        return done.stdout.strip()
    except Exception:  # noqa: BLE001 - best effort; a missing fact is recorded as unknown, not an error
        return None


def git_state(repo_root: Path) -> dict[str, Any]:
    """Commit hash and whether tracked/untracked code differs from it (data/ and runs/ are gitignored)."""
    commit = _run(["git", "rev-parse", "HEAD"], repo_root)
    status = _run(["git", "status", "--porcelain"], repo_root)
    return {"git_commit": commit or "unknown", "git_dirty": None if status is None else bool(status)}


def _cpu_model() -> str | None:
    if platform.system() == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    mem = _run(["sysctl", "-n", "hw.memsize"])
    return round(int(mem) / 1e9, 1) if mem and mem.isdigit() else None


def hardware_description() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "python": platform.python_version(),
    }
