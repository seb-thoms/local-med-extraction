# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for that the extraction pipeline contains no network code except allowed
#               backends.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Hard rule 2 as a test: no network code in the extraction pipeline.

Only three modules may import network libraries: `backends/local.py` (urllib, localhost-only by host allowlist),
`backends/cloud.py` (the Anthropic SDK) and `backends/openai_api.py` (urllib, api.openai.com); both cloud ones check the dataset
allowlist first. Everything else under src/medext must stay offline.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "medext"
NETWORK = ("urllib", "requests", "httpx", "http", "socket", "ssl", "ftplib", "smtplib", "aiohttp", "anthropic", "openai")
ALLOWED = {"backends/local.py": {"urllib"}, "backends/cloud.py": {"anthropic"}, "backends/openai_api.py": {"urllib"}}


def _imports(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def test_only_the_three_backends_import_network_libraries():
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        used = _imports(path) & set(NETWORK)
        assert used <= ALLOWED.get(relative, set()), f"{relative} imports network library {sorted(used)}"


def test_pipeline_and_prompt_code_do_not_reference_test_capable_loaders():
    # Same rule as tests/data/test_dev.py (hard rule 4), restated for the folders this code lives in.
    for folder in ("prompts", "pipeline", "backends"):
        for path in (SRC / folder).rglob("*.py"):
            text = path.read_text()
            assert "medext.data.casi" not in text and "load_casi" not in text, path
