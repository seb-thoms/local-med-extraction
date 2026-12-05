from pathlib import Path

import pytest

from medext.pipeline.config import DATASETS, ConfigError, load_config
from medext.pipeline.factory import build_extractor, settings_for

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

BASE = """
[experiment]
id = "T1"
[backend]
kind = "ollama"
[grid]
models = ["m:1b", "m:3b"]
prompting = ["zero_shot"]
stages = ["single_stage", "two_stage"]
datasets = ["casi_status", "casi_attr"]
"""


def write(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def test_grid_expands_model_by_model(tmp_path):
    specs = load_config(write(tmp_path, BASE)).expand()
    assert len(specs) == 2 * 1 * 2 * 2
    assert [s.model for s in specs] == ["m:1b"] * 4 + ["m:3b"] * 4        # one model at a time: no reloads
    assert specs[0].run_id == "T1__m-1b__zero_shot__single_stage__casi_status__test"
    assert len({s.run_id for s in specs}) == len(specs)


def test_defaults(tmp_path):
    spec = load_config(write(tmp_path, BASE)).expand()[0]
    assert (spec.seed, spec.num_ctx, spec.max_tokens, spec.split) == (42, 4096, 1024, "test")
    assert (spec.chunk_max_chars, spec.chunk_overlap_chars, spec.max_retries, spec.n_shots) == (3000, 300, 0, 3)
    assert spec.host == "http://localhost:11434" and spec.allowed_hosts == ("localhost", "127.0.0.1", "::1")
    assert spec.prompt_version == "v1" and spec.think is None


@pytest.mark.parametrize("edit", [
    ('kind = "ollama"', 'kind = "openai"'),
    ('prompting = ["zero_shot"]', 'prompting = ["many_shot"]'),
    ('datasets = ["casi_status", "casi_attr"]', 'datasets = ["n2c2"]'),                 # not approved (D16)
    ('datasets = ["casi_status", "casi_attr"]', 'datasets = ["casi"]'),
    ('datasets = ["casi_status", "casi_attr"]', 'datasets = []'),
    ('id = "T1"', 'id = "T1"\nsurprise = 1'),                                           # unknown keys are errors
    ('kind = "ollama"', 'kind = "ollama"\nnum_ctx = 100'),
    ('[grid]', '[pipeline]\nchunk_max_chars = 300\nchunk_overlap_chars = 300\n[grid]'),
    ('[grid]', '[pipeline]\nmax_retries = 2\n[grid]'),
    ('[grid]', '[prompts]\nn_shots = 9\n[grid]'),
])
def test_invalid_configs_rejected(tmp_path, edit):
    old, new = edit
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, BASE.replace(old, new)))


def test_not_toml_and_missing_sections(tmp_path):
    with pytest.raises(ConfigError, match="TOML"):
        load_config(write(tmp_path, "[experiment"))
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, '[experiment]\nid = "x"'))


def test_n2c2_is_never_a_dataset():
    assert "n2c2" not in DATASETS and {"casi_status", "casi_attr"} <= set(DATASETS)


def test_claude_configs_only_allow_datasets_the_backend_allows(tmp_path, monkeypatch):
    claude = BASE.replace('kind = "ollama"', 'kind = "claude"')
    assert load_config(write(tmp_path, claude)).expand()[0].backend == "claude"
    # Narrow the allowlist (stands in for a valid dataset the Claude API must not see, e.g. a future restricted set).
    monkeypatch.setattr("medext.pipeline.config.CLOUD_ALLOWED_SOURCES", {"casi_status": "casi"})
    with pytest.raises(ConfigError, match="must not be used"):
        load_config(write(tmp_path, claude))
    load_config(write(tmp_path, BASE))  # the same datasets are fine for a local backend


@pytest.mark.parametrize("models", ["[]", '[""]', '["ok", " "]'])
def test_empty_or_blank_models_cannot_run(tmp_path, models):
    cfg = load_config(write(tmp_path, BASE.replace('models = ["m:1b", "m:3b"]', f"models = {models}")))
    with pytest.raises(ConfigError, match="SPEC §13"):
        cfg.expand()


# --- the committed configs --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["e1_zero_shot", "e2_few_shot"])
def test_committed_configs_are_valid(name):
    specs = load_config(CONFIGS / f"{name}.toml").expand()
    assert len(specs) == 6 * 2 * 4                                   # 6 models x 2 stages x 4 datasets
    assert {s.model for s in specs} == {"llama3.2:1b-instruct-q4_K_M", "llama3.2:3b-instruct-q4_K_M",
                                        "qwen2.5:1.5b-instruct-q4_K_M", "qwen2.5:3b-instruct-q4_K_M",
                                        "phi3.5:3.8b-mini-instruct-q4_K_M", "llama3.1:8b-instruct-q4_K_M"}  # D25
    assert {s.split for s in specs} == {"test"} and {s.backend for s in specs} == {"ollama"}
    assert {s.prompting for s in specs} == ({"zero_shot"} if name == "e1_zero_shot" else {"few_shot"})


def test_claude_config_is_waiting_for_the_open_decisions():
    cfg = load_config(CONFIGS / "e5_claude.toml")
    assert cfg.backend.kind == "claude"
    with pytest.raises(ConfigError, match="SPEC §13"):
        cfg.expand()


# --- factory ----------------------------------------------------------------------------------------

class _Backend:
    name = "fake"

    def describe(self):
        return {"system": "fake", "model": "m"}


def test_factory_builds_extractor_and_settings(tmp_path):
    spec = load_config(write(tmp_path, BASE)).expand()[3]            # m:1b, two_stage, casi_attr
    ext = build_extractor(spec, backend=_Backend())
    info = ext.describe()
    assert (info["prompting"], info["stage"], info["n_shots"], info["prompt_version"]) == ("zero_shot", "two_stage", 0, "v1")
    s = settings_for(spec)
    assert s.run_id == spec.run_id and s.experiment == "T1"
    assert (s.config.seed, s.config.num_ctx, s.config.max_tokens) == (42, 4096, 1024)
    assert settings_for(spec, "custom_id").run_id == "custom_id"


def test_few_shot_without_the_gold_file_is_unavailable_not_silently_zero_shot(tmp_path):
    from medext.prompts.fewshot import FEWSHOT_FILE, FewShotUnavailable

    if FEWSHOT_FILE.exists():
        pytest.skip("fewshot_gold.json is present")
    spec = load_config(write(tmp_path, BASE.replace("zero_shot", "few_shot"))).expand()[0]
    with pytest.raises(FewShotUnavailable):
        build_extractor(spec, backend=_Backend())
