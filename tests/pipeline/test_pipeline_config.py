# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for reading experiment configs.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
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
    ('kind = "ollama"', 'kind = "gemini"'),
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


# --- Claude decoding settings and the --models override (D26) ------------------------------------------------

CLAUDE = BASE.replace('kind = "ollama"', 'kind = "claude"').replace('models = ["m:1b", "m:3b"]', 'models = ["claude-opus-4-6"]')


def test_claude_decoding_settings_reach_every_run_spec(tmp_path):
    text = CLAUDE.replace('kind = "claude"', 'kind = "claude"\ntemperature = "omit"\nthinking = "disabled"\neffort = "low"')
    specs = load_config(write(tmp_path, text)).expand()
    assert {(s.cloud_temperature, s.cloud_thinking, s.cloud_effort) for s in specs} == {("omit", "disabled", "low")}


def test_claude_defaults_are_automatic(tmp_path):
    spec = load_config(write(tmp_path, CLAUDE)).expand()[0]
    assert (spec.cloud_temperature, spec.cloud_thinking, spec.cloud_effort) == (None, "default", None)


@pytest.mark.parametrize("line", ['temperature = "omit"', 'thinking = "disabled"', 'effort = "low"'])
def test_claude_only_settings_are_rejected_for_local_backends(tmp_path, line):
    with pytest.raises(ConfigError, match="only"):
        load_config(write(tmp_path, BASE.replace('kind = "ollama"', f'kind = "ollama"\n{line}')))


@pytest.mark.parametrize("line", ['temperature = "one"', 'thinking = "off"', 'effort = "extreme"'])
def test_invalid_claude_settings_rejected(tmp_path, line):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, CLAUDE.replace('kind = "claude"', f'kind = "claude"\n{line}')))


def test_models_override_replaces_the_config_list(tmp_path):
    cfg = load_config(write(tmp_path, BASE))
    specs = cfg.expand(["other:7b"])
    assert {s.model for s in specs} == {"other:7b"} and len(specs) == 4
    assert {s.model for s in cfg.expand()} == {"m:1b", "m:3b"}  # the config itself is unchanged


def test_the_committed_claude_config_runs_once_a_model_is_given():
    cfg = load_config(CONFIGS / "e5_claude.toml")
    with pytest.raises(ConfigError, match="SPEC §13"):
        cfg.expand()
    specs = cfg.expand(["claude-opus-4-6"])
    assert {s.backend for s in specs} == {"claude"} and {s.model for s in specs} == {"claude-opus-4-6"}
    assert {s.source for s in specs} <= {"casi_status", "casi_attr", "mtsamples", "perturbation"}
    assert all(s.max_tokens >= 4096 for s in specs)  # thinking tokens share max_tokens


# --- response cache (credit guard) -------------------------------------------------------------------------------

def test_cache_is_on_for_cloud_and_off_for_local_unless_told_otherwise(tmp_path):
    assert {s.cache for s in load_config(write(tmp_path, BASE)).expand()} == {False}
    assert {s.cache for s in load_config(write(tmp_path, CLAUDE)).expand()} == {True}
    off = CLAUDE.replace('kind = "claude"', 'kind = "claude"\ncache = false')
    assert {s.cache for s in load_config(write(tmp_path, off)).expand()} == {False}


def test_cache_cannot_be_turned_on_for_local_backends(tmp_path):
    with pytest.raises(ConfigError, match="cloud backends only"):
        load_config(write(tmp_path, BASE.replace('kind = "ollama"', 'kind = "ollama"\ncache = true')))


def test_factory_wraps_cloud_backends_in_the_cache_and_leaves_local_ones_alone(tmp_path):
    from medext.backends.cache import CachedBackend
    from medext.backends.cloud import ClaudeBackend
    from medext.backends.local import OllamaBackend

    cloud = build_extractor(load_config(write(tmp_path, CLAUDE)).expand()[0], cache_dir=tmp_path / "c")
    assert isinstance(cloud.backend, CachedBackend) and isinstance(cloud.backend.inner, ClaudeBackend)
    local = build_extractor(load_config(write(tmp_path, BASE)).expand()[0])
    assert isinstance(local.backend, OllamaBackend)
    off = CLAUDE.replace('kind = "claude"', 'kind = "claude"\ncache = false')
    assert isinstance(build_extractor(load_config(write(tmp_path, off)).expand()[0]).backend, ClaudeBackend)


# --- OpenAI backend (D28) -----------------------------------------------------------------------------------------

OPENAI = BASE.replace('kind = "ollama"', 'kind = "openai"').replace('models = ["m:1b", "m:3b"]', 'models = ["gpt-5.1"]')


def test_openai_settings_reach_every_run_spec(tmp_path):
    text = OPENAI.replace('kind = "openai"', 'kind = "openai"\ntemperature = "omit"\nreasoning_effort = "low"')
    specs = load_config(write(tmp_path, text)).expand()
    assert {(s.backend, s.cloud_temperature, s.cloud_reasoning_effort, s.cache) for s in specs} == {("openai", "omit", "low", True)}


@pytest.mark.parametrize("backend_kind, line, match", [
    ("ollama", 'reasoning_effort = "low"', "OpenAI backend only"),
    ("claude", 'reasoning_effort = "low"', "OpenAI backend only"),
    ("openai", 'thinking = "disabled"', "Claude backend only"),
    ("openai", 'effort = "low"', "Claude backend only"),
])
def test_cloud_specific_settings_are_rejected_on_the_wrong_backend(tmp_path, backend_kind, line, match):
    text = BASE.replace('kind = "ollama"', f'kind = "{backend_kind}"\n{line}')
    with pytest.raises(ConfigError, match=match):
        load_config(write(tmp_path, text))


def test_openai_runs_only_on_datasets_the_backend_allows(tmp_path, monkeypatch):
    assert load_config(write(tmp_path, OPENAI)).expand()[0].backend == "openai"
    monkeypatch.setattr("medext.pipeline.config.CLOUD_ALLOWED_SOURCES", {"casi_status": "casi"})
    with pytest.raises(ConfigError, match="must not be used"):
        load_config(write(tmp_path, OPENAI))


def test_the_committed_gpt_config_runs_once_a_model_is_given():
    cfg = load_config(CONFIGS / "e5_gpt.toml")
    with pytest.raises(ConfigError, match="SPEC §13"):
        cfg.expand()
    specs = cfg.expand(["gpt-5.1"])
    assert {s.backend for s in specs} == {"openai"} and {s.model for s in specs} == {"gpt-5.1"}
    assert all(s.max_tokens >= 4096 and s.cache for s in specs)


def test_factory_builds_a_cached_openai_backend(tmp_path):
    from medext.backends.cache import CachedBackend
    from medext.backends.openai_api import OpenAIBackend

    ext = build_extractor(load_config(write(tmp_path, OPENAI)).expand()[0], cache_dir=tmp_path / "c")
    assert isinstance(ext.backend, CachedBackend) and isinstance(ext.backend.inner, OpenAIBackend)
    assert ext.describe()["system"] == "openai" and ext.describe()["model"] == "gpt-5.1"
