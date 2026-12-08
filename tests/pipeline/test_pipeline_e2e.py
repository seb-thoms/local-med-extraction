# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the whole pipeline end to end against a fake Ollama server, with made-up
#               notes.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""End to end, offline: scripts/run_experiment.py and scripts/smoke_test.py against a fake Ollama server on
localhost, with synthetic CASI-format files (made-up notes, not CASI data). Exercises the real HTTP client, the
prompts, both stages, merge, grounding, run files, resume, the dev quarantine, and the scorer on the saved results."""

import contextlib
import csv
import importlib.util
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


from medext.data import casi
from medext.eval.scorer import score_dataset
from medext.pipeline.run import load_metadata, load_predictions, load_records

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- a fake "model": recognizes a few drug names in the last user message -------------------------------

KNOWN = {  # drug -> (dose, route, frequency, status)
    "Zofran": ("4 mg", "IV", "q8h", "active"),
    "Tylenol": ("500 mg", "po", "q6h", "active"),
    "Aspirin": ("", "", "", "discontinued"),
    "Lisinopril": ("10 mg", "po", "daily", "active"),
    "Metoprolol": ("25 mg", "p.o.", "b.i.d.", "active"),
    "penicillin": ("", "", "", "neither"),
}


def _find(text):
    hits = sorted((text.index(d), d) for d in KNOWN if d in text)
    return [d for _, d in hits]


class _Handler(BaseHTTPRequestHandler):
    chat_requests = []

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] != "fake-model:1b":
            return self._send(404, {"error": f"model '{body['model']}' not found, try pulling it first"})
        if self.path == "/api/show":
            return self._send(200, {"details": {"quantization_level": "Q4_K_M", "parameter_size": "1.2B", "family": "llama"}})
        _Handler.chat_requests.append(body)
        drugs = _find(body["messages"][-1]["content"])
        if body.get("format") is None:  # stage 1: free text
            text = "\n".join(
                f"- {d} | dose: {KNOWN[d][0] or 'not stated'} | route: {KNOWN[d][1] or 'not stated'} | "
                f"frequency: {KNOWN[d][2] or 'not stated'} | status: {KNOWN[d][3]}" for d in drugs
            ) or "No medications mentioned."
        else:  # constrained JSON
            text = json.dumps({"medications": [
                {"drug": d, "dose": [KNOWN[d][0]] if KNOWN[d][0] else [], "route": [KNOWN[d][1]] if KNOWN[d][1] else [],
                 "frequency": [KNOWN[d][2]] if KNOWN[d][2] else [], "status": KNOWN[d][3]} for d in drugs]})
        self._send(200, {"message": {"role": "assistant", "content": text}, "done_reason": "stop",
                         "prompt_eval_count": 200, "eval_count": 30, "load_duration": 0})


@contextlib.contextmanager
def fake_ollama():
    _Handler.chat_requests = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()


# --- synthetic CASI files -------------------------------------------------------------------------------

STATUS_DEV = ["Zofran 4 mg IV q8h was started.", "Aspirin was stopped.", "Tylenol 500 mg po q6h given.",
              "Zofran continued. Aspirin held.", "No medications today."]
STATUS_TEST = ["Tylenol 500 mg po q6h for pain.", "Aspirin was stopped yesterday.", "Zofran 4 mg IV q8h as ordered."]
ATTR_DEV = ["Zofran 4 mg IV q8h was started.", "Tylenol 500 mg po q6h given.", "Aspirin was stopped.",
            "Zofran 4 mg IV q8h today.", "Tylenol 500 mg po q6h today."]  # index 4 is quarantined in real CASI
ATTR_TEST = ["Tylenol 500 mg po q6h for pain.", "Aspirin was stopped yesterday.", "Zofran 4 mg IV q8h as ordered."]


def _spans(text):
    out = []
    for drug in _find(text):
        dose, route, freq, _ = KNOWN[drug]
        for label, value in (("Medication0", drug), ("Dosage0", dose), ("Route0", route), ("Frequency0", freq)):
            if value:
                start = text.index(value)
                out.append([start, start + len(value), label, value])
    return out


def write_casi(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)

    def write(name, header, rows):
        with (directory / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    for split, texts, first in (("dev", STATUS_DEV, 0), ("test", STATUS_TEST, 5)):
        rows = []
        for i, text in enumerate(texts):
            found = _find(text)
            by_status = {s: [d for d in found if KNOWN[d][3] == s] for s in ("active", "discontinued", "neither")}
            rows.append([first + i, text, json.dumps(by_status["active"]), json.dumps(by_status["discontinued"]),
                         json.dumps(by_status["neither"])])
        write(f"medication_status_{split}.csv", ["index", "snippet", "active_medications", "discontinued_medications",
                                                 "neither_medications"], rows)
    for split, texts, first in (("dev", ATTR_DEV, 0), ("test", ATTR_TEST, 5)):
        write(f"medication_attr_{split}.csv", ["index", "snippet", "annotations"],
              [[first + i, t, json.dumps(_spans(t))] for i, t in enumerate(texts)])


def config(tmp_path, host, *, models='["fake-model:1b"]', prompting='["zero_shot", "few_shot"]',
           datasets='["casi_status", "casi_attr", "perturbation"]', stages='["single_stage", "two_stage"]'):
    path = tmp_path / "cfg.toml"
    path.write_text(f"""
[experiment]
id = "T"
[backend]
kind = "ollama"
host = "{host}"
allowed_hosts = ["127.0.0.1"]
[grid]
models = {models}
prompting = {prompting}
stages = {stages}
datasets = {datasets}
""")
    return path


def run_main(module, argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = module.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def _prepare(tmp_path, monkeypatch):
    write_casi(tmp_path / "casi")
    monkeypatch.setenv("MEDEXT_CASI_DIR", str(tmp_path / "casi"))
    monkeypatch.setattr("medext.prompts.fewshot.FEWSHOT_FILE", tmp_path / "no_fewshot_file.json")
    casi._load.cache_clear()  # the loader caches by (task, split), not by directory


def test_full_grid_run_skips_what_is_blocked_and_scores_cleanly(tmp_path, monkeypatch):
    run_experiment = _load_script("run_experiment")
    _prepare(tmp_path, monkeypatch)
    try:
        with fake_ollama() as host:
            cfg = config(tmp_path, host)
            runs = tmp_path / "runs"
            code, out, err = run_main(run_experiment, [cfg, "--runs-dir", runs])

            assert code == 0, err
            # 1 model x 2 prompting x 2 stages x 3 datasets = 12 runs: 4 run. The other 8 are skipped:
            # 4 are the perturbation set (no loader yet) and 4 are few-shot on CASI (waiting for the gold file, SPEC §13).
            assert "4 run(s) complete, 8 skipped, 0 failed" in out
            assert out.count("no loader for dataset 'perturbation'") == 4
            assert out.count("few-shot examples need hand-completed gold") == 4
            assert sorted(p.name for p in runs.iterdir()) == sorted(
                f"T__fake-model-1b__zero_shot__{stage}__{src}__test"
                for stage in ("single_stage", "two_stage") for src in ("casi_status", "casi_attr"))

            # every request was deterministic and local
            assert all(r["options"]["temperature"] == 0 and r["options"]["seed"] == 42 and r["options"]["num_ctx"] == 4096
                       for r in _Handler.chat_requests)
            constrained = [r for r in _Handler.chat_requests if r.get("format")]
            assert len(_Handler.chat_requests) == 18 and len(constrained) == 12  # two-stage: 6 free-text + 6 constrained

            # run files + scoring: the fake model is perfect on its own made-up data
            for run_dir in runs.iterdir():
                meta = load_metadata(run_dir)
                assert meta["n_examples"] == 3 and meta["ended_at"] and meta["quantization"] == "Q4_K_M"
                assert meta["model"] == "fake-model:1b" and meta["prompt_version"] == "v1" and meta["split"] == "test"
                assert meta["summary"]["valid_output_rate"] == 1.0 and meta["summary"]["n_ungrounded"] == 0
                task = meta["dataset"].removeprefix("casi_")
                examples = casi.load_casi(task, "test")
                for grounded in (False, True):
                    score = score_dataset(examples, load_predictions(run_dir, grounded=grounded), "relaxed")
                    assert score.valid_output_rate == 1.0
                    assert all(c.f1 == 1.0 for c in score.per_field.values()), (run_dir.name, score.per_field)

            # re-running changes nothing and sends nothing
            before = len(_Handler.chat_requests)
            code, out, _ = run_main(run_experiment, [cfg, "--runs-dir", runs])
            assert code == 0 and out.count("already complete") == 4 and len(_Handler.chat_requests) == before
    finally:
        casi._load.cache_clear()


def test_dev_runs_use_the_dev_pool_and_exclude_the_quarantined_example(tmp_path, monkeypatch):
    run_experiment = _load_script("run_experiment")
    _prepare(tmp_path, monkeypatch)
    try:
        with fake_ollama() as host:
            cfg = config(tmp_path, host, prompting='["zero_shot"]', stages='["single_stage"]', datasets='["casi_attr", "casi_status"]')
            code, _, err = run_main(run_experiment, [cfg, "--split", "dev", "--runs-dir", tmp_path / "runs"])
            assert code == 0, err
            attr = load_records(tmp_path / "runs" / "T__fake-model-1b__zero_shot__single_stage__casi_attr__dev")
            status = load_records(tmp_path / "runs" / "T__fake-model-1b__zero_shot__single_stage__casi_status__dev")
            assert [r.id for r in attr] == ["casi_attr_0000", "casi_attr_0001", "casi_attr_0002", "casi_attr_0003"]
            assert len(status) == 5                                         # SPEC §2.4: 5 status + 4 attr usable
    finally:
        casi._load.cache_clear()


def test_limit_dry_run_and_only(tmp_path, monkeypatch):
    run_experiment = _load_script("run_experiment")
    _prepare(tmp_path, monkeypatch)
    try:
        with fake_ollama() as host:
            cfg = config(tmp_path, host, prompting='["zero_shot"]', datasets='["casi_attr"]')
            runs = tmp_path / "runs"
            code, out, _ = run_main(run_experiment, [cfg, "--dry-run", "--runs-dir", runs])
            assert code == 0 and "2 run(s)" in out and not runs.exists()
            code, out, _ = run_main(run_experiment, [cfg, "--only", "two_stage", "--limit", 2, "--runs-dir", runs])
            assert code == 0
            (run_dir,) = list(runs.iterdir())
            assert run_dir.name.endswith("two_stage__casi_attr__test__limit2") and len(load_records(run_dir)) == 2
            assert run_main(run_experiment, [cfg, "--only", "nonexistent", "--runs-dir", runs])[0] == 2
    finally:
        casi._load.cache_clear()


def test_one_failing_run_does_not_stop_the_others(tmp_path, monkeypatch):
    run_experiment = _load_script("run_experiment")
    _prepare(tmp_path, monkeypatch)
    try:
        with fake_ollama() as host:
            cfg = config(tmp_path, host, models='["missing:1b", "fake-model:1b"]', prompting='["zero_shot"]',
                         stages='["single_stage"]', datasets='["casi_attr"]')
            code, out, err = run_main(run_experiment, [cfg, "--runs-dir", tmp_path / "runs"])
            assert code == 1 and "not found" in err and "1 run(s) complete, 0 skipped, 1 failed" in out
            assert [p.name for p in (tmp_path / "runs").iterdir() if (p / "metadata.json").exists()] == [
                "T__fake-model-1b__zero_shot__single_stage__casi_attr__test"]
    finally:
        casi._load.cache_clear()


def test_disallowed_host_in_a_config_fails_the_run_not_silently(tmp_path, monkeypatch):
    run_experiment = _load_script("run_experiment")
    _prepare(tmp_path, monkeypatch)
    try:
        cfg = config(tmp_path, "http://example.com:11434", prompting='["zero_shot"]', stages='["single_stage"]',
                     datasets='["casi_attr"]')
        code, _, err = run_main(run_experiment, [cfg, "--runs-dir", tmp_path / "runs"])
        assert code == 1 and "HostNotAllowed" in err
    finally:
        casi._load.cache_clear()


def test_config_errors_exit_with_code_2(tmp_path):
    run_experiment = _load_script("run_experiment")
    bad = tmp_path / "bad.toml"
    bad.write_text("[experiment]\nid = 'x'")
    code, _, err = run_main(run_experiment, [bad])
    assert code == 2 and "config error" in err


def test_smoke_test_script_against_the_fake_server():
    smoke = _load_script("smoke_test")
    with fake_ollama() as host:
        code, out, err = run_main(smoke, ["--model", "fake-model:1b", "--host", host])
        assert code == 0, err
        assert "quantization=Q4_K_M" in out and "valid: True" in out and "micro 1.00" in out
        code, out, _ = run_main(smoke, ["--model", "fake-model:1b", "--host", host, "--stage", "two_stage"])
        assert code == 0 and "stage 1 (free text)" in out
        code, out, _ = run_main(smoke, ["--model", "missing:1b", "--host", host])
        assert code == 1 and "FAILED" in out


def test_models_flag_replaces_the_config_models(tmp_path, monkeypatch):
    run_experiment = _load_script("run_experiment")
    _prepare(tmp_path, monkeypatch)
    try:
        with fake_ollama() as host:
            cfg = config(tmp_path, host, models='["missing:1b"]', prompting='["zero_shot"]', stages='["single_stage"]',
                         datasets='["casi_attr"]')
            code, out, err = run_main(run_experiment, [cfg, "--models", "fake-model:1b", "--runs-dir", tmp_path / "runs"])
            assert code == 0, err
            assert [p.name for p in (tmp_path / "runs").iterdir()] == ["T__fake-model-1b__zero_shot__single_stage__casi_attr__test"]
    finally:
        casi._load.cache_clear()


def test_smoke_test_with_a_claude_model_uses_the_made_up_note_only(monkeypatch):
    from types import SimpleNamespace

    from medext.backends.cloud import ClaudeBackend

    smoke = _load_script("smoke_test")
    answer = {"medications": [
        {"drug": d, "dose": [KNOWN[d][0]] if KNOWN[d][0] else [], "route": [KNOWN[d][1]] if KNOWN[d][1] else [],
         "frequency": [KNOWN[d][2]] if KNOWN[d][2] else [], "status": KNOWN[d][3]} for d in _find(smoke.NOTE)]}
    requests = []

    def create(**request):
        requests.append(request)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(answer))], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=900, output_tokens=120))

    fake_client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(ClaudeBackend, "_get_client", lambda self: fake_client)
    code, out, err = run_main(smoke, ["--claude-model", "claude-opus-5-5"])
    assert code == 0, err
    assert "claude: temperature=api default (not controllable on this model)" in out and "valid: True" in out
    assert "micro 1.00" in out
    (request,) = requests
    assert "temperature" not in request and request["max_tokens"] == 4096        # Opus 5.5 rejects temperature
    assert smoke.NOTE in request["messages"][-1]["content"]                       # the made-up note, nothing else
    # only the Claude model ran: no Ollama server was needed
    code, out, _ = run_main(smoke, ["--claude-model", "claude-sonnet-4-6", "--claude-thinking", "disabled"])
    assert code == 0 and requests[-1]["temperature"] == 0 and requests[-1]["extra_body"]["thinking"] == {"type": "disabled"}


def test_smoke_test_with_an_openai_model_sends_only_the_made_up_note(monkeypatch):
    smoke = _load_script("smoke_test")
    answer = {"medications": [
        {"drug": d, "dose": [KNOWN[d][0]] if KNOWN[d][0] else [], "route": [KNOWN[d][1]] if KNOWN[d][1] else [],
         "frequency": [KNOWN[d][2]] if KNOWN[d][2] else [], "status": KNOWN[d][3]} for d in _find(smoke.NOTE)]}
    sent = []

    def fake_post(url, headers, payload, timeout_s):
        sent.append((url, payload))
        return {"choices": [{"message": {"role": "assistant", "content": json.dumps(answer)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 100}}

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("medext.backends.openai_api._post_json", fake_post)
    code, out, err = run_main(smoke, ["--openai-model", "gpt-5.6"])
    assert code == 0, err
    assert "openai: temperature=api default (not controllable on this model)" in out and "seed=not sent" in out
    assert "valid: True" in out and "micro 1.00" in out
    ((url, payload),) = sent
    assert url == "https://api.openai.com/v1/chat/completions"
    assert "temperature" not in payload and payload["max_completion_tokens"] == 4096
    assert smoke.NOTE in payload["messages"][-1]["content"]                       # the made-up note, nothing else
    code, out, _ = run_main(smoke, ["--openai-model", "gpt-5.1", "--openai-reasoning-effort", "low"])
    assert code == 0 and sent[-1][1]["temperature"] == 0 and sent[-1][1]["reasoning_effort"] == "low"
