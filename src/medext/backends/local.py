# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Calls a model served by Ollama on this machine (localhost only), with output
#               constrained to the schema.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (model backends) (the six local models, E1/E2).
# ==================================================================================================
"""Local backend: Ollama on localhost (SPEC.md §4, hard rule 2).

Used for the small models, Llama 3.1 8B, and later the quantized fine-tuned model. Only talks to hosts in
`allowed_hosts` (default: this machine), never follows redirects, and ignores proxy environment variables, so a
corporate proxy cannot silently carry note text off the machine.

Decoding: `temperature=0`, fixed seed, no sampling. Ollama's `format` field takes a JSON Schema and constrains the
output to it (we pass the schema generated from `medext.schema`, D8). `think` is omitted by default: all in-scope
models are non-reasoning models, and newer Ollama versions reject `think` for models that don't support it. Set
`think=False` only for a reasoning model.

Latency is wall clock per call. The first call of a run also loads the model; `meta["load_duration_s"]` says how
much of the latency that was, so speed profiling (E8) can subtract it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from medext.backends.base import BackendError, ExtractConfig, GenerationResult, Message

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "::1")

Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]  # (url, JSON payload, timeout_s) -> JSON


class HostNotAllowed(ValueError):
    """The configured host is not in `allowed_hosts` (hard rule 2)."""


def check_host(url: str, allowed_hosts: Sequence[str]) -> str:
    """Return the URL's hostname if it is allowed; raise `HostNotAllowed` otherwise."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HostNotAllowed(f"not a valid http(s) URL: {url!r}")
    host = parsed.hostname.lower()
    if host not in {h.lower() for h in allowed_hosts}:
        raise HostNotAllowed(
            f"host {host!r} is not in allowed_hosts {list(allowed_hosts)}; the local backend never contacts other hosts"
        )
    return host


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: D102 - refuse to follow redirects to other hosts
        return None


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", "")
        except Exception:  # noqa: BLE001 - best effort only
            pass
        raise BackendError(f"HTTP {e.code} from {url}: {detail or e.reason}") from e
    except urllib.error.URLError as e:
        raise BackendError(
            f"cannot reach {url} ({e.reason}). Is the server running? For Ollama: `ollama serve`."
        ) from e
    except TimeoutError as e:
        raise BackendError(f"timed out after {timeout_s:.0f}s waiting for {url}") from e


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        model: str,
        *,
        host: str = DEFAULT_HOST,
        allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        timeout_s: float = 900.0,
        think: bool | None = None,
        keep_alive: str = "30m",
        transport: Transport | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.allowed_hosts = tuple(allowed_hosts)
        check_host(self.host, self.allowed_hosts)  # fail at construction, before any request
        self.timeout_s = timeout_s
        self.think = think
        self.keep_alive = keep_alive
        self._transport: Transport = transport or _http_post_json
        self._described: dict[str, Any] | None = None

    # -- one model call -------------------------------------------------------------------------------

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: dict[str, Any] | None,
        config: ExtractConfig,
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0,
                "seed": config.seed,
                "num_ctx": config.num_ctx,
                "num_predict": config.max_tokens,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema
        if self.think is not None:
            payload["think"] = self.think

        start = time.perf_counter()
        response = self._transport(f"{self.host}/api/chat", payload, self.timeout_s)
        latency_s = time.perf_counter() - start

        try:
            text = response["message"]["content"]
        except (KeyError, TypeError) as e:
            raise BackendError(f"unexpected response from Ollama (no message content): keys={list(response)}") from e
        if not isinstance(text, str):
            raise BackendError("unexpected response from Ollama: message content is not a string")

        done_reason = response.get("done_reason")
        load_ns = response.get("load_duration")
        return GenerationResult(
            text=text,
            latency_s=latency_s,
            prompt_tokens=response.get("prompt_eval_count"),
            completion_tokens=response.get("eval_count"),
            truncated=done_reason == "length",
            meta={
                "done_reason": done_reason,
                "load_duration_s": load_ns / 1e9 if isinstance(load_ns, (int, float)) else None,
                "context_limit": config.num_ctx,
            },
        )

    # -- run metadata ---------------------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        """Model facts for the run metadata. Asks the server once (`/api/show`); fails if the model is missing."""
        if self._described is None:
            # Both keys: older servers expect "name", newer ones "model".
            info = self._transport(
                f"{self.host}/api/show", {"model": self.model, "name": self.model}, self.timeout_s
            )
            details = info.get("details") or {}
            self._described = {
                "system": self.name,
                "model": self.model,
                "quantization": details.get("quantization_level"),
                "parameter_size": details.get("parameter_size"),
                "family": details.get("family"),
                "host": self.host,
                "think": self.think,
            }
        return dict(self._described)
