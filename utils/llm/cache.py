# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""On-disk cache of successful model calls, for resuming interrupted runs.

Enabled only when ``PAPER_ORCHESTRA_CACHE_DIR`` is set (the CLI sets it to
``<output_dir>/.llm_cache``); otherwise every function here is a no-op.

Layout: one JSON file per call, ``<cache_dir>/<key[:2]>/<key>-<n>.json``.

* ``key`` is a SHA-256 over the backend name, the model and the request
  content: each part's kind, text, MIME type and file bytes (not the file
  path), the system text, temperature, web_search and extra_config. The
  parser and the transport settings (max_retries, base_interval_sec) are
  not part of it.
* ``n`` is the occurrence number: the n-th identical request made in this
  run session. Several call sites send the same request more than once on
  purpose and rely on getting different samples (the AgentReview ensemble
  sends three identical review requests; literature discovery retries an
  identical search when it found nothing; a plotting critic round can
  regenerate from an unchanged description). Numbering occurrences keeps
  those calls distinct, and a resumed run, which makes the same requests in
  the same order, replays them one for one. Counters start from zero at
  each ``start_session()`` (the pipeline calls it once per run), and keep
  counting within a session, so a stage retried in the same process gets
  fresh samples rather than the answers that made it fail.

Files hold the raw response only; the caller's parser runs again on a hit.
Writes go to a temporary file in the same directory and are renamed into
place, so concurrent writers (threads or processes) never leave a partial
file; if two write the same entry, either complete copy wins.
"""

import hashlib
import json
import os
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Optional

from utils.llm.types import ImageRequest, LLMRequest

CACHE_DIR_ENV_VAR = "PAPER_ORCHESTRA_CACHE_DIR"
CACHE_FORMAT_VERSION = 1

_lock = threading.Lock()
_occurrences: Dict[str, int] = {}


def cache_dir() -> Optional[str]:
    value = os.environ.get(CACHE_DIR_ENV_VAR, "").strip()
    return value or None


def start_session() -> None:
    """Restarts occurrence numbering (call once at the start of a run)."""
    with _lock:
        _occurrences.clear()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def request_fingerprint(backend: str, model: str, request: LLMRequest) -> dict:
    """The request content that identifies a text call."""
    parts = []
    for part in request.parts:
        entry = {"kind": part.kind, "mime_type": part.mime_type}
        if part.kind == "text":
            entry["text"] = part.text
        else:
            entry["sha256"] = _sha256(part.read_bytes())
        parts.append(entry)
    return {
        "type": "text",
        "backend": backend,
        "model": model,
        "parts": parts,
        "system": request.system,
        "temperature": request.temperature,
        "web_search": request.web_search,
        "extra_config": dict(request.extra_config),
    }


def image_request_fingerprint(backend: str, model: str, request: ImageRequest) -> dict:
    return {
        "type": "image",
        "backend": backend,
        "model": model,
        "prompt": request.prompt,
        "system": request.system,
        "aspect_ratio": request.aspect_ratio,
        "extra_config": dict(request.extra_config),
    }


def fingerprint_key(fingerprint: dict) -> str:
    return _sha256(
        _canonical({"v": CACHE_FORMAT_VERSION, **fingerprint}).encode("utf-8")
    )


def next_occurrence(key: str) -> int:
    with _lock:
        n = _occurrences.get(key, 0)
        _occurrences[key] = n + 1
        return n


def _entry_path(directory: str, key: str, occurrence: int) -> str:
    return os.path.join(directory, key[:2], f"{key}-{occurrence}.json")


def read_entry(key: str, occurrence: int) -> Optional[dict]:
    directory = cache_dir()
    if directory is None:
        return None
    path = _entry_path(directory, key, occurrence)
    try:
        with open(path, "r", encoding="utf-8") as f:
            entry = json.load(f)
    except (OSError, ValueError):
        return None
    if entry.get("version") != CACHE_FORMAT_VERSION:
        return None
    return entry


def atomic_write_json(path: str, payload: Any) -> None:
    """Writes JSON to ``path`` via a temp file and an atomic rename."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(path), prefix=".tmp-", suffix=".json"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def write_entry(key: str, occurrence: int, fingerprint: dict, response: Any) -> None:
    directory = cache_dir()
    if directory is None:
        return
    meta = {
        k: v for k, v in fingerprint.items() if k in ("type", "backend", "model")
    }
    atomic_write_json(
        _entry_path(directory, key, occurrence),
        {
            "version": CACHE_FORMAT_VERSION,
            **meta,
            "key": key,
            "occurrence": occurrence,
            "created_at": time.time(),
            "response": response,
        },
    )


def memoize_json(namespace: str, key_obj: Any, compute: Callable[[], Any]) -> Any:
    """Caches a JSON-serializable result of ``compute`` (e.g. a Semantic
    Scholar lookup) under the cache dir. ``None`` results are not stored.
    Without a cache dir this just calls ``compute``."""
    directory = cache_dir()
    if directory is None:
        return compute()
    key = _sha256(_canonical({"v": CACHE_FORMAT_VERSION, "key": key_obj}).encode())
    path = os.path.join(directory, namespace, key[:2], f"{key}.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["value"]
    except (OSError, ValueError, KeyError):
        pass
    value = compute()
    if value is not None:
        atomic_write_json(path, {"version": CACHE_FORMAT_VERSION, "value": value})
    return value
