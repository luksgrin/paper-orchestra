# Copyright 2026 luksgrin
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

"""The entry points agents call: ``generate``, ``generate_image``, ``supports``.

Both entry points consult the on-disk call cache (``utils.llm.cache``) when
``PAPER_ORCHESTRA_CACHE_DIR`` is set, and both stop the run cleanly on a
``RunStopError`` (a ``UsageLimitError`` or a ``FatalBackendError``): after
the first one, every later call fails fast.
Backend calls (not cache hits) pass through an optional concurrency cap
(``set_max_concurrency``, or a backend's ``default_max_concurrency``).
"""

import base64
import os
import threading
from typing import Any, Dict, Optional

from utils.llm import cache
from utils.llm.parsers import parse_gemini_json_results
from utils.llm.registry import get_backend, resolve_backend_name
from utils.llm.retry import parse_response
from utils.llm.types import (
    CAP_IMAGE_GEN,
    CAP_PDF,
    Backend,
    CapabilityError,
    ImageRequest,
    LLMRequest,
    RunStopError,
    UsageLimitError,
    split_model,
)

_stop_lock = threading.Lock()
_stop_error: Optional[RunStopError] = None


def _record_stop(error: RunStopError) -> None:
    global _stop_error
    with _stop_lock:
        if _stop_error is None:
            _stop_error = error


def _raise_if_stopped() -> None:
    error = _stop_error
    if error is not None:
        if isinstance(error, UsageLimitError):
            raise UsageLimitError(f"Usage limit reached earlier in this run: {error}")
        raise type(error)(f"The run was stopped earlier: {error}")


def stop_error() -> Optional[RunStopError]:
    """The first RunStopError (usage limit or fatal backend error) raised in
    this process since the last reset, or None."""
    return _stop_error


def usage_limit_error() -> Optional[UsageLimitError]:
    """The first UsageLimitError raised in this process since the last reset."""
    error = _stop_error
    return error if isinstance(error, UsageLimitError) else None


def reset_stop() -> None:
    global _stop_error
    with _stop_lock:
        _stop_error = None


reset_usage_limit = reset_stop  # the older name


# --- concurrency -------------------------------------------------------------

_concurrency_lock = threading.Lock()
_global_limit: Optional[int] = None
_global_semaphore: Optional[threading.BoundedSemaphore] = None
_backend_semaphores: Dict[str, threading.BoundedSemaphore] = {}


def set_max_concurrency(limit: Optional[int]) -> None:
    """Caps the number of simultaneous backend calls in this process.

    ``None`` removes the process-wide cap; each backend's own
    ``default_max_concurrency`` (if it declares one; the gemini and openai
    backends do not) then applies per backend. Cache hits are not counted.
    """
    global _global_limit, _global_semaphore
    if limit is not None and limit < 1:
        raise ValueError(f"max_concurrency must be at least 1, got {limit}.")
    with _concurrency_lock:
        if limit != _global_limit:
            _global_limit = limit
            _global_semaphore = threading.BoundedSemaphore(limit) if limit else None


def max_concurrency() -> Optional[int]:
    return _global_limit


def _semaphore_for(backend: Backend) -> Optional[threading.BoundedSemaphore]:
    if _global_semaphore is not None:
        return _global_semaphore
    limit = getattr(backend, "default_max_concurrency", None)
    if not limit:
        return None
    with _concurrency_lock:
        sem = _backend_semaphores.get(backend.name)
        if sem is None:
            sem = _backend_semaphores[backend.name] = threading.BoundedSemaphore(limit)
        return sem


class _Slot:
    def __init__(self, backend: Backend):
        self.sem = _semaphore_for(backend)

    def __enter__(self):
        if self.sem is not None:
            self.sem.acquire()

    def __exit__(self, *exc):
        if self.sem is not None:
            self.sem.release()


# --- resolution ---------------------------------------------------------------


def resolve_backend(model, backend: Optional[str] = None) -> Backend:
    """Returns the backend instance a call with this model would use.

    ``model`` may be a plain model name or a ``ModelSpec`` carrying its
    backend; an explicit ``backend`` argument wins over both.
    """
    name, backend = split_model(model, backend)
    return get_backend(resolve_backend_name(name, backend))


def supports(capability: str, model, backend: Optional[str] = None) -> bool:
    """True if the backend resolved for ``model`` has ``capability`` natively.

    Call sites with a historical fallback (e.g. sending a PDF as extracted
    text to backends without PDF input) use this to choose their request.
    """
    return capability in resolve_backend(model, backend).capabilities


def check_capabilities(backend: Backend, request: LLMRequest) -> None:
    missing = request.required_capabilities() - set(backend.capabilities)
    if CAP_PDF in missing and getattr(backend, "pdf_text_fallback", False):
        missing.discard(CAP_PDF)  # the backend sends the PDF's text instead
    if missing:
        raise CapabilityError(
            f"The {backend.name!r} backend does not support "
            f"{', '.join(sorted(missing))} (needed by this request). "
            f"Supported: {', '.join(sorted(backend.capabilities)) or 'text only'}. "
            "Choose another backend for this role in paper-orchestra.toml or "
            "with --backend."
        )


def _check_model(backend: Backend, model: str) -> None:
    if not model and getattr(backend, "requires_model", True):
        raise ValueError(
            f"The {backend.name!r} backend needs an explicit model name, but "
            'none was configured (an empty or "default" model means "the '
            "backend's own default\", which only agent-CLI backends have). Set "
            "the model for this role in paper-orchestra.toml or with the "
            "matching --*_model_name flag."
        )


def generate(
    request: LLMRequest, model, backend: Optional[str] = None
) -> Dict[str, Any]:
    """Runs one text-generation request.

    Returns ``{"raw_response": str, "parsed_response": Any}``. ``model`` is a
    model name or a ``ModelSpec``. The backend is ``backend`` if given, else
    the ModelSpec's, else the ``PAPER_ORCHESTRA_BACKEND`` environment variable,
    else the model-name heuristic.
    """
    model, backend = split_model(model, backend)
    backend_impl = get_backend(resolve_backend_name(model, backend))
    check_capabilities(backend_impl, request)
    _check_model(backend_impl, model)
    _raise_if_stopped()

    use_cache = cache.cache_dir() is not None
    if use_cache:
        fingerprint = cache.request_fingerprint(backend_impl.name, model, request)
        key = cache.fingerprint_key(fingerprint)
        occurrence = cache.next_occurrence(key)
        entry = cache.read_entry(key, occurrence)
        if entry is not None:
            default_parser = getattr(
                backend_impl, "default_parser", parse_gemini_json_results
            )
            try:
                return parse_response(entry["response"], request, default_parser)
            except AssertionError:
                pass  # The parser now rejects it: call the model again.

    try:
        with _Slot(backend_impl):
            _raise_if_stopped()
            result = backend_impl.generate(request, model)
    except RunStopError as e:
        _record_stop(e)
        raise

    if use_cache and result.get("raw_response") is not None:
        cache.write_entry(key, occurrence, fingerprint, result["raw_response"])
    return result


def generate_image(
    prompt: str,
    model,
    *,
    aspect_ratio: str = "16:9",
    system: Optional[str] = None,
    save_path: Optional[str] = None,
    backend: Optional[str] = None,
    max_retries: int = 5,
    base_interval_sec: float = 5,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Generates an image; returns it base64-encoded, or None on failure.

    Like the old ``generate_image_with_gemini``, failures are printed and
    swallowed (returning None). A backend without image generation raises
    ``CapabilityError`` instead, since that is a configuration problem.
    """
    model, backend = split_model(model, backend)
    backend_impl = get_backend(resolve_backend_name(model, backend))
    if CAP_IMAGE_GEN not in backend_impl.capabilities:
        raise CapabilityError(
            f"The {backend_impl.name!r} backend cannot generate images "
            f"(model {model!r}). Configure the [image] section of "
            "paper-orchestra.toml with a backend that can, or remove it."
        )
    _check_model(backend_impl, model)
    request = ImageRequest(
        prompt=prompt,
        system=system,
        aspect_ratio=aspect_ratio,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        extra_config=dict(extra_config or {}),
    )
    _raise_if_stopped()

    img_base64 = None
    use_cache = cache.cache_dir() is not None
    if use_cache:
        fingerprint = cache.image_request_fingerprint(backend_impl.name, model, request)
        key = cache.fingerprint_key(fingerprint)
        occurrence = cache.next_occurrence(key)
        entry = cache.read_entry(key, occurrence)
        if entry is not None:
            img_base64 = entry["response"]

    if img_base64 is None:
        try:
            with _Slot(backend_impl):
                _raise_if_stopped()
                img_base64 = backend_impl.generate_image(request, model)
        except RunStopError as e:
            _record_stop(e)
            raise
        if use_cache and img_base64:
            cache.write_entry(key, occurrence, fingerprint, img_base64)

    if img_base64 and save_path:
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as fh:
                fh.write(base64.b64decode(img_base64))
            print(f"Image for prompt '{prompt}' saved to {save_path}")
        except Exception as e:
            print(f"Warning: Failed to save image to {save_path}: {e}")

    return img_base64
