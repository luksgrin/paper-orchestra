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

"""Backend registry and backend resolution."""

import os
import threading
from typing import Callable, Dict, List, Optional, Union

from utils.llm.types import Backend

BACKEND_ENV_VAR = "PAPER_ORCHESTRA_BACKEND"

_lock = threading.Lock()
_factories: Dict[str, Callable[[], Backend]] = {}
_instances: Dict[str, Backend] = {}


def register_backend(name: str, backend: Union[Backend, Callable[[], Backend]]) -> None:
    """Registers a backend instance, or a zero-argument factory for one.

    Registering an existing name replaces it (tests use this to install a
    fake backend).
    """
    with _lock:
        _instances.pop(name, None)
        is_factory = isinstance(backend, type) or (
            callable(backend) and not hasattr(backend, "generate")
        )
        if is_factory:
            _factories[name] = backend
        else:
            _factories[name] = lambda b=backend: b


def unregister_backend(name: str) -> None:
    with _lock:
        _factories.pop(name, None)
        _instances.pop(name, None)


def available_backends() -> List[str]:
    with _lock:
        return sorted(_factories)


def get_backend(name: str) -> Backend:
    """Returns the (shared) instance for a registered backend name."""
    with _lock:
        if name in _instances:
            return _instances[name]
        factory = _factories.get(name)
        if factory is None:
            raise ValueError(
                f"Unknown LLM backend {name!r}. Available backends: "
                f"{', '.join(sorted(_factories))}."
            )
        instance = factory()
        _instances[name] = instance
        return instance


def is_openai_model_name(model: str) -> bool:
    """The historical routing rule: OpenAI if the name has gpt/o1/o3."""
    model_lower = model.lower()
    return "gpt" in model_lower or "o1" in model_lower or "o3" in model_lower


def resolve_backend_name(model: str, backend: Optional[str] = None) -> str:
    """Picks the backend for a call.

    Order: the explicit ``backend`` argument, then the
    ``PAPER_ORCHESTRA_BACKEND`` environment variable, then the model-name
    heuristic the code used before backends existed (``gpt``/``o1``/``o3``
    -> openai, anything else -> gemini).
    """
    if backend:
        return backend
    env_backend = os.environ.get(BACKEND_ENV_VAR, "").strip()
    if env_backend:
        return env_backend
    return "openai" if is_openai_model_name(model) else "gemini"


def _gemini_factory() -> Backend:
    from utils.llm.backends.gemini_backend import GeminiBackend

    return GeminiBackend()


def _openai_factory() -> Backend:
    from utils.llm.backends.openai_backend import OpenAIBackend

    return OpenAIBackend()


def _claude_code_factory() -> Backend:
    from utils.llm.backends.claude_code_backend import ClaudeCodeBackend

    return ClaudeCodeBackend()


def _opencode_factory() -> Backend:
    from utils.llm.backends.opencode_backend import OpenCodeBackend

    return OpenCodeBackend()


def _codex_factory() -> Backend:
    from utils.llm.backends.codex_backend import CodexBackend

    return CodexBackend()


register_backend("gemini", _gemini_factory)
register_backend("openai", _openai_factory)
# Agent-CLI backends: importing them never needs the CLI; a missing binary is
# reported when the first call is made.
register_backend("claude-code", _claude_code_factory)
register_backend("opencode", _opencode_factory)
register_backend("codex", _codex_factory)
