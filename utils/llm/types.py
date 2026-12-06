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

"""Backend-neutral request types for every model call in the pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Set

# Capability names a backend can declare.
CAP_PDF = "pdf"  # accepts PDF file parts natively
CAP_IMAGE_IN = "image_in"  # accepts image file parts
CAP_WEB_SEARCH = "web_search"  # can ground the answer with a web search tool
CAP_IMAGE_GEN = "image_gen"  # can generate images (see generate_image)

ALL_CAPABILITIES = frozenset({CAP_PDF, CAP_IMAGE_IN, CAP_WEB_SEARCH, CAP_IMAGE_GEN})


class CapabilityError(RuntimeError):
    """A request needs a capability the selected backend does not have."""


class BackendUnavailableError(ImportError):
    """The SDK a backend needs is not installed."""


class ModelSpec(str):
    """A model name that also carries the backend to use for it.

    It *is* the model-name string (so code that prints, compares or tests
    model names keeps working unchanged) plus a ``backend`` attribute, which
    ``generate``/``generate_image`` honor. The pipeline resolves each role
    from the configuration into a ModelSpec once and passes it down. An empty
    model name means "the backend's own default model". Picklable, so it
    crosses into worker processes.
    """

    backend: Optional[str]

    def __new__(cls, model: str, backend: Optional[str] = None):
        obj = super().__new__(cls, model or "")
        obj.backend = backend or None
        return obj

    def __reduce__(self):
        return (ModelSpec, (str(self), self.backend))

    def __repr__(self) -> str:
        return f"ModelSpec({str(self)!r}, backend={self.backend!r})"

    @property
    def model(self) -> str:
        return str(self)


def split_model(model, backend: Optional[str] = None):
    """(model name, explicit backend or None) for a str or ModelSpec."""
    if backend is None:
        backend = getattr(model, "backend", None)
    return ("" if model is None else str(model)), backend


class RunStopError(RuntimeError):
    """The run must stop now: retrying, or making more calls, cannot help.

    Never retried. Once one is raised by a backend, every later
    ``utils.llm.generate`` call in the process fails fast with an error of
    the same type (until ``reset_stop()``), so agents that swallow
    exceptions wind down quickly and the pipeline stops the run cleanly,
    marking the stage interrupted so it can be resumed after the cause is
    fixed. ``reason`` is a short machine-readable kind.
    """

    reason = "stop"


class RequestRefusedError(RuntimeError):
    """The model provider refused this particular request (e.g. a safety or
    usage-policy filter flagged the prompt).

    Not retried: sending the identical request again gets the same answer.
    Unlike a ``RunStopError`` it does not stop the run, since other requests
    may be fine; the fix is to change the prompt that was refused.
    """


class UsageLimitError(RunStopError):
    """The backend hit a usage limit or quota; waiting, not retrying, helps.

    Backends raise it for conditions such as a subscription usage cap.
    """

    reason = "usage_limit"


class FatalBackendError(RunStopError):
    """A configuration or login problem the user has to fix, e.g. an
    agent CLI that is not logged in or not installed, or a model the
    backend does not know."""

    reason = "fatal"


@dataclass(frozen=True)
class Part:
    """One piece of a prompt: text, or a file given by path or by bytes.

    Use the constructors ``Part.text_part``, ``Part.image`` and ``Part.pdf``.
    For a file, ``path`` is preferred over ``data``: backends that read files
    themselves (agent CLIs) can then use the path directly. ``mime_type`` may
    be left ``None`` for images given by path; each backend then derives it
    from the extension with its own default (as the old code did).
    """

    kind: str  # "text" | "image" | "pdf"
    text: Optional[str] = None
    path: Optional[str] = None
    data: Optional[bytes] = field(default=None, repr=False)
    mime_type: Optional[str] = None

    def __post_init__(self):
        if self.kind not in ("text", "image", "pdf"):
            raise ValueError(f"Unknown Part kind: {self.kind!r}")
        # A text part with text=None is tolerated: call sites pass the result
        # of load_md_file, which is None for a missing file, and the old code
        # forwarded that to the SDK unchanged.
        if self.kind != "text" and (self.path is None) == (self.data is None):
            raise ValueError("A file Part needs exactly one of path or data.")

    @classmethod
    def text_part(cls, text: str) -> "Part":
        return cls(kind="text", text=text)

    @classmethod
    def image(
        cls,
        path: Optional[str] = None,
        *,
        data: Optional[bytes] = None,
        mime_type: Optional[str] = None,
    ) -> "Part":
        return cls(kind="image", path=path, data=data, mime_type=mime_type)

    @classmethod
    def pdf(cls, path: Optional[str] = None, *, data: Optional[bytes] = None) -> "Part":
        return cls(kind="pdf", path=path, data=data, mime_type="application/pdf")

    @property
    def is_file(self) -> bool:
        return self.kind != "text"

    def read_bytes(self) -> bytes:
        """Returns the file content (reads ``path`` if no bytes were given)."""
        if self.data is not None:
            return self.data
        with open(self.path, "rb") as f:
            return f.read()

    def display_name(self) -> str:
        if self.path:
            return os.path.basename(self.path)
        return f"<{self.kind} bytes>"


@dataclass
class LLMRequest:
    """A single text-generation request.

    Fields:
      parts: the user content, in order.
      system: system instruction. ``None`` means none is sent. Note that many
        call sites deliberately put their system prompt in a leading text part
        instead (inherited behavior); that is kept as is.
      temperature: sampling temperature, ``None`` for the backend default.
        The OpenAI backend ignores it (as the old code did).
      web_search: allow the model to ground its answer with web search.
      parser: maps the raw response text to ``parsed_response``. ``None``
        selects the backend's default JSON parser (Gemini and OpenAI have
        slightly different ones, kept from the old code).
      check_parsed_response_not_none: treat a ``None`` parse as a failure
        (retried like any other error).
      max_retries, base_interval_sec: transport retry settings. They do not
        change the answer and should be excluded from any cache key.
      extra_config: backend-specific passthrough used only by the legacy
        compatibility shims (e.g. raw Gemini config keys). Agents leave it
        empty.
    """

    parts: List[Part]
    system: Optional[str] = None
    temperature: Optional[float] = None
    web_search: bool = False
    parser: Optional[Callable[[str], Any]] = None
    check_parsed_response_not_none: bool = True
    max_retries: int = 5
    base_interval_sec: float = 5
    extra_config: Mapping[str, Any] = field(default_factory=dict)

    def required_capabilities(self) -> Set[str]:
        caps = set()
        for part in self.parts:
            if part.kind == "pdf":
                caps.add(CAP_PDF)
            elif part.kind == "image":
                caps.add(CAP_IMAGE_IN)
        if self.web_search:
            caps.add(CAP_WEB_SEARCH)
        return caps


@dataclass
class ImageRequest:
    """An image-generation request. Backends return base64 image data or None."""

    prompt: str
    system: Optional[str] = None
    aspect_ratio: str = "16:9"
    max_retries: int = 5
    base_interval_sec: float = 5
    extra_config: Mapping[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    """What every backend implements.

    ``generate`` returns ``{"raw_response": str, "parsed_response": Any}``
    and raises on failure after its own retries. ``generate_image`` is only
    called when ``"image_gen"`` is in ``capabilities``.
    """

    name: str
    capabilities: Set[str]

    def generate(self, request: LLMRequest, model: str) -> Dict[str, Any]: ...

    def generate_image(self, request: ImageRequest, model: str) -> Optional[str]: ...
