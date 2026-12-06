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

"""The entry points agents call: ``generate``, ``generate_image``, ``supports``.

A later caching/retry wrapper belongs here, around ``backend.generate``:
everything that identifies a call (backend name, model, request) is
available in ``generate`` before the backend is invoked.
"""

import base64
import os
from typing import Any, Dict, Optional

from utils.llm.registry import get_backend, resolve_backend_name
from utils.llm.types import (
    CAP_IMAGE_GEN,
    Backend,
    CapabilityError,
    ImageRequest,
    LLMRequest,
)


def resolve_backend(model: str, backend: Optional[str] = None) -> Backend:
    """Returns the backend instance a call with this model would use."""
    return get_backend(resolve_backend_name(model, backend))


def supports(capability: str, model: str, backend: Optional[str] = None) -> bool:
    """True if the backend resolved for ``model`` has ``capability``.

    Call sites with a historical fallback (e.g. sending a PDF as extracted
    text to backends without PDF input) use this to choose their request.
    """
    return capability in resolve_backend(model, backend).capabilities


def check_capabilities(backend: Backend, request: LLMRequest) -> None:
    missing = request.required_capabilities() - set(backend.capabilities)
    if missing:
        raise CapabilityError(
            f"The {backend.name!r} backend does not support "
            f"{', '.join(sorted(missing))} (needed by this request). "
            f"Supported: {', '.join(sorted(backend.capabilities)) or 'text only'}. "
            "Choose another backend with --backend or PAPER_ORCHESTRA_BACKEND."
        )


def generate(
    request: LLMRequest, model: str, backend: Optional[str] = None
) -> Dict[str, Any]:
    """Runs one text-generation request.

    Returns ``{"raw_response": str, "parsed_response": Any}``. ``backend``
    names a registered backend; when omitted the ``PAPER_ORCHESTRA_BACKEND``
    environment variable and then the model-name heuristic decide.
    """
    backend_impl = resolve_backend(model, backend)
    check_capabilities(backend_impl, request)
    return backend_impl.generate(request, model)


def generate_image(
    prompt: str,
    model: str,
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
    backend_impl = resolve_backend(model, backend)
    if CAP_IMAGE_GEN not in backend_impl.capabilities:
        raise CapabilityError(
            f"The {backend_impl.name!r} backend cannot generate images "
            f"(model {model!r})."
        )
    request = ImageRequest(
        prompt=prompt,
        system=system,
        aspect_ratio=aspect_ratio,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        extra_config=dict(extra_config or {}),
    )
    img_base64 = backend_impl.generate_image(request, model)

    if img_base64 and save_path:
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as fh:
                fh.write(base64.b64decode(img_base64))
            print(f"Image for prompt '{prompt}' saved to {save_path}")
        except Exception as e:
            print(f"Warning: Failed to save image to {save_path}: {e}")

    return img_base64
