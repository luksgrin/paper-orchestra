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

"""OpenAI backend: the SDK code formerly in utils/openai_utils.py.

``openai`` is imported on first use, so this module imports cleanly without
it. This is one of only two modules allowed to import a provider SDK.

Kept from the old routing in llm_backend_utils.py: ``temperature`` is not
sent, the system text becomes a ``system`` message (``developer`` for
o1/o3 models), and images go as base64 data URLs. This backend has no PDF
input; call sites that historically sent OpenAI extracted text instead of a
PDF still do so themselves (see ``utils.llm.supports``).
"""

import base64
import os
import threading
from typing import Any, Dict, List, Optional

from utils.common_utils import get_image_mime_type
from utils.llm.parsers import parse_openai_json_results
from utils.llm.retry import call_with_retries, parse_response
from utils.llm.types import (
    CAP_IMAGE_IN,
    BackendUnavailableError,
    CapabilityError,
    ImageRequest,
    LLMRequest,
    Part,
)

_openai_client = None
_openai_client_lock = threading.Lock()


def _import_openai_client_class():
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:
        raise BackendUnavailableError(
            "The 'openai' backend needs the openai package, which is not "
            "installed. Install it with `uv sync --extra openai` or "
            "`pip install 'paper-orchestra[openai]'` (or `pip install openai`)."
        ) from e
    return OpenAI


def get_openai_client():
    """Returns a shared OpenAI client, creating it on first use.

    The client is created lazily so that OPENAI_API_KEY is only required when
    an OpenAI model is actually called (e.g. Gemini-only setups don't need it).
    """
    global _openai_client
    if _openai_client is None:
        OpenAI = _import_openai_client_class()
        with _openai_client_lock:
            if _openai_client is None:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OPENAI_API_KEY must be set to use OpenAI models.")
                _openai_client = OpenAI(api_key=openai_api_key)
    return _openai_client


def _chat_completion(
    content: List[Any],
    model_name: str,
    generation_configs: dict,
    system_prompt: Optional[str],
    request: LLMRequest,
) -> Dict[str, Any]:
    """Sends one user message with retries; the body of the old
    ``call_openai_models_with_content``."""
    openai_client = get_openai_client()

    def attempt():
        messages = []
        if system_prompt:
            role = "developer" if model_name.startswith(("o1", "o3")) else "system"
            messages.append({"role": role, "content": system_prompt})

        messages.append({"role": "user", "content": content})

        response = openai_client.chat.completions.create(
            model=model_name,
            messages=messages,
            **generation_configs,
        )
        raw_response = response.choices[0].message.content
        return parse_response(raw_response, request, parse_openai_json_results)

    result = call_with_retries(
        attempt,
        max_retries=request.max_retries,
        base_interval_sec=request.base_interval_sec,
        failure_message=lambda i, e: (
            f"Warning: OpenAI API call (model={model_name}) failed on attempt "
            f"{i + 1} of {request.max_retries}. Error: {e}"
        ),
    )
    if result is None:
        return {"raw_response": None, "parsed_response": None}
    return result


def image_content_from_bytes(data: bytes, mime_type: str) -> dict:
    base64_image = base64.b64encode(data).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:{mime_type};base64,{base64_image}",
        },
    }


def get_openai_image_part_from_path(image_path: str):
    with open(image_path, "rb") as image_file:
        data = image_file.read()
    mime_type = get_image_mime_type(image_path, default="image/jpeg")
    return [image_content_from_bytes(data, mime_type)]


def to_openai_content(part: Part) -> dict:
    """Translates a neutral Part into one chat-completions content item."""
    if part.kind == "text":
        return {"type": "text", "text": part.text}
    if part.kind == "image":
        mime_type = part.mime_type
        if mime_type is None:
            mime_type = get_image_mime_type(part.path or "", default="image/jpeg")
        return image_content_from_bytes(part.read_bytes(), mime_type)
    # PDF: this backend has no PDF input, so it sends the extracted text,
    # clearly delimited (the same extraction the autoraters always used).
    return {"type": "text", "text": pdf_part_as_text(part)}


def pdf_part_as_text(part: Part) -> str:
    from utils.pdf_utils import load_paper

    if part.path is not None:
        text = load_paper(part.path, min_size=100)
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "document.pdf")
            with open(path, "wb") as f:
                f.write(part.data)
            text = load_paper(path, min_size=100)
    name = part.display_name()
    return (
        f"--- BEGIN PDF {name} (text extracted from the PDF) ---\n"
        f"{text}\n"
        f"--- END PDF {name} ---"
    )


class OpenAIBackend:
    name = "openai"
    capabilities = {CAP_IMAGE_IN}
    # PDF parts are accepted and sent as their extracted text (not "pdf" in
    # capabilities, so llm.supports("pdf", ...) still reports no native PDF
    # input and the autoraters keep their own text-based requests).
    pdf_text_fallback = True
    default_parser = staticmethod(parse_openai_json_results)

    def generate(self, request: LLMRequest, model: str) -> Dict[str, Any]:
        if request.web_search:
            raise CapabilityError("The 'openai' backend does not support web_search.")
        content = [to_openai_content(p) for p in request.parts]
        # temperature is deliberately not sent (kept from llm_backend_utils).
        generation_configs = {
            k: v
            for k, v in request.extra_config.items()
            if k not in ("temperature", "system_instruction")
        }
        return _chat_completion(
            content=content,
            model_name=model,
            generation_configs=generation_configs,
            system_prompt=request.system,
            request=request,
        )

    def generate_image(self, request: ImageRequest, model: str) -> Optional[str]:
        raise CapabilityError("The 'openai' backend cannot generate images.")


# --- Legacy function API, re-exported by utils/openai_utils.py -------------


def call_openai_models_with_content(
    content: list,
    model_name: str,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    result_parsing_func: callable = parse_openai_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    system_prompt: str = None,
):
    request = LLMRequest(
        parts=[],
        parser=result_parsing_func,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
    )
    return _chat_completion(
        content=content,
        model_name=model_name,
        generation_configs=generation_configs,
        system_prompt=system_prompt,
        request=request,
    )


def call_openai_models_with_text_prompt(
    prompt: str,
    model_name: str,
    result_parsing_func: callable = parse_openai_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    system_prompt: str = None,
):
    return call_openai_models_with_content(
        content=[{"type": "text", "text": prompt}],
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        system_prompt=system_prompt,
    )
