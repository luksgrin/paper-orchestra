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

"""Gemini backend: the SDK code formerly in utils/gemini_utils.py.

``google-genai`` is imported on first use, so this module imports cleanly
without it. This is one of only two modules allowed to import a provider SDK.
"""

import base64
import os
import threading
from typing import Any, Dict, Optional

from utils.common_utils import get_image_mime_type
from utils.llm.parsers import parse_gemini_json_results
from utils.llm.retry import _sleep, backoff_delay, call_with_retries, parse_response
from utils.llm.types import (
    CAP_IMAGE_GEN,
    CAP_IMAGE_IN,
    CAP_PDF,
    CAP_WEB_SEARCH,
    BackendUnavailableError,
    UsageLimitError,
    ImageRequest,
    LLMRequest,
    Part,
)

_genai_client = None
_genai_client_lock = threading.Lock()


def _import_genai():
    """Returns (genai, types), or raises a clear error if the SDK is missing."""
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError as e:
        raise BackendUnavailableError(
            "The 'gemini' backend needs the google-genai package, which is not "
            "installed. Install it with `uv sync --extra gemini` or "
            "`pip install 'paper-orchestra[gemini]'` (or `pip install google-genai`)."
        ) from e
    return genai, types


def get_genai_client():
    """Returns a shared Gemini client, creating it on first use.

    The client is created lazily so that Gemini credentials are only required
    when a Gemini model is actually called (e.g. OpenAI-only setups don't need
    them). Vertex AI takes precedence over GEMINI_API_KEY when both are set.
    """
    global _genai_client
    if _genai_client is None:
        genai, _ = _import_genai()
        with _genai_client_lock:
            if _genai_client is None:
                vertex_ai_project = os.getenv("VERTEX_AI_PROJECT")
                vertex_ai_location = os.getenv("VERTEX_AI_LOCATION")
                gemini_api_key = os.getenv("GEMINI_API_KEY")

                if vertex_ai_project and vertex_ai_location:
                    print(
                        f"Using Vertex AI configuration. Project: {vertex_ai_project}, Location: {vertex_ai_location}"
                    )
                    _genai_client = genai.Client(
                        vertexai=True,
                        project=vertex_ai_project,
                        location=vertex_ai_location,
                    )
                elif gemini_api_key:
                    print("Using Gemini API Key configuration.")
                    _genai_client = genai.Client(api_key=gemini_api_key)
                else:
                    raise ValueError(
                        "Either VERTEX_AI_PROJECT/VERTEX_AI_LOCATION or GEMINI_API_KEY"
                        " must be set to use Gemini models."
                    )
    return _genai_client


def is_non_retryable_gemini_error(e: Exception) -> bool:
    """Input-too-large / bad-request errors are not retried."""
    error_msg = str(e).lower()
    return (
        "maximum number of tokens allowed" in error_msg
        or "400 bad request" in error_msg
        or "code: 400" in error_msg
        or "400 invalid_argument" in error_msg
    )


def _generate_content(
    contents,
    model_name: str,
    generation_configs: dict,
    request: LLMRequest,
) -> Dict[str, Any]:
    """Sends SDK ``contents`` with retries; the body of the old
    ``call_gemini_with_contents``."""
    _, types = _import_genai()
    genai_client = get_genai_client()

    def attempt():
        response = genai_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(**generation_configs),
        )

        if not response or not hasattr(response, "text") or response.text is None:
            raise ValueError("Incomplete response from Gemini API or empty text")

        return parse_response(response.text, request, parse_gemini_json_results)

    result = call_with_retries(
        attempt,
        max_retries=request.max_retries,
        base_interval_sec=request.base_interval_sec,
        failure_message=lambda i, e: (
            f"Warning: Gemini API call failed on attempt {i + 1} of "
            f"{request.max_retries}. Error: {str(e)}"
        ),
        is_fatal=is_non_retryable_gemini_error,
        fatal_message="Detected input token count exceed. Not retrying.",
    )
    if result is None:
        return {"raw_response": None, "parsed_response": None}
    return result


def to_gemini_part(part: Part):
    """Translates a neutral Part into a ``google.genai`` ``types.Part``."""
    _, types = _import_genai()
    if part.kind == "text":
        return types.Part.from_text(text=part.text)
    if part.kind == "image":
        mime_type = part.mime_type
        if mime_type is None:
            mime_type = get_image_mime_type(part.path or "", default="image/png")
        return types.Part.from_bytes(data=part.read_bytes(), mime_type=mime_type)
    # pdf
    return types.Part.from_bytes(
        data=part.read_bytes(), mime_type=part.mime_type or "application/pdf"
    )


def to_gemini_config(request: LLMRequest) -> dict:
    """Builds the GenerateContentConfig kwargs for a request."""
    _, types = _import_genai()
    configs: Dict[str, Any] = {}
    if request.system is not None:
        configs["system_instruction"] = request.system
    if request.temperature is not None:
        configs["temperature"] = request.temperature
    if request.web_search:
        configs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    configs.update(request.extra_config)
    return configs


class GeminiBackend:
    name = "gemini"
    capabilities = {CAP_PDF, CAP_IMAGE_IN, CAP_WEB_SEARCH, CAP_IMAGE_GEN}
    default_parser = staticmethod(parse_gemini_json_results)

    def generate(self, request: LLMRequest, model: str) -> Dict[str, Any]:
        contents = [to_gemini_part(p) for p in request.parts]
        return _generate_content(
            contents=contents,
            model_name=model,
            generation_configs=to_gemini_config(request),
            request=request,
        )

    def generate_image(self, request: ImageRequest, model: str) -> Optional[str]:
        """Image generation; the body of the old ``generate_image_with_gemini``.

        Its retry rules differ from text calls and are kept as they were:
        errors are swallowed (None after the last attempt), and a response
        without image data moves straight to the next attempt with no wait.
        """
        _, types = _import_genai()
        genai_client = get_genai_client()
        generation_configs = dict(request.extra_config)
        if request.system is not None:
            generation_configs.setdefault("system_instruction", request.system)

        max_retries = request.max_retries
        for attempt in range(max_retries):
            try:
                config_args = {
                    "temperature": 0.7,
                    "candidate_count": 1,
                    "response_modalities": ["IMAGE"],
                    "image_config": types.ImageConfig(
                        aspect_ratio=request.aspect_ratio, image_size="1k"
                    ),
                }
                config_args.update(generation_configs)

                response = genai_client.models.generate_content(
                    model=model,
                    contents=[types.Part.from_text(text=request.prompt)],
                    config=types.GenerateContentConfig(**config_args),
                )
                if hasattr(response, "candidates") and response.candidates:
                    if (
                        len(response.candidates) > 0
                        and response.candidates[0].content
                        and response.candidates[0].content.parts
                    ):
                        for part in response.candidates[0].content.parts:
                            if part.inline_data:
                                return base64.b64encode(part.inline_data.data).decode(
                                    "utf-8"
                                )
            except UsageLimitError:
                raise
            except Exception as e:
                print(f"Warning: Gemini API image generation failed {e}.")
                if attempt + 1 == max_retries:
                    print(
                        f"Error: All {max_retries} retry attempts failed for image generation."
                    )
                    break

                delay = backoff_delay(attempt, request.base_interval_sec)
                print(f"Retrying in {delay} seconds...")
                if delay > 0:
                    _sleep(delay)

        return None


# --- Legacy function API, re-exported by utils/gemini_utils.py -------------


def call_gemini_with_contents(
    contents,
    model_name: str,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    result_parsing_func: callable = parse_gemini_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
):
    """Calls Gemini with SDK-native ``contents`` (legacy signature)."""
    request = LLMRequest(
        parts=[],
        parser=result_parsing_func,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
    )
    return _generate_content(
        contents=contents,
        model_name=model_name,
        generation_configs=generation_configs,
        request=request,
    )


def call_gemini_with_text_prompt(
    prompt: str,
    model_name: str,
    result_parsing_func: callable = parse_gemini_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
):
    _, types = _import_genai()
    return call_gemini_with_contents(
        contents=[types.Part(text=prompt)],
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
    )


def call_gemini_with_images(
    prompt: str,
    images: list,
    model_name: str,
    result_parsing_func: callable = parse_gemini_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
):
    contents = [to_gemini_part(Part.text_part(prompt))]
    contents += [to_gemini_part(Part.image(path)) for path in images]
    return call_gemini_with_contents(
        contents=contents,
        model_name=model_name,
        generation_configs=generation_configs,
        result_parsing_func=result_parsing_func,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
    )


def generate_image_with_gemini(
    model_name: str,
    prompt: str,
    aspect_ratio: str = "16:9",
    generation_configs: dict = None,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    save_path: str = None,
) -> str:
    """Directly calls Gemini for image generation and returns base64."""
    from utils.llm.api import generate_image

    return generate_image(
        prompt,
        model_name,
        aspect_ratio=aspect_ratio,
        save_path=save_path,
        backend="gemini",
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        extra_config=generation_configs,
    )
