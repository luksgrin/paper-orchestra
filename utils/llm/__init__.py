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

"""Provider interface: one call shape for every model call.

    from utils import llm
    response = llm.generate(
        llm.LLMRequest(parts=[llm.Part.text_part("...")], temperature=0.2),
        model=llm.ModelSpec("my-model", backend="gemini"),
    )
    response["parsed_response"]

Importing this package never imports a provider SDK; each backend imports
its SDK when it is first used.
"""

import os as _os

try:  # Load the repo's .env, as gemini_utils/openai_utils used to on import.
    import dotenv as _dotenv

    _dotenv.load_dotenv(_os.path.join(_os.path.dirname(__file__), "../../.env"))
except ImportError:  # pragma: no cover - python-dotenv is optional here
    pass

from utils.llm import cache
from utils.llm.api import (
    check_capabilities,
    generate,
    generate_image,
    max_concurrency,
    reset_stop,
    reset_usage_limit,
    resolve_backend,
    set_max_concurrency,
    stop_error,
    supports,
    usage_limit_error,
)
from utils.llm.cache import CACHE_DIR_ENV_VAR
from utils.llm.parsers import (
    identity_parse,
    parse_gemini_json_latex_response,
    parse_gemini_json_results,
    parse_gemini_latex_results,
    parse_openai_json_results,
)
from utils.llm.registry import (
    BACKEND_ENV_VAR,
    available_backends,
    get_backend,
    is_openai_model_name,
    register_backend,
    resolve_backend_name,
    unregister_backend,
)
from utils.llm.types import (
    ALL_CAPABILITIES,
    CAP_IMAGE_GEN,
    CAP_IMAGE_IN,
    CAP_PDF,
    CAP_WEB_SEARCH,
    Backend,
    BackendUnavailableError,
    CapabilityError,
    FatalBackendError,
    ImageRequest,
    LLMRequest,
    ModelSpec,
    Part,
    RequestRefusedError,
    RunStopError,
    UsageLimitError,
)

__all__ = [
    "ALL_CAPABILITIES",
    "CACHE_DIR_ENV_VAR",
    "UsageLimitError",
    "RunStopError",
    "RequestRefusedError",
    "FatalBackendError",
    "stop_error",
    "reset_stop",
    "cache",
    "reset_usage_limit",
    "usage_limit_error",
    "ModelSpec",
    "max_concurrency",
    "set_max_concurrency",
    "BACKEND_ENV_VAR",
    "Backend",
    "BackendUnavailableError",
    "CAP_IMAGE_GEN",
    "CAP_IMAGE_IN",
    "CAP_PDF",
    "CAP_WEB_SEARCH",
    "CapabilityError",
    "ImageRequest",
    "LLMRequest",
    "Part",
    "available_backends",
    "check_capabilities",
    "generate",
    "generate_image",
    "get_backend",
    "identity_parse",
    "is_openai_model_name",
    "parse_gemini_json_latex_response",
    "parse_gemini_json_results",
    "parse_gemini_latex_results",
    "parse_openai_json_results",
    "register_backend",
    "resolve_backend",
    "resolve_backend_name",
    "supports",
    "unregister_backend",
]
