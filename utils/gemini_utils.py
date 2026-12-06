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

"""Compatibility shim. The Gemini code now lives in
utils/llm/backends/gemini_backend.py and the parsers in utils/llm/parsers.py;
new code should call ``utils.llm.generate``. Importing this module does not
import google-genai.
"""

import utils.llm  # noqa: F401  (loads .env, as this module used to)
from utils.llm.backends.gemini_backend import (  # noqa: F401
    call_gemini_with_contents,
    call_gemini_with_images,
    call_gemini_with_text_prompt,
    generate_image_with_gemini,
    get_genai_client,
)
from utils.llm.parsers import (  # noqa: F401
    parse_gemini_json_latex_response,
    parse_gemini_json_results,
    parse_gemini_latex_results,
)
