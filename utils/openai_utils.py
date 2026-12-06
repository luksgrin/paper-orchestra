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

"""Compatibility shim. The OpenAI code now lives in
utils/llm/backends/openai_backend.py and the parser in utils/llm/parsers.py;
new code should call ``utils.llm.generate``. Importing this module does not
import openai.
"""

import utils.llm  # noqa: F401  (loads .env, as this module used to)
from utils.llm.backends.openai_backend import (  # noqa: F401
    call_openai_models_with_content,
    call_openai_models_with_text_prompt,
    get_openai_client,
    get_openai_image_part_from_path,
)
from utils.llm.parsers import parse_openai_json_results  # noqa: F401
