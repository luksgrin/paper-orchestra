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

from utils.config import role_model
from utils import llm
from utils.llm import LLMRequest, Part

extract_title_system_prompt = """You are an expert bibliographic parser. You extract the full research paper title from messy citation text.

Rules:
1. Return only the title text: no authors, years, venues, labels or quotes.
2. Hyphens: remove a hyphen only if it clearly splits a single word at a line break (e.g., "Net- work" -> "Network"). Keep hyphens in compound words (e.g., "Text-to-Image", "Zero-shot").
3. Merged words: if spaces are missing between words (common in PDF extraction), split them (e.g., "Imagesearch" -> "Image search", "Transformerbased" -> "Transformer-based").

Output format: the title alone, on a single line, with nothing before or after it."""

extract_title_prompt_template = """=== CITATION TEXT ===
{citation_text}

=== TASK ===
Return the title of the cited paper."""


def extract_paper_title_from_citation(citation_text: str):
    instruction = extract_title_prompt_template.format(citation_text=citation_text)
    response_dict = llm.generate(
        LLMRequest(
            parts=[Part.text_part(instruction)],
            system=extract_title_system_prompt,
            check_parsed_response_not_none=False,
        ),
        model=role_model("fast"),
    )
    lines = (response_dict["raw_response"] or "").strip().splitlines()
    return lines[0].strip() if lines else ""
