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

"""Compatibility shim over ``utils.llm``.

Nothing in this repository imports it any more; it is kept so external
scripts using these names keep working. New code should build an
``LLMRequest`` and call ``utils.llm.generate``.
"""

from typing import Any, Callable, Dict, Optional

from utils import llm
from utils.llm import Part
from utils.llm.parsers import (
    identity_parse,
    parse_gemini_json_results,
    parse_openai_json_results,
)


def get_llm_parser(model_name: str, return_json: bool = True) -> Callable:
    if not return_json:
        return identity_parse

    if llm.is_openai_model_name(model_name):
        return parse_openai_json_results
    else:
        return parse_gemini_json_results


def _request_from_configs(
    parts,
    generation_configs: Optional[Dict[str, Any]],
    parser: Optional[Callable],
    check_parsed_response_not_none: bool,
) -> llm.LLMRequest:
    configs = dict(generation_configs or {})
    system = configs.pop("system_instruction", None)
    temperature = configs.pop("temperature", None)
    return llm.LLMRequest(
        parts=parts,
        system=system,
        temperature=temperature,
        parser=parser,
        check_parsed_response_not_none=check_parsed_response_not_none,
        extra_config=configs,
    )


def _parser_for(result_parsing_func, return_json):
    # None lets the backend pick its default JSON parser, which is what
    # get_llm_parser did for return_json=True.
    if result_parsing_func is not None:
        return result_parsing_func
    return None if return_json else identity_parse


def call_llm_with_text_prompt(
    prompt: str,
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    request = _request_from_configs(
        [Part.text_part(prompt)],
        generation_configs,
        _parser_for(result_parsing_func, return_json),
        check_parsed_response_not_none,
    )
    return llm.generate(request, model_name)


def call_llm_with_images(
    prompt: str,
    images: list,
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    request = _request_from_configs(
        [Part.text_part(prompt)] + [Part.image(path) for path in images],
        generation_configs,
        _parser_for(result_parsing_func, return_json),
        check_parsed_response_not_none,
    )
    return llm.generate(request, model_name)


def call_llm_with_pdf(
    pdf_path: str,
    prompt: str,
    model_name: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.7,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Sends the PDF itself where the backend accepts PDFs, else its text."""
    parser = _parser_for(result_parsing_func, return_json)
    if llm.supports(llm.CAP_PDF, model_name):
        request = llm.LLMRequest(
            parts=[Part.pdf(pdf_path), Part.text_part(prompt)],
            system=system_instruction,
            temperature=temperature,
            parser=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )
    else:
        from utils.pdf_utils import load_paper

        paper_text = load_paper(pdf_path, min_size=100)
        request = llm.LLMRequest(
            parts=[
                Part.text_part(f"Paper Content:\n{paper_text}\n\nTask:\n{prompt}")
            ],
            system=system_instruction,
            parser=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )
    return llm.generate(request, model_name)
