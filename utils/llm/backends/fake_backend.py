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

"""A scripted backend for tests. It records every request it receives."""

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

from utils.llm.parsers import parse_gemini_json_results
from utils.llm.retry import parse_response
from utils.llm.types import ALL_CAPABILITIES, ImageRequest, LLMRequest

Responder = Callable[[LLMRequest, str], str]


@dataclass
class RecordedCall:
    request: Union[LLMRequest, ImageRequest]
    model: str
    kind: str  # "text" | "image"


class FakeBackend:
    """Returns scripted responses.

    ``responses`` is either a list of raw response strings, consumed in
    order, or a function ``(request, model) -> raw response``. An item that
    is an Exception instance is raised instead of returned. ``images`` works
    the same for ``generate_image`` (base64 strings or None).
    """

    default_parser = staticmethod(parse_gemini_json_results)
    requires_model = False  # accepts "" (backend default), like agent CLIs

    def __init__(
        self,
        responses: Union[Iterable[Any], Responder, None] = None,
        images: Union[Iterable[Any], Callable[[ImageRequest, str], Any], None] = None,
        capabilities: Optional[Iterable[str]] = None,
        name: str = "fake",
    ):
        self.name = name
        self.capabilities = set(
            ALL_CAPABILITIES if capabilities is None else capabilities
        )
        self._responses = responses if callable(responses) else list(responses or [])
        self._images = images if callable(images) else list(images or [])
        self._lock = threading.Lock()
        self.calls: List[RecordedCall] = []

    @property
    def requests(self) -> List[LLMRequest]:
        return [c.request for c in self.calls if c.kind == "text"]

    def _next(self, script, request, model):
        if callable(script):
            item = script(request, model)
        else:
            if not script:
                raise AssertionError("FakeBackend ran out of scripted responses.")
            item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def generate(self, request: LLMRequest, model: str) -> Dict[str, Any]:
        with self._lock:
            self.calls.append(RecordedCall(request, model, "text"))
            raw = self._next(self._responses, request, model)
        return parse_response(raw, request, parse_gemini_json_results)

    def generate_image(self, request: ImageRequest, model: str) -> Optional[str]:
        with self._lock:
            self.calls.append(RecordedCall(request, model, "image"))
            return self._next(self._images, request, model)
