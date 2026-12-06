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

"""The one retry loop shared by the API backends.

Behavior is the loop that used to be duplicated in gemini_utils.py and
openai_utils.py: ``max_retries`` attempts, no wait after the first failure,
then ``base * 2**(attempt-1)`` seconds (5, 10, 20, ... with the default
base of 5), and the last error re-raised.
"""

import time
from typing import Any, Callable, Optional

from utils.llm.types import (
    LLMRequest,
    RequestRefusedError,
    RunStopError,
    UsageLimitError,
)


def backoff_delay(attempt: int, base_interval_sec: float) -> float:
    """Seconds to wait after failed attempt number ``attempt`` (0-based)."""
    return base_interval_sec * (2 ** (attempt - 1)) if attempt > 0 else 0


def _sleep(seconds: float) -> None:
    # Indirection so tests can patch utils.llm.retry._sleep.
    time.sleep(seconds)


def call_with_retries(
    attempt_fn: Callable[[], Any],
    *,
    max_retries: int,
    base_interval_sec: float,
    failure_message: Callable[[int, Exception], str],
    is_fatal: Optional[Callable[[Exception], bool]] = None,
    fatal_message: str = "",
):
    """Runs ``attempt_fn`` until it returns, retrying on any exception.

    ``failure_message(attempt, error)`` is printed after each failure.
    If ``is_fatal(error)`` is true the error is re-raised immediately.
    Returns ``None`` only when ``max_retries`` is 0 (kept from the old code).
    """
    for attempt in range(max_retries):
        try:
            return attempt_fn()
        except Exception as e:
            print(failure_message(attempt, e))

            if isinstance(e, UsageLimitError):
                print("Usage limit reached. Not retrying.")
                raise e
            if isinstance(e, RunStopError):
                print("Stopping: this cannot be fixed by retrying.")
                raise e
            if isinstance(e, RequestRefusedError):
                print(
                    "The request was refused; the same request would be again. Not retrying."
                )
                raise e

            if is_fatal is not None and is_fatal(e):
                print(fatal_message)
                raise e

            if attempt + 1 == max_retries:
                print(f"Error: All {max_retries} retry attempts failed.")
                raise e

            delay = backoff_delay(attempt, base_interval_sec)
            print(f"Retrying in {delay} seconds...")
            if delay > 0:
                _sleep(delay)

    print("Error: Exited retry loop unexpectedly.")
    return None


def parse_response(
    raw_response: str, request: LLMRequest, default_parser: Callable[[str], Any]
) -> dict:
    """Applies the request's parser and the not-None check.

    Raises AssertionError (with the raw response in the message, as before)
    when the parse is None and the request asks for a check, so the retry
    loop treats it as a failed attempt.
    """
    parser = request.parser if request.parser is not None else default_parser
    parsed_response = parser(raw_response)
    if request.check_parsed_response_not_none:
        assert parsed_response is not None, (
            f"Parsed response is None, Here is the raw response:\n{raw_response}"
        )
    return {"raw_response": raw_response, "parsed_response": parsed_response}
