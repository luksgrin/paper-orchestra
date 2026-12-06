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

"""A fake process runner for the agent-CLI backends (no CLI is ever started)."""

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Union

from utils.llm.backends.agent_cli import ProcessResult

AGENT_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "agent_cli")


def fixture_text(name: str) -> str:
    with open(os.path.join(AGENT_FIXTURES, name), encoding="utf-8") as fh:
        return fh.read()


def claude_result(text: Optional[str], **fields) -> str:
    """A minimal stream-json transcript ending in a result event."""
    event = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "session_id": "11111111-2222-3333-4444-555555555555",
        "permission_denials": [],
    }
    event.update(fields)
    init = {"type": "system", "subtype": "init", "tools": ["Read"]}
    return json.dumps(init) + "\n" + json.dumps(event) + "\n"


def opencode_text(text: str, session: str = "ses_test") -> str:
    events = [
        {"type": "step_start", "sessionID": session, "part": {"type": "step-start"}},
        {"type": "text", "sessionID": session, "part": {"type": "text", "text": text}},
        {
            "type": "step_finish",
            "sessionID": session,
            "part": {"type": "step-finish", "reason": "stop"},
        },
    ]
    return "".join(json.dumps(e) + "\n" for e in events)


def codex_text(text: str) -> str:
    events = [
        {"type": "thread.started", "thread_id": "0199a213-81c0-7800-8aa1-bbab2a035a53"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "item_3", "type": "agent_message", "text": text},
        },
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}},
    ]
    return "".join(json.dumps(e) + "\n" for e in events)


@dataclass
class RecordedRun:
    argv: List[str]
    cwd: str
    env: Dict[str, str]
    stdin: str
    timeout: float
    files: Dict[str, bytes] = field(default_factory=dict)  # snapshot of cwd


Response = Union[str, ProcessResult, BaseException]


class FakeRunner:
    """Stands in for ``agent_cli.run_process``.

    ``responses`` is a list (consumed in order) or a function
    ``(RecordedRun) -> response``; a response is the stdout string, a full
    ProcessResult, or an exception to raise. Every call is recorded with a
    snapshot of the files in its working directory.
    """

    def __init__(
        self,
        responses: Union[List[Response], Callable[[RecordedRun], Response]],
        delay: float = 0.0,
    ):
        self._responses = responses if callable(responses) else list(responses)
        self.delay = delay
        self.runs: List[RecordedRun] = []
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def __call__(self, argv, *, cwd, env, stdin, timeout) -> ProcessResult:
        run = RecordedRun(list(argv), cwd, dict(env), stdin, timeout)
        for name in sorted(os.listdir(cwd)):
            with open(os.path.join(cwd, name), "rb") as fh:
                run.files[name] = fh.read()
        with self._lock:
            self.runs.append(run)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if callable(self._responses):
                response = None
            else:
                if not self._responses:
                    raise AssertionError("FakeRunner ran out of responses")
                response = self._responses.pop(0)
        try:
            if callable(self._responses):
                response = self._responses(run)
            if self.delay:
                time.sleep(self.delay)
            if isinstance(response, BaseException):
                raise response
            if isinstance(response, ProcessResult):
                return response
            return ProcessResult(returncode=0, stdout=response, stderr="")
        finally:
            with self._lock:
                self.active -= 1

    @property
    def main_runs(self) -> List[RecordedRun]:
        """Runs other than opencode's session cleanup."""
        return [r for r in self.runs if r.argv[1:3] != ["session", "delete"]]
