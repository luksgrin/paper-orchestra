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

"""run_state.json: the stage manifest of a paper run (see methods/pipeline.py).

Kept free of agent imports so the CLI can read and reset run state cheaply.
"""

import hashlib
import json
import os
import os.path as osp
import shutil
import threading
import time
from typing import Optional

from utils.llm.cache import atomic_write_json

STATE_FILENAME = "run_state.json"
CACHE_DIRNAME = ".llm_cache"
STATE_VERSION = 1

ALL_STAGES = [
    "outline",
    "literature",
    "plotting",
    "section_writing",
    "refinement",
    "compile",
]


# --- hashing ---------------------------------------------------------------


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_path(path: str) -> Optional[str]:
    """Content hash of a file or a directory tree; None if it does not exist."""
    if osp.isfile(path):
        return _sha256_file(path)
    if osp.isdir(path):
        entries = []
        for root, dirs, files in os.walk(path):
            dirs.sort()
            for name in sorted(files):
                full = osp.join(root, name)
                entries.append([osp.relpath(full, path), _sha256_file(full)])
        return hashlib.sha256(json.dumps(entries).encode()).hexdigest()
    return None


# --- run state ---------------------------------------------------------------


class RunState:
    """run_state.json, written atomically; safe to update from threads."""

    def __init__(self, base_dir: str, data: dict):
        self.base_dir = base_dir
        self.data = data
        self._lock = threading.Lock()

    @property
    def path(self) -> str:
        return osp.join(self.base_dir, STATE_FILENAME)

    @classmethod
    def load(cls, base_dir: str) -> Optional["RunState"]:
        path = osp.join(base_dir, STATE_FILENAME)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if data.get("version") != STATE_VERSION:
            return None
        return cls(base_dir, data)

    @classmethod
    def create(cls, base_dir: str) -> "RunState":
        now = time.time()
        return cls(
            base_dir,
            {
                "version": STATE_VERSION,
                "status": "running",
                "created_at": now,
                "updated_at": now,
                "source_date_epoch": int(now),
                "config": {},
                "stages": {},
            },
        )

    def stage(self, name: str) -> dict:
        return self.data["stages"].setdefault(name, {"status": "pending"})

    def update_stage(self, name: str, **fields) -> None:
        with self._lock:
            self.stage(name).update(fields)
            self._save_locked()

    def update(self, **fields) -> None:
        with self._lock:
            self.data.update(fields)
            self._save_locked()

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        self.data["updated_at"] = time.time()
        atomic_write_json(self.path, self.data)


def load_state(base_dir: str) -> Optional[dict]:
    """The parsed run_state.json of ``base_dir``, or None."""
    state = RunState.load(base_dir)
    return state.data if state else None


def interrupted_stage(base_dir: str) -> Optional[str]:
    data = load_state(base_dir)
    if not data:
        return None
    for name in ALL_STAGES:
        if data["stages"].get(name, {}).get("status") == "interrupted":
            return name
    return None


def reset_run(base_dir: str, from_stage: Optional[str] = None) -> None:
    """Prepares ``base_dir`` for a restart.

    Without ``from_stage``: forgets all progress (run_state.json, the call
    cache, latex_writeup/ and final_paper.pdf), as a fresh run would.
    With ``from_stage``: marks that stage and every later one as pending and
    clears the call cache, so those stages are regenerated with fresh model
    calls; earlier stages are kept.
    """
    cache_dir = osp.join(base_dir, CACHE_DIRNAME)
    if osp.isdir(cache_dir):
        shutil.rmtree(cache_dir)
    if from_stage is None:
        for name in (STATE_FILENAME, "final_paper.pdf"):
            if osp.exists(osp.join(base_dir, name)):
                os.remove(osp.join(base_dir, name))
        if osp.isdir(osp.join(base_dir, "latex_writeup")):
            shutil.rmtree(osp.join(base_dir, "latex_writeup"))
        return
    if from_stage not in ALL_STAGES:
        raise ValueError(
            f"Unknown stage {from_stage!r}. Stages: {', '.join(ALL_STAGES)}."
        )
    state = RunState.load(base_dir)
    if state is None:
        return
    for name in ALL_STAGES[ALL_STAGES.index(from_stage) :]:
        if name in state.data["stages"]:
            state.data["stages"][name] = {"status": "pending"}
    state.save()
