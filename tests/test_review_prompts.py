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

"""The AgentReview prompt asks for a written review, not for the model's
reasoning; review failures are visible instead of being scored 0."""

import ast
import json
import os
import re
from pathlib import Path

import pytest

from autoraters import agent_review
from autoraters.agent_review import (
    AGENTREVIEW_INSTRUCTIONS,
    ReviewRefusedError,
    ReviewUnavailableError,
    extract_review_assessment,
    get_agentreview_system_prompt,
    meta_reviewer_system_prompt,
    parse_agentreview_response,
    perform_review_agentreview,
)
from tests.conftest import REPO_ROOT
from tests.test_pipeline import (  # noqa: F401  (fixtures)
    ANSWERS,
    Script,
    _base_dir,
    _state,
    _write,
    classify,
    env,
    fake_latex,
)
from utils import llm
from utils.llm.backends.fake_backend import FakeBackend

# Wording that asks a model to reveal its reasoning rather than to produce a
# deliverable. Some providers refuse such requests outright.
REASONING_REQUEST = re.compile(
    r"<THOUGHTS?>|\bTHOUGHTS?\s*:|chain[- ]of[- ]thought|step[- ]by[- ]step|"
    r"\byour (internal )?(reasoning|thinking|thoughts|thought process)\b|"
    r"\bshow (your )?(work|reasoning)\b|think (aloud|out loud)|scratch ?pad|"
    r"note-taking phase",
    re.IGNORECASE,
)

PROMPT_SOURCES = [
    "methods/prompts",
    "methods/agents",
    "autoraters",
    "utils/paper_banana_utils.py",
    "utils/content_parsing_utils.py",
    "utils/pdf_utils.py",
    "utils/llm/backends/agent_cli.py",
]


def _string_literals(path: Path):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


def _python_files():
    for rel in PROMPT_SOURCES:
        path = Path(REPO_ROOT, rel)
        yield from ([path] if path.is_file() else sorted(path.rglob("*.py")))


def test_no_prompt_asks_for_the_models_reasoning():
    offenders = []
    for path in _python_files():
        for lineno, text in _string_literals(path):
            match = REASONING_REQUEST.search(text)
            if match:
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}:{lineno}: {match.group(0)!r}")
    assert offenders == []


def test_review_prompts_ask_for_an_assessment():
    prompts = [AGENTREVIEW_INSTRUCTIONS, meta_reviewer_system_prompt]
    prompts += [
        get_agentreview_system_prompt(k, r, b)
        for k in (True, False)
        for r in (True, False)
        for b in (True, False)
    ]
    for prompt in prompts:
        assert not REASONING_REQUEST.search(prompt), prompt[:200]
    assert "ASSESSMENT:" in AGENTREVIEW_INSTRUCTIONS
    assert "REVIEW JSON:" in AGENTREVIEW_INSTRUCTIONS
    # The review JSON fields are unchanged; v2 scores sub-axes 1-10, the
    # original rubric (kept as v1) 1-4.
    for field in (
        '"Originality": A rating from 1 to 10',
        '"Overall": A rating from 1 to 10',
        '"Confidence": A rating from 1 to 5',
        '"Decision": A decision',
    ):
        assert field in AGENTREVIEW_INSTRUCTIONS
    assert (
        '"Originality": A rating from 1 to 4'
        in agent_review.AGENTREVIEW_INSTRUCTIONS_V1
    )


# --- parsing -------------------------------------------------------------------

NEW_ANSWER = (
    "ASSESSMENT:\nThe method {WarmStart-KD} is clear; the evaluation is thin.\n\n"
    'REVIEW JSON:\n```json\n{"Overall": 6, "Decision": "Accept"}\n```'
)
OLD_ANSWER = (
    "THOUGHT:\nI think the paper is fine {mostly}.\n\n"
    'REVIEW JSON:\n```json\n{"Overall": 4, "Decision": "Reject"}\n```'
)


@pytest.mark.parametrize(
    "answer, overall, assessment",
    [
        (NEW_ANSWER, 6, "The method {WarmStart-KD} is clear; the evaluation is thin."),
        (OLD_ANSWER, 4, "I think the paper is fine {mostly}."),
        ('REVIEW JSON:\n{"Overall": 3}', 3, None),
        ('```json\n{"Overall": 2}\n```', 2, None),
    ],
)
def test_parser_accepts_both_section_names(answer, overall, assessment):
    assert parse_agentreview_response(answer)["Overall"] == overall
    assert extract_review_assessment(answer) == assessment


def test_parser_returns_none_without_json():
    assert parse_agentreview_response("ASSESSMENT:\nno json here") is None
    assert parse_agentreview_response("") is None


# --- the ensemble ---------------------------------------------------------------


def _review(overall):
    return (
        "ASSESSMENT:\nok\n\nREVIEW JSON:\n```json\n"
        + json.dumps({"Overall": overall, "Originality": 3, "Confidence": 4})
        + "\n```"
    )


def test_partial_ensemble_failure_continues_with_the_reviews_it_has(fake, capsys):
    backend = fake([RuntimeError("transient"), _review(6), _review(8), _review(5)])
    review = perform_review_agentreview("paper", "m")
    assert review["Overall"] == 7  # mean of the two reviews that succeeded
    assert "only 2 of 3 ensemble reviews succeeded" in capsys.readouterr().out
    meta = backend.requests[-1]
    assert "reviewed by 2 reviewers" in meta.system


def test_failed_meta_review_falls_back_to_first_review(fake, capsys):
    fake([_review(6), _review(8), _review(4), RuntimeError("meta down")])
    review = perform_review_agentreview("paper", "m")
    assert review["Overall"] == 6  # ensemble mean of 6, 8, 4
    assert "meta-review failed" in capsys.readouterr().out


def test_all_reviews_failing_raises(fake):
    fake([RuntimeError("a"), RuntimeError("b"), RuntimeError("c")])
    with pytest.raises(ReviewUnavailableError, match="every reviewer call failed"):
        perform_review_agentreview("paper", "m")


def test_all_reviews_refused_raises_a_refusal(fake):
    fake([llm.RequestRefusedError("flagged")] * 3)
    with pytest.raises(ReviewRefusedError, match="reviewer prompt") as info:
        perform_review_agentreview("paper", "m")
    assert isinstance(info.value, llm.RequestRefusedError)


def test_single_review_failure_raises(fake):
    fake([RuntimeError("down")])
    with pytest.raises(ReviewUnavailableError):
        perform_review_agentreview("paper", "m", num_review_ensemble=1)


def test_run_stop_is_not_swallowed(fake):
    fake([llm.UsageLimitError("cap")])
    with pytest.raises(llm.UsageLimitError):
        perform_review_agentreview("paper", "m")


# --- the refinement stage --------------------------------------------------------


class FailingReviews(Script):
    """Every reviewer call fails with ``error``."""

    def __init__(self, error):
        super().__init__()
        self.review_error = error

    def __call__(self, req, model):
        label = classify(req)
        if label in ("review", "meta_review"):
            self.seen[label] += 1
            return self.review_error
        return super().__call__(req, model)


def _install(script):
    llm.register_backend("fake", FakeBackend(script))


@pytest.mark.parametrize(
    "error, attempts",
    [
        (RuntimeError("reviewer backend down"), 3),  # retried as a stage
        (llm.RequestRefusedError("safeguards flagged this message"), 1),
    ],
)
def test_no_review_fails_the_refinement_stage(
    tmp_path, env, fake_latex, error, attempts
):
    script = FailingReviews(error)
    _install(script)
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False) is False
    state = _state(base)
    stage = state["stages"]["refinement"]
    assert state["status"] == "failed"
    assert stage["status"] == "failed"
    assert stage["attempts"] == attempts
    assert "No review obtained" in stage["error"]
    assert "compile" not in state["stages"]
    # Nothing was scored: no review file holds a made-up 0.
    reviews = os.path.join(base, "content_refinement_workdir", "peer_reviews")
    assert not os.path.exists(reviews) or os.listdir(reviews) == []
    # No refinement call was made on the strength of a missing review.
    assert script.answered["refine"] == 0


def test_review_failure_inside_the_loop_fails_the_stage(
    tmp_path, env, fake_latex, monkeypatch
):
    """The baseline review works, the review of the first rewrite fails."""
    calls = {"n": 0}

    class Flaky(Script):
        def __call__(self, req, model):
            label = classify(req)
            if label in ("review", "meta_review"):
                calls["n"] += 1
                if calls["n"] > 4:  # after the baseline's 3 reviews + meta
                    self.seen[label] += 1
                    return RuntimeError("reviewer down")
            return super().__call__(req, model)

    monkeypatch.setattr("methods.pipeline.MAX_STAGE_ATTEMPTS", 1)
    _install(Flaky())
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False) is False
    stage = _state(base)["stages"]["refinement"]
    assert stage["status"] == "failed" and "No review obtained" in stage["error"]


def test_partial_review_failure_lets_the_stage_finish(tmp_path, env, fake_latex):
    class OneBad(Script):
        def __call__(self, req, model):
            if classify(req) == "review" and self.seen["review"] == 0:
                self.seen["review"] += 1
                return RuntimeError("one reviewer down")
            return super().__call__(req, model)

    _install(OneBad())
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False)
    assert _state(base)["stages"]["refinement"]["status"] == "done"


# --- rubric versions ---------------------------------------------------------------


def test_v2_rubric_anchors_every_overall_score_and_keeps_the_original_ones():
    v2 = get_agentreview_system_prompt()
    v1 = get_agentreview_system_prompt(rubric_version=agent_review.RUBRIC_V1)
    for k in range(1, 11):
        assert f"* {k}: " in v2
    for k in (10, 8, 6, 5, 3, 1):  # original anchors, same wording
        assert agent_review.SCORE_CALCULATION[k] in v2
        assert agent_review.SCORE_CALCULATION[k] in v1
    for k in (9, 7, 4, 2):
        assert f"* {k}: " not in v1
    assert agent_review.REVIEW_RUBRIC_VERSION == agent_review.RUBRIC_V2


def _sub_review(overall, axis_value):
    return (
        "ASSESSMENT:\nok\n\nREVIEW JSON:\n```json\n"
        + json.dumps({"Overall": overall, "Originality": axis_value, "Confidence": 4})
        + "\n```"
    )


def test_reviews_record_the_rubric_and_ensemble_scores(fake):
    backend = fake(
        [_sub_review(7, 7), _sub_review(6, 8), _sub_review(4, 6), _review(5)]
    )
    review = perform_review_agentreview("paper", "m")
    assert review["RubricVersion"] == "agentreview-v2"
    assert review["Overall"] == 6  # round(mean(7, 6, 4))
    assert review["EnsembleScores"]["Overall"] == [7, 6, 4]
    assert review["Originality"] == 7  # 1-10 sub-axes are kept under v2
    assert "1 to 10 (1-2 low" in backend.requests[0].parts[0].text
    assert "1 to 10 (1-2 low" in backend.requests[-1].parts[0].text  # meta too


def test_the_original_rubric_stays_available(fake):
    backend = fake(
        [_sub_review(5, 7), _sub_review(5, 3), _sub_review(3, 2), _review(5)]
    )
    review = perform_review_agentreview(
        "paper", "m", rubric_version=agent_review.RUBRIC_V1
    )
    assert review["RubricVersion"] == "agentreview-v1"
    assert review["EnsembleScores"]["Originality"] == [3, 2]  # 7 is out of range
    assert "A rating from 1 to 4" in backend.requests[0].parts[0].text
    assert "* 7: " not in backend.requests[0].system
