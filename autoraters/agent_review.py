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

"""AgentReview-style peer review, used by the refinement loop and as an
autorater.

Rubric versions (recorded as "RubricVersion" in every review this module
returns):

* ``agentreview-v1``: the original rubric. Overall 1-10 anchored only at
  1/3/5/6/8/10; sub-axes 1-4.
* ``agentreview-v2``: the current default. Every Overall value 1-10 has an
  anchor (the original anchors are unchanged; 2, 4, 7 and 9 are added between
  them), and the sub-axes are scored 1-10 with the same meaning per band.

Scores from different rubric versions are NOT comparable: a 5 under v1 and
a 5 under v2 are different measurements, and v2 sub-axes are on a 1-10
scale instead of 1-4.
"""

import os
import json
import re
import numpy as np

from utils import llm
from utils.llm import LLMRequest, Part
from utils.llm.parsers import parse_openai_json_results


class ReviewUnavailableError(RuntimeError):
    """No review could be obtained for a paper: every reviewer call failed."""


class ReviewRefusedError(ReviewUnavailableError, llm.RequestRefusedError):
    """Every reviewer call was refused by the model provider; retrying the
    same prompt cannot help."""


# The written part of a review comes first, under "ASSESSMENT:". Answers in
# the original AgentReview format label it "THOUGHT:" instead; both are
# accepted so that cached or older answers still parse.
_SECTION_RE = re.compile(
    r"^\s*(?:ASSESSMENT|THOUGHT)\s*:\s*\n?(.*?)(?=^\s*REVIEW JSON\s*:|^```json|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_REVIEW_JSON_MARKER = re.compile(r"^\s*REVIEW JSON\s*:", re.IGNORECASE | re.MULTILINE)


def extract_review_assessment(response: str):
    """The written assessment (or legacy THOUGHT) section of an answer, or None."""
    if not response or not isinstance(response, str):
        return None
    match = _SECTION_RE.search(response)
    return match.group(1).strip() if match else None


def parse_agentreview_response(response: str):
    """The review JSON of an AgentReview answer (ASSESSMENT or THOUGHT
    section, then REVIEW JSON), as a dict; None if there is none.

    The JSON is looked for after the "REVIEW JSON:" marker when there is
    one, so braces in the written assessment cannot be mistaken for it.
    """
    if not response or not isinstance(response, str):
        return None
    marker = _REVIEW_JSON_MARKER.search(response)
    review_part = response[marker.end() :] if marker else response
    parsed = parse_openai_json_results(review_part)
    if parsed is None and marker:
        parsed = parse_openai_json_results(response)
    return parsed


def _call_text(prompt, model_name, temperature, system_instruction):
    """One review call with a system instruction."""
    return llm.generate(
        LLMRequest(
            parts=[Part.text_part(prompt)],
            system=system_instruction,
            temperature=temperature,
            parser=parse_agentreview_response,
        ),
        model=model_name,
    )


# --- AGENTREVIEW SPECIFIC CONSTANTS (From role_descriptions.py) ---

SCORE_CALCULATION = {
    10: "This study is among the top 2% of all papers. It is one of the most thorough I have seen. It changed my thinking on this topic. I would fight for it to be accepted",
    8: "This study is among the top 10% of all papers. It provides sufficient support for all of its claims/arguments. Some extra experiments are needed, but not essential. The method is highly original and generalizable to various fields. It deepens the understanding of some phenomenons or lowers the barriers to an existing research direction",
    6: "This study provides sufficient support for its major claims/arguments, some minor points may need extra support or details. The method is moderately original and generalizable to various relevant fields. The work it describes is not particularly interesting and/or novel, so it will not be a big loss if people don’t see it in this conference",
    5: "Some of the main claims/arguments are not sufficiently supported, there are major technical/methodological problems. The proposed method is somewhat original and generalizable to various relevant fields. I am leaning towards rejection, but I can be persuaded if my co-reviewers think otherwise",
    3: "This paper makes marginal contributions",
    1: "This study is not yet sufficiently thorough to warrant publication or is not relevant to the conference",
}

AGENT_REVIEW_RUBRICS = (
    f"* 10: {SCORE_CALCULATION[10]};\n"
    f"* 8: {SCORE_CALCULATION[8]};\n"
    f"* 6: {SCORE_CALCULATION[6]};\n"
    f"* 5: {SCORE_CALCULATION[5]};\n"
    f"* 3: {SCORE_CALCULATION[3]};\n"
    f"* 1: {SCORE_CALCULATION[1]}. "
)

RUBRIC_V1 = "agentreview-v1"
RUBRIC_V2 = "agentreview-v2"
REVIEW_RUBRIC_VERSION = RUBRIC_V2  # recorded as "RubricVersion" in reviews

# v2: the original anchors (10, 8, 6, 5, 3, 1) unchanged, with 9, 7, 4 and 2
# placed between them so that every integer is a usable step.
SCORE_CALCULATION_V2 = {
    10: SCORE_CALCULATION[10],
    9: "Between 8 and 10: among the top 5% of papers. All claims are convincingly supported and the work is clearly original; only minor points could be improved",
    8: SCORE_CALCULATION[8],
    7: "Between 6 and 8: the major claims are well supported and only minor points need more support or details. The method is clearly original and useful beyond this paper. I lean towards acceptance",
    6: SCORE_CALCULATION[6],
    5: SCORE_CALCULATION[5],
    4: "Between 3 and 5: several main claims are not supported, or a major methodological problem undermines the conclusions. The contribution is limited. I would reject, but parts of the work are sound",
    3: SCORE_CALCULATION[3],
    2: "Between 1 and 3: serious flaws in the method or the evidence; the contribution is unclear",
    1: SCORE_CALCULATION[1],
}

AGENT_REVIEW_RUBRICS_V2 = (
    "".join(f"* {k}: {SCORE_CALCULATION_V2[k]};\n" for k in range(10, 1, -1))
    + f"* 1: {SCORE_CALCULATION_V2[1]}.\n"
    + "Use every integer that fits; do not restrict yourself to a few values. "
)

# Valid range of each score, per rubric version.
SCORE_LIMITS = {
    RUBRIC_V1: {
        **{
            axis: (1, 4)
            for axis in (
                "Originality",
                "Quality",
                "Clarity",
                "Significance",
                "Soundness",
                "Presentation",
                "Contribution",
            )
        },
        "Overall": (1, 10),
        "Confidence": (1, 5),
    },
}
SCORE_LIMITS[RUBRIC_V2] = {
    **{axis: (1, 10) for axis in SCORE_LIMITS[RUBRIC_V1] if axis != "Confidence"},
    "Confidence": (1, 5),
}

# --- PROMPT GENERATORS ---


def get_agentreview_system_prompt(
    is_knowledgeable=True,
    is_responsible=True,
    is_benign=True,
    rubric_version=REVIEW_RUBRIC_VERSION,
):
    """
    Constructs the system prompt based on AgentReview's role_descriptions.py.
    Defaults to the 'Best Case' reviewer (Knowledgeable, Responsible, Benign).
    """
    bio = "You are a reviewer. You write peer review of academic papers by evaluating their technical quality, originality, and clarity.\n\n"

    if is_knowledgeable:
        bio += "Knowledgeability: You are knowledgeable, with a strong background and a PhD degree in the subject areas related to this paper. You possess the expertise necessary to scrutinize and provide insightful feedback to this paper.\n\n"
    else:
        bio += "Knowledgeability: You are not knowledgeable and do not have strong background in the subject areas related to this paper.\n\n"

    if is_responsible:
        bio += "Responsibility: As a responsible reviewer, you highly responsibly write paper reviews. You meticulously assess a research paper's technical accuracy, innovation, and relevance. You thoroughly read the paper, critically analyze the methodologies, and carefully consider the paper's contribution to the field.\n\n"
    else:
        bio += "Responsibility: As a lazy reviewer, your reviews tend to be superficial and hastily done. Your assessments might overlook critical details, lack depth in analysis, fail to recognize novel contributions, or offer generic feedback.\n\n"

    if is_benign:
        bio += "Intention: As a benign reviewer, your approach to reviewing is guided by a genuine intention to aid authors in enhancing their work. You provide detailed, constructive feedback, aimed at both validating robust research and guiding authors to refine and improve their work. You are also critical of technical flaws in the paper.\n\n"
    else:
        bio += "Intention: As a mean reviewer, your reviewing style is often harsh and overly critical, with a tendency towards negative bias. Your reviews may focus excessively on faults, sometimes overlooking the paper's merits.\n\n"

    rubrics = (
        AGENT_REVIEW_RUBRICS if rubric_version == RUBRIC_V1 else AGENT_REVIEW_RUBRICS_V2
    )
    bio += f"## Rubrics for Overall Rating\n{rubrics}"

    return bio


# We adapt the instruction form to request JSON but strictly follow AgentReview's content structure.
# The written part is asked for as a deliverable (an assessment addressed to
# the authors), not as the model's reasoning: requests for a model's
# internal reasoning are refused by some providers.
AGENTREVIEW_INSTRUCTIONS_V1 = """
Respond in the following format:

ASSESSMENT:
<ASSESSMENT>

REVIEW JSON:
```json
<JSON>
```

In <ASSESSMENT>, write a short assessment of the paper for its authors: the main strengths and weaknesses that your scores rest on.
Be specific to this paper; do not make generic comments.
Keep it to a few paragraphs.

In <JSON>, provide the review in JSON format with the following fields in the order:
- "Summary": A summary of the paper content and its contributions.
- "Strengths": A list of strengths of the paper.
- "Weaknesses": A list of weaknesses of the paper.
- "Originality": A rating from 1 to 4 (low, medium, high, very high).
- "Quality": A rating from 1 to 4 (low, medium, high, very high).
- "Clarity": A rating from 1 to 4 (low, medium, high, very high).
- "Significance": A rating from 1 to 4 (low, medium, high, very high).
- "Questions": A set of clarifying questions to be answered by the paper authors.
- "Limitations": A set of limitations and potential negative societal impacts of the work.
- "Ethical Concerns": A boolean value indicating whether there are ethical concerns.
- "Soundness": A rating from 1 to 4 (poor, fair, good, excellent).
- "Presentation": A rating from 1 to 4 (poor, fair, good, excellent).
- "Contribution": A rating from 1 to 4 (poor, fair, good, excellent).
- "Overall": A rating from 1 to 10 (very strong reject to award quality).
- "Confidence": A rating from 1 to 5 (low, medium, high, very high, absolute).
- "Decision": A decision that has to be one of the following: Accept, Reject.

For the "Decision" field, don't use Weak Accept, Borderline Accept, Borderline Reject, or Strong Reject. Instead, only use Accept or Reject.
This JSON will be automatically parsed, so ensure the format is precise."""

AGENTREVIEW_INSTRUCTIONS = """
Respond in the following format:

ASSESSMENT:
<ASSESSMENT>

REVIEW JSON:
```json
<JSON>
```

In <ASSESSMENT>, write a short assessment of the paper for its authors: the main strengths and weaknesses that your scores rest on.
Be specific to this paper; do not make generic comments.
Keep it to a few paragraphs.

In <JSON>, provide the review in JSON format with the following fields in the order:
- "Summary": A summary of the paper content and its contributions.
- "Strengths": A list of strengths of the paper.
- "Weaknesses": A list of weaknesses of the paper.
- "Originality": A rating from 1 to 10 (1-2 low, 3-4 medium, 5-7 high, 8-10 very high).
- "Quality": A rating from 1 to 10 (1-2 low, 3-4 medium, 5-7 high, 8-10 very high).
- "Clarity": A rating from 1 to 10 (1-2 low, 3-4 medium, 5-7 high, 8-10 very high).
- "Significance": A rating from 1 to 10 (1-2 low, 3-4 medium, 5-7 high, 8-10 very high).
- "Questions": A set of clarifying questions to be answered by the paper authors.
- "Limitations": A set of limitations and potential negative societal impacts of the work.
- "Ethical Concerns": A boolean value indicating whether there are ethical concerns.
- "Soundness": A rating from 1 to 10 (1-2 poor, 3-4 fair, 5-7 good, 8-10 excellent).
- "Presentation": A rating from 1 to 10 (1-2 poor, 3-4 fair, 5-7 good, 8-10 excellent).
- "Contribution": A rating from 1 to 10 (1-2 poor, 3-4 fair, 5-7 good, 8-10 excellent).
- "Overall": A rating from 1 to 10 (very strong reject to award quality), following the rubric; any integer is allowed.
- "Confidence": A rating from 1 to 5 (low, medium, high, very high, absolute).
- "Decision": A decision that has to be one of the following: Accept, Reject.

For the "Decision" field, don't use Weak Accept, Borderline Accept, Borderline Reject, or Strong Reject. Instead, only use Accept or Reject.
This JSON will be automatically parsed, so ensure the format is precise."""

AGENTREVIEW_INSTRUCTIONS_BY_RUBRIC = {
    RUBRIC_V1: AGENTREVIEW_INSTRUCTIONS_V1,
    RUBRIC_V2: AGENTREVIEW_INSTRUCTIONS,
}


def perform_review_agentreview(
    text,
    model_name,
    num_review_ensemble=3,
    temperature=0.75,
    reviewer_system_prompt=None,
    review_instruction_form=None,
    rubric_version=REVIEW_RUBRIC_VERSION,
):
    print(f"Start paper reviewing using model: `{model_name}`")
    # Generate the "Best Case" AgentReview persona
    if reviewer_system_prompt is None:
        reviewer_system_prompt = get_agentreview_system_prompt(
            is_knowledgeable=True,
            is_responsible=True,
            is_benign=True,
            rubric_version=rubric_version,
        )
    if review_instruction_form is None:
        review_instruction_form = AGENTREVIEW_INSTRUCTIONS_BY_RUBRIC[rubric_version]
    base_prompt = review_instruction_form
    base_prompt += f"""
Here is the paper you are asked to review:
```
{text}
```"""

    if num_review_ensemble > 1:
        parsed_reviews = []
        errors = []
        for i in range(num_review_ensemble):
            print(f"Generating ensemble review {i + 1}/{num_review_ensemble}...")
            try:
                response = _call_text(
                    base_prompt, model_name, temperature, reviewer_system_prompt
                )
            except llm.RunStopError:
                raise  # usage limit or setup problem: the run stops
            except Exception as e:
                errors.append(e)
                print(f"Warning: ensemble review {i + 1} failed: {e}")
                continue
            parsed_reviews.append(response["parsed_response"])
        if not parsed_reviews:
            _raise_no_review(errors, num_review_ensemble)
        if errors:
            print(
                f"Warning: only {len(parsed_reviews)} of {num_review_ensemble} "
                "ensemble reviews succeeded; continuing with those."
            )
        try:
            review = get_meta_review(
                model_name, temperature, parsed_reviews, rubric_version
            )
        except llm.RunStopError:
            raise
        except Exception as e:
            print(f"Warning: the meta-review failed ({e}); using the first review.")
            review = None
        if review is None:
            review = parsed_reviews[0]
        ensemble_scores = {}
        for score, limits in SCORE_LIMITS[rubric_version].items():
            scores = []
            for r in parsed_reviews:
                if score in r:
                    try:
                        val = int(r[score])
                        if limits[0] <= val <= limits[1]:
                            scores.append(val)
                    except (ValueError, TypeError):
                        pass
            if scores:
                review[score] = int(round(np.mean(scores)))
                ensemble_scores[score] = scores
        # The individual reviewers' scores, for analysis (the rounded mean
        # above is what the refinement loop compares).
        review["EnsembleScores"] = ensemble_scores
    else:
        try:
            response = _call_text(
                base_prompt, model_name, temperature, reviewer_system_prompt
            )
        except llm.RunStopError:
            raise
        except Exception as e:
            _raise_no_review([e], 1)
        review = response["parsed_response"]
    if isinstance(review, dict):
        review["RubricVersion"] = rubric_version
    return review


def _raise_no_review(errors, attempted):
    refused = all(isinstance(e, llm.RequestRefusedError) for e in errors)
    cls = ReviewRefusedError if refused else ReviewUnavailableError
    cause = (
        "the model provider refused the review request; the reviewer prompt "
        "in autoraters/agent_review.py has to change"
        if refused
        else "every reviewer call failed"
    )
    raise cls(
        f"No review obtained: {cause} ({attempted} attempted). "
        f"Last error: {type(errors[-1]).__name__}: {errors[-1]}"
    ) from errors[-1]


meta_reviewer_system_prompt = """You are a very knowledgeable and experienced area chair at a top-tier machine learning conference.
You are in charge of meta-reviewing a paper that was reviewed by {reviewer_count} reviewers.
Your job is to aggregate the reviews into a single meta-review in the same format.
You are an inclusive area chair. You tend to hear from all reviewers' opinions and combine them with your own judgments to make the final decision."""


def get_meta_review(model, temperature, reviews, rubric_version=REVIEW_RUBRIC_VERSION):
    review_text = ""
    for i, r in enumerate(reviews):
        review_text += f"""
Review {i + 1}/{len(reviews)}:
```
{json.dumps(r)}
```
"""
    base_prompt = AGENTREVIEW_INSTRUCTIONS_BY_RUBRIC[rubric_version] + review_text
    response = _call_text(
        base_prompt,
        model,
        temperature,
        meta_reviewer_system_prompt.format(reviewer_count=len(reviews)),
    )
    meta_review = response["parsed_response"]
    return meta_review
