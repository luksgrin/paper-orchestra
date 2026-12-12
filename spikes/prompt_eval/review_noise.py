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

"""Re-reviews one unchanged PDF with the refinement loop's reviewer ensemble
(3 reviews + meta-review, opus) to measure how much the score moves when
the paper does not change (phase 8).

    python spikes/prompt_eval/review_noise.py <paper.pdf> <repeats> <out.json>
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from spikes.prompt_eval.stage_eval import activate_config  # noqa: E402


def main():
    pdf, repeats, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.environ["PAPER_ORCHESTRA_CACHE_DIR"] = out + ".cache"
    activate_config()
    from autoraters import agent_review
    from utils.config import model_for
    from utils.pdf_utils import load_paper

    text = load_paper(pdf_path=pdf)
    captured = []
    original = agent_review._call_text

    def call(prompt, model_name, temperature, system):
        response = original(prompt, model_name, temperature, system)
        captured.append(
            {
                "meta": "area chair" in system,
                "overall": (response["parsed_response"] or {}).get("Overall"),
                "weaknesses": len(
                    (response["parsed_response"] or {}).get("Weaknesses", []) or []
                ),
            }
        )
        return response

    agent_review._call_text = call
    results = []
    for i in range(repeats):
        start = len(captured)
        review = agent_review.perform_review_agentreview(
            text=text, model_name=model_for("reflection", None)
        )
        results.append(
            {"ensemble_overall": review.get("Overall"), "calls": captured[start:]}
        )
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
