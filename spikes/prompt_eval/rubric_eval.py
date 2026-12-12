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

"""Compares the reviewer rubrics (agentreview-v1 vs -v2) on recorded drafts.

    PAPER_ORCHESTRA_EVAL_RUN_DIR=<a finished run directory> \\
    python spikes/prompt_eval/rubric_eval.py --rubric agentreview-v2 \\
        --repeats initial=6,refined=6,damaged=3 --out <dir>

Drafts, from ``$PAPER_ORCHESTRA_EVAL_RUN_DIR/content_refinement_workdir``:
``initial`` (initial_draft.pdf), ``refined`` (the last refined_paper_vN.pdf)
and ``damaged`` (initial_draft.tex with the Related Work section and the
Ablation Studies subsection removed, recompiled). Each repeat is one
independent reviewer call (the refinement loop's reviewer persona and
instructions, temperature 0.75, judge/reflection model = opus) without the
meta-review, which does not affect the scores the loop compares.
"""

import argparse
import glob
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from spikes.prompt_eval.stage_eval import activate_config  # noqa: E402

AXES = [
    "Originality",
    "Quality",
    "Clarity",
    "Significance",
    "Soundness",
    "Presentation",
    "Contribution",
    "Overall",
]


def _damaged_pdf(run: str, out: str) -> str:
    from utils.pdf_utils import compile_latex

    src = os.path.join(run, "content_refinement_workdir")
    tex = open(os.path.join(src, "initial_draft.tex"), encoding="utf-8").read()
    tex = re.sub(r"\\section\{Related Work\}.*?(?=\\section\{)", "", tex, flags=re.S)
    tex = re.sub(
        r"\\subsection\{Ablation Studies\}.*?(?=\\subsection\{|\\section\{)",
        "",
        tex,
        flags=re.S,
    )
    work = os.path.join(out, "damaged_build")
    if not os.path.isdir(work):
        shutil.copytree(os.path.join(run, "latex_writeup"), work)
    with open(os.path.join(work, "damaged.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    pdf = os.path.join(work, "damaged.pdf")
    compile_latex(work, pdf, "damaged")
    assert os.path.exists(pdf), "the damaged draft did not compile"
    return pdf


def drafts(run: str, out: str) -> dict:
    src = os.path.join(run, "content_refinement_workdir")
    refined = sorted(
        glob.glob(os.path.join(src, "refined_paper_v*.pdf")),
        key=lambda p: int(re.search(r"_v(\d+)\.pdf$", p).group(1)),
    )
    return {
        "initial": os.path.join(src, "initial_draft.pdf"),
        "refined": refined[-1],
        "damaged": _damaged_pdf(run, out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--repeats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="label=path of another PDF to review (e.g. a replayed refinement)",
    )
    args = ap.parse_args()
    run = os.environ["PAPER_ORCHESTRA_EVAL_RUN_DIR"]
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    os.environ["PAPER_ORCHESTRA_CACHE_DIR"] = os.path.join(out, f"cache_{args.rubric}")
    activate_config()

    from autoraters import agent_review
    from utils.config import model_for
    from utils.pdf_utils import load_paper

    model = model_for("reflection", None)
    system = agent_review.get_agentreview_system_prompt(rubric_version=args.rubric)
    instructions = agent_review.AGENTREVIEW_INSTRUCTIONS_BY_RUBRIC[args.rubric]
    paths = drafts(run, out)
    for item in args.extra:
        label, path = item.split("=", 1)
        paths[label] = path
    results = {"rubric": args.rubric, "drafts": paths, "reviews": {}}
    for item in args.repeats.split(","):
        label, n = item.split("=")
        text = load_paper(pdf_path=paths[label])
        prompt = (
            instructions
            + f"\nHere is the paper you are asked to review:\n```\n{text}\n```"
        )
        reviews = []
        for _ in range(int(n)):
            r = agent_review._call_text(prompt, model, 0.75, system)["parsed_response"]
            reviews.append({axis: r.get(axis) for axis in AXES})
            print(label, reviews[-1], flush=True)
        results["reviews"][label] = reviews
    tag = "_".join(i.split("=")[0] for i in args.repeats.split(","))
    path = os.path.join(out, f"rubric_{args.rubric}_{tag}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
