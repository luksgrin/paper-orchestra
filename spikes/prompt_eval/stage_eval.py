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

"""Replays one pipeline stage with the old or the new prompts (phase 8).

    python spikes/prompt_eval/stage_eval.py --code <checkout> --run <run copy> \\
        --stage {outline,litwriter,section,refine,discovery} --sample 0 --out <dir>

``--code`` is the source tree whose agents and prompts are used (e.g. an
export of the pre-phase-8 commit, or this checkout); ``--run`` a copy of a
finished run directory whose files are the stage inputs. Writes the stage
output and ``metrics.json`` (objective checks; the checks always come from
this checkout's utils/latex_checks.py, so both arms are measured alike).
Uses the claude-code backend: opus for writer/reflection/judge, haiku for
fast. Each sample is a fresh call (its own cache directory) unless
``--cache`` points at an existing cache (e.g. the run's own .llm_cache).
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKOUT = os.path.dirname(os.path.dirname(HERE))

_spec = importlib.util.spec_from_file_location(
    "phase8_latex_checks", os.path.join(CHECKOUT, "utils", "latex_checks.py")
)
checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checks)


def latex_metrics(tex: str, figures_given=None, cite_keys=None) -> dict:
    m = {
        "chars": len(tex),
        "problems": checks.find_latex_problems(tex),
        "mathbb_1": len(re.findall(r"\\mathbb\s*\{\s*1\s*\}", tex)),
    }
    body = tex.split("\\begin{document}")[-1]
    includes = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
    m["includegraphics"] = includes
    envs = re.findall(r"\\begin\{(figure\*?)\}(.*?)\\end\{figure\*?\}", body, re.S)
    m["figure_envs"] = len(envs)
    m["figure_envs_without_image"] = sum(
        1 for _, inner in envs if "\\includegraphics" not in inner
    )
    if figures_given is not None:
        used = [os.path.basename(i) for i in includes]
        m["figures_given"] = len(figures_given)
        m["figures_missing"] = sorted(set(figures_given) - set(used))
        m["figures_unknown"] = sorted(set(used) - set(figures_given))
        m["figures_duplicated"] = sorted({u for u in used if used.count(u) > 1})
    if cite_keys is not None:
        cited = set()
        for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}", body):
            cited.update(k.strip() for k in group.split(",") if k.strip())
        m["cited_keys"] = len(cited & set(cite_keys))
        m["checklist"] = len(cite_keys)
        m["unknown_keys"] = sorted(cited - set(cite_keys))
    return m


def compile_metrics(tex: str, workdir: str, name: str) -> dict:
    from utils.pdf_utils import compile_latex

    with open(os.path.join(workdir, f"{name}.tex"), "w") as f:
        f.write(tex)
    pdf = os.path.join(workdir, f"{name}.pdf")
    compile_latex(workdir, pdf, name)
    log = ""
    if os.path.exists(os.path.join(workdir, f"{name}.log")):
        log = open(os.path.join(workdir, f"{name}.log"), errors="replace").read()
    return {
        "compiled": os.path.exists(pdf),
        "undefined_control_sequences": log.count("Undefined control sequence"),
        "log_errors": checks.latex_log_errors(log)[:600],
        "pdf": pdf if os.path.exists(pdf) else None,
    }


def activate_config():
    from utils.config import OrchestraConfig, Setting, activate

    activate(
        OrchestraConfig(
            backend="claude-code",
            models={
                "writer": Setting("opus"),
                "reflection": Setting("opus"),
                "plotting": Setting("sonnet"),
                "fast": Setting("haiku"),
                "judge": Setting("opus"),
            },
            source="phase8-eval",
        )
    )


# --- stages ----------------------------------------------------------------------


def stage_outline(run, out):
    from methods.agents.outline_agent import OutlineAgent

    rm = os.path.join(run, "raw_materials")
    result = OutlineAgent(cutoff_date="2024-11").run(
        os.path.join(rm, "idea_sparse.md"),
        os.path.join(rm, "experimental_log.md"),
        os.path.join(CHECKOUT, "templates", "iclr2025", "template.tex"),
        os.path.join(CHECKOUT, "templates", "iclr2025", "guidelines.md"),
        output_filepath=os.path.join(out, "outline.json"),
    )
    ok = isinstance(result, dict)
    plan = result.get("plotting_plan", []) if ok else []
    ratios = {
        "1:1",
        "1:4",
        "2:3",
        "3:2",
        "3:4",
        "4:1",
        "4:3",
        "4:5",
        "5:4",
        "9:16",
        "16:9",
        "21:9",
    }
    return {
        "parsed": ok,
        "keys": sorted(result) if ok else None,
        "figures": len(plan),
        "invalid_figures": sum(
            1
            for f in plan
            if f.get("plot_type") not in ("plot", "diagram")
            or f.get("aspect_ratio") not in ratios
            or f.get("data_source") not in ("idea.md", "experimental_log.md", "both")
        ),
        "sections": len(result.get("section_plan", [])) if ok else 0,
    }


def _papers(run):
    from methods.agents.literature_review_agent import PaperData

    cmap = json.load(
        open(os.path.join(run, "literature_agent_output", "citation_map.json"))
    )
    papers = []
    for key, d in cmap.items():
        papers.append(
            PaperData(
                citation_key=key,
                title=d.get("title", ""),
                authors=d.get("authors", []),
                venue=d.get("venue") or "",
                year=int(d.get("year") or 2020),
                abstract=d.get("abstract") or "",
                citation_count=None,
                found_in_section="",
                reason="",
            )
        )
    return papers


def stage_litwriter(run, out):
    from methods.agents.literature_review_agent import HybridLiteratureAgent

    rm = os.path.join(run, "raw_materials")
    tdir = os.path.join(run, "latex_writeup")
    agent = HybridLiteratureAgent(
        idea_path=os.path.join(rm, "idea_sparse.md"),
        experimental_log_path=os.path.join(rm, "experimental_log.md"),
        latex_template_path=os.path.join(
            CHECKOUT, "templates", "iclr2025", "template.tex"
        ),
        conference_guidelines_path=os.path.join(tdir, "guidelines.md"),
        output_dir=os.path.join(out, "lit"),
    )
    outline = json.load(open(os.path.join(run, "outline.json")))
    papers = _papers(run)
    tex = agent._synthesize_content(outline, papers, "2024-11")
    work = os.path.join(out, "build")
    shutil.copytree(tdir, work)
    shutil.copy(
        os.path.join(run, "literature_agent_output", "references.bib"),
        os.path.join(work, "references.bib"),
    )
    m = latex_metrics(tex, cite_keys=[p.citation_key for p in papers])
    m.update(compile_metrics(tex, work, "lit"))
    return m


def stage_section(run, out):
    from methods.agents.section_writing_agent import SectionWritingAgent

    work = os.path.join(out, "build")
    shutil.copytree(os.path.join(run, "latex_writeup"), work)
    figures = json.load(open(os.path.join(work, "figures", "info.json")))
    given = []
    for f in figures:
        name = f.get("name", "")
        if name and not name.endswith((".png", ".jpg", ".pdf")):
            name += ".png"
        given.append(name)
    out_tex = os.path.join(out, "draft.tex")
    tex = SectionWritingAgent(
        outline_path=os.path.join(run, "literature_agent_output", "outline_v1.json"),
        template_path=os.path.join(work, "template.tex"),
        idea_path=os.path.join(run, "raw_materials", "idea_sparse.md"),
        experimental_log_path=os.path.join(run, "raw_materials", "experimental_log.md"),
        citation_map_path=os.path.join(
            run, "literature_agent_output", "citation_map.json"
        ),
        figures_info_path=os.path.join(work, "figures", "info.json"),
        guidelines_path=os.path.join(work, "guidelines.md"),
    ).run(out_tex)
    cmap = json.load(
        open(os.path.join(run, "literature_agent_output", "citation_map.json"))
    )
    m = latex_metrics(tex, figures_given=given, cite_keys=list(cmap))
    m.update(compile_metrics(tex, work, "draft"))
    return m


def stage_refine(run, out):
    """One refinement iteration from the run's initial draft, starting from
    its recorded v0 review (no new review of the initial draft) and with the
    formatting loop skipped."""
    import methods.agents.content_refinement_agent as cra

    src = os.path.join(run, "content_refinement_workdir")
    work = os.path.join(out, "work")
    shutil.copytree(os.path.join(run, "latex_writeup"), work)
    for name in ("initial_draft.tex", "initial_draft.pdf", "initial_draft.bbl"):
        shutil.copy(os.path.join(src, name), os.path.join(work, name))
    review_v0 = json.load(open(os.path.join(src, "peer_reviews", "review_v0.json")))

    agent = cra.ContentRefinementAgent(
        experimental_log_path=os.path.join(run, "raw_materials", "experimental_log.md"),
        citation_map_path=os.path.join(
            run, "literature_agent_output", "citation_map.json"
        ),
        guidelines_path=os.path.join(work, "guidelines.md"),
        max_reflections=1,
        work_dir=work,
    )
    real_review = agent._get_peer_review

    def review(pdf_path, label):
        if label == "initial":
            return review_v0, float(review_v0["Overall"])
        return real_review(pdf_path, label)

    agent._get_peer_review = review
    agent._get_formatting_review = lambda pdf, label: {
        "figure_and_tables": {},
        "other_issues": [],
    }
    agent.run(os.path.join(work, "initial_draft.tex"))
    worklog = {}
    path = os.path.join(work, "content_refinement_worklog.json")
    if os.path.exists(path):
        worklog = json.load(open(path))
    entry = worklog.get("v1", {})
    m = {"outcome": entry.get("outcome"), "latex_check": entry.get("latex_check")}
    tex_path = os.path.join(work, "refined_paper_v1.tex")
    if os.path.exists(tex_path):
        tex = open(tex_path).read()
        m.update(latex_metrics(tex))
    m["compiled"] = os.path.exists(os.path.join(work, "refined_paper_v1.pdf"))
    m["scores_after"] = entry.get("scores_after")
    m["overall_before"] = review_v0.get("Overall")
    plan = entry.get("agent_plan") or {}
    points = plan.get("review_points") if isinstance(plan, dict) else None
    if isinstance(points, list):
        statuses = [str(p.get("status")) for p in points if isinstance(p, dict)]
        m["review_points"] = {s: statuses.count(s) for s in set(statuses)}
    review_path = os.path.join(work, "peer_reviews", "review_v1.json")
    if os.path.exists(review_path):
        r = json.load(open(review_path))
        m["weaknesses_after"] = len(r.get("Weaknesses", []) or [])
    return m


def stage_discovery(run, out):
    from methods.agents.literature_review_agent import HybridLiteratureAgent

    agent = HybridLiteratureAgent.__new__(HybridLiteratureAgent)
    from utils.config import model_for

    agent.discovery_model_name = model_for("fast", None)
    outline = json.load(open(os.path.join(run, "outline_v0.json")))
    intro = outline["intro_related_work_plan"]["introduction_strategy"]
    hints = [
        h
        for s in outline.get("section_plan", [])
        for sub in s.get("subsections", [])
        for h in sub.get("citation_hints", [])
    ]
    tasks = [
        {
            "focus": intro["search_directions"][0],
            "context": "Introduction",
            "search_type": "exploration",
        },
        {"focus": hints[0], "context": "Method", "search_type": "targeted"},
        {
            "focus": hints[min(3, len(hints) - 1)],
            "context": "Experiments",
            "search_type": "targeted",
        },
    ]
    results = []
    for task in tasks:
        started = time.time()
        try:
            cands = agent._discover_candidates(task, outline, "2024-11")
            err = None
        except Exception as e:  # recorded, not raised
            cands, err = [], repr(e)
        results.append(
            {
                "task": task["focus"][:80],
                "type": task["search_type"],
                "candidates": len(cands),
                "after_cutoff": sum(1 for c in cands if int(c.get("year", 0)) > 2024),
                "error": err,
                "seconds": round(time.time() - started),
                "titles": [c.get("title") for c in cands][:15],
            }
        )
    return {"tasks": results}


STAGES = {
    "outline": stage_outline,
    "litwriter": stage_litwriter,
    "section": stage_section,
    "refine": stage_refine,
    "discovery": stage_discovery,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.code))
    os.chdir(args.code)
    out = os.path.abspath(os.path.join(args.out, f"{args.stage}_{args.sample}"))
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    os.environ["PAPER_ORCHESTRA_CACHE_DIR"] = args.cache or os.path.join(out, "cache")
    activate_config()
    from utils import llm

    calls = []
    original = llm.api.get_backend

    def counting(name):
        backend = original(name)
        if not getattr(backend, "_counted", False):
            gen = backend.generate

            def generate(request, model):
                calls.append(str(model))
                return gen(request, model)

            backend.generate = generate
            backend._counted = True
        return backend

    llm.api.get_backend = counting
    started = time.time()
    try:
        metrics = STAGES[args.stage](os.path.abspath(args.run), out)
    except Exception as e:
        import traceback

        traceback.print_exc()
        metrics = {"error": repr(e)}
    metrics["seconds"] = round(time.time() - started)
    metrics["model_calls"] = len(calls)
    metrics["calls_by_model"] = {m: calls.count(m) for m in set(calls)}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1, default=str)
    print(json.dumps(metrics, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
