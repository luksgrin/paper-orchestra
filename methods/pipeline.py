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

"""The single-paper pipeline as resumable stages.

``write_single_paper`` in methods/paper_writer.py and
methods/paper_writer_with_plotting.py both run ``run_paper``. Stages, in
order: outline, literature, plotting (only with plotting), section_writing,
refinement, compile.

Progress is recorded in ``<base_dir>/run_state.json``::

    {
      "version": 1,
      "status": "running" | "done" | "failed" | "interrupted",
      "created_at": <epoch>, "updated_at": <epoch>,
      "source_date_epoch": <int>,       # fixed PDF timestamps, see below
      "config": {...},                  # the arguments of the run
      "stages": {
        "<stage>": {
          "status": "pending" | "running" | "done" | "failed" | "interrupted",
          "input_hash": "<sha256>",     # see below
          "inputs": {"<label>": "<short hash or value>", ...},
          "outputs": {"<path relative to base_dir>": "<sha256>", ...},
          "attempts": <int>, "started_at": ..., "finished_at": ...,
          "duration_sec": ..., "error": "<last error, if any>"
        }, ...
      }
    }

A stage is skipped when its record is ``done``, its input hash matches, its
recorded output files still exist with the recorded content, and no earlier
stage ran in this invocation; once any stage runs, every later stage runs
too (with the call cache on, re-running a stage whose inputs did not change
costs no model calls). The input hash covers the stage's input files (by
content), the model names, the backend each model resolves to, other
settings it uses, and the source of the agent and prompt modules it runs,
so editing a prompt reruns its stage and everything after it.

Each stage is attempted up to ``MAX_STAGE_ATTEMPTS`` times. A
``RunStopError`` (raised, or swallowed by an agent) is never retried: the
stage is marked ``interrupted`` and the run stops so it can be resumed. It
is either a ``UsageLimitError`` (wait for the limit to reset) or a
``FatalBackendError`` (fix the setup first, e.g. log in to an agent CLI,
install it, or set a model it knows); ``run_state.json`` records which in
``"stop": {"reason": ..., "message": ...}``.

The run also sets ``SOURCE_DATE_EPOCH``/``FORCE_SOURCE_DATE`` (unless already
set) to a timestamp fixed at the run's creation, so that pdfTeX writes the
same bytes for the same source on every attempt; otherwise the PDFs sent to
the refinement model would differ on resume and miss the call cache.
"""

import hashlib
import json
import os
import os.path as osp
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional

from methods.agents.content_refinement_agent import ContentRefinementAgent
from methods.agents.literature_review_agent import HybridLiteratureAgent
from utils import literature_sources
from methods.agents.outline_agent import OutlineAgent
from methods.agents.plotting_agent import PlottingAgent
from methods.agents.section_writing_agent import SectionWritingAgent
from methods.run_state import (  # noqa: F401  (re-exported for callers)
    ALL_STAGES,
    CACHE_DIRNAME,
    STATE_FILENAME,
    RunState,
    hash_path,
    interrupted_stage,
    load_state,
    reset_run,
)
from utils import llm
from utils.config import IMAGE_OPT_IN_HINT, OrchestraConfig, active_config
from utils.os_sandbox import SandboxUnavailableError, resolve_isolation
from utils.figure_geometry import probe_page_geometry
from utils.plot_sandbox import reset_used_isolation, tikz_preflight, used_isolation

MAX_STAGE_ATTEMPTS = 3
_SDE_OWNER_VAR = "_PAPER_ORCHESTRA_SET_SOURCE_DATE_EPOCH"

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))

# Source files whose text (prompts and the agent code that builds the
# prompts) feeds each stage's input hash.
STAGE_SOURCES = {
    "outline": [
        "methods/agents/outline_agent.py",
        "methods/prompts/outline_agent.py",
    ],
    "literature": [
        "methods/agents/literature_review_agent.py",
        "methods/prompts/literature_review_agent.py",
        "utils/latex_checks.py",
        "utils/literature_sources.py",
        "utils/scholar_utils.py",
        "utils/bibtex.py",
    ],
    "plotting": [
        "methods/agents/plotting_agent.py",
        "utils/paper_banana_utils.py",
        "utils/diagram_renderers.py",
        "utils/plot_sandbox.py",
    ],
    "section_writing": [
        "methods/agents/section_writing_agent.py",
        "methods/prompts/section_writing_agent.py",
        "utils/latex_checks.py",
    ],
    "refinement": [
        "methods/agents/content_refinement_agent.py",
        "methods/prompts/content_refinement_agent.py",
        "autoraters/agent_review.py",
        "utils/latex_checks.py",
    ],
    "compile": [],
}


def stages_for(use_plotting: bool) -> List[str]:
    return [s for s in ALL_STAGES if use_plotting or s != "plotting"]


@dataclass
class PaperConfig:
    base_dir: str
    latex_template_dir: str
    idea_filename: str = "idea_dense.md"
    experimental_log_filename: str = "experimental_log.md"
    # Models: None takes the role from the active configuration
    # (paper-orchestra.toml or the built-in defaults); see resolve_models.
    writer_model_name: Optional[str] = None
    reflection_model_name: Optional[str] = None
    research_cutoff: str = "2024-11"
    use_plotting: bool = False
    plotting_model_name: Optional[str] = None
    # None: as configured (off unless [image] is set); a name turns image
    # generation on with that model; False: off.
    image_model_name: Any = None
    plotting_max_critic_rounds: int = 2
    max_reflections: int = 3
    # Stop refining early (None: off; see ContentRefinementAgent).
    refinement_patience: Optional[int] = None
    fast_model_name: Optional[str] = None
    reference_dir: Optional[str] = None
    # "matplotlib" or "tikz": draws diagrams when image generation is off;
    # None: [plotting] diagram_renderer (or its default).
    diagram_renderer: Optional[str] = None
    # Paper metadata sources in order; None: the default chain.
    literature_sources: Optional[List[str]] = None
    resolve_venues: Optional[bool] = None  # None: as configured (default on)


def resolve_models(config: "PaperConfig", llm_config: OrchestraConfig) -> "PaperConfig":
    """Fills unset models from the configuration.

    A model passed as a plain name keeps the configured backend of its role
    (a --*_model_name flag changes the model, not the backend); a ModelSpec
    keeps its own. The image model ends up a ModelSpec or False (off).
    """

    def pick(role, value):
        configured = llm_config.role(role)
        if value is None:
            return configured
        if getattr(value, "backend", None) is not None:
            return value
        return llm.ModelSpec(str(value), configured.backend)

    image = config.image_model_name
    if image is None:
        image = llm_config.image_spec()
    elif image is not False and getattr(image, "backend", None) is None:
        configured = llm_config.image_spec()
        image = llm.ModelSpec(str(image), configured.backend if configured else None)
    return replace(
        config,
        writer_model_name=pick("writer", config.writer_model_name),
        reflection_model_name=pick("reflection", config.reflection_model_name),
        plotting_model_name=pick("plotting", config.plotting_model_name),
        fast_model_name=pick("fast", config.fast_model_name),
        image_model_name=image if image is not None else False,
        reference_dir=config.reference_dir or llm_config.reference_dir,
        diagram_renderer=config.diagram_renderer or llm_config.diagram_renderer_name(),
        literature_sources=config.literature_sources or llm_config.literature_sources,
        resolve_venues=(
            config.resolve_venues
            if config.resolve_venues is not None
            else llm_config.resolve_venues
        ),
    )


# --- hashing ---------------------------------------------------------------


def _source_hash(rel_paths: List[str]) -> Dict[str, Optional[str]]:
    return {rel: hash_path(osp.join(REPO_ROOT, rel)) for rel in rel_paths}


def _digest(material: dict) -> str:
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, default=str).encode()
    ).hexdigest()


# --- the stages --------------------------------------------------------------


@dataclass
class Stage:
    name: str
    inputs: Callable[[], dict]  # label -> path (hashed) or value
    outputs: Callable[[], List[str]]  # files relative to base_dir
    run: Callable[[], None]
    path_inputs: List[str] = field(default_factory=list)  # labels that are paths
    # Extra facts recorded in the stage's run_state entry when it finishes
    # (not hashed), e.g. which sandbox the figure code ran in.
    record: Optional[Callable[[], dict]] = None


class PaperPipeline:
    def __init__(self, config: PaperConfig):
        self.config = config
        c = config
        self.base_dir = c.base_dir
        self.materials_dir = osp.join(c.base_dir, "raw_materials")
        self.latex_writeup_dir = osp.join(c.base_dir, "latex_writeup")
        self.figures_dir = osp.join(self.latex_writeup_dir, "figures")
        self.lit_dir = osp.join(c.base_dir, "literature_agent_output")
        self.refinement_dir = osp.join(c.base_dir, "content_refinement_workdir")
        self.idea_path = osp.join(self.materials_dir, c.idea_filename)
        self.log_path = osp.join(self.materials_dir, c.experimental_log_filename)
        self.template_tex = osp.join(c.latex_template_dir, "template.tex")
        self.guidelines = osp.join(c.latex_template_dir, "guidelines.md")
        self.outline_v0 = osp.join(c.base_dir, "outline_v0.json")
        self.outline_path = osp.join(c.base_dir, "outline.json")
        self.plotting_results = osp.join(c.base_dir, "plotting_results.json")
        self.raw_draft = osp.join(self.latex_writeup_dir, "raw_draft_paper.tex")
        self.refined_pdf = osp.join(self.refinement_dir, "final_refined_paper.pdf")
        self.final_pdf = osp.join(c.base_dir, "final_paper.pdf")

    # -- checks -------------------------------------------------------------

    def check_inputs(self) -> None:
        c = self.config
        assert osp.exists(self.materials_dir), (
            f"Please make sure '{self.materials_dir}' exists!"
        )
        assert osp.exists(self.guidelines), (
            f"No guidelines file detected at '{self.guidelines}'!"
        )
        assert osp.exists(self.template_tex), (
            f"No template file detected at '{self.template_tex}'!"
        )
        assert osp.exists(self.idea_path), (
            f"No idea file detected at '{self.idea_path}'!"
        )
        assert osp.exists(self.log_path), (
            f"No experimental log file detected at '{self.log_path}'!"
        )

    @staticmethod
    def _backend(model) -> Optional[str]:
        if model is False or model is None:
            return None
        return llm.resolve_backend_name(str(model), getattr(model, "backend", None))

    # -- stage definitions ----------------------------------------------------

    def stages(self) -> List[Stage]:
        c = self.config
        lit_files = [
            "outline_v1.json",
            "updated_template.tex",
            "references.bib",
            "citation_map.json",
        ]
        stages = [
            Stage(
                "outline",
                inputs=lambda: {
                    "idea": self.idea_path,
                    "experimental_log": self.log_path,
                    "template": self.template_tex,
                    "guidelines": self.guidelines,
                    "model": c.writer_model_name,
                    "backend": self._backend(c.writer_model_name),
                    "research_cutoff": c.research_cutoff,
                },
                path_inputs=["idea", "experimental_log", "template", "guidelines"],
                outputs=lambda: ["outline_v0.json"],
                run=self.run_outline,
            ),
            Stage(
                "literature",
                inputs=lambda: {
                    "outline": self.outline_v0,
                    "idea": self.idea_path,
                    "experimental_log": self.log_path,
                    "template": self.template_tex,
                    "guidelines": self.guidelines,
                    "model": c.writer_model_name,
                    "backend": self._backend(c.writer_model_name),
                    "discovery_model": c.fast_model_name,
                    "discovery_backend": self._backend(c.fast_model_name),
                    "research_cutoff": c.research_cutoff,
                    # The effective order (with Semantic Scholar first when
                    # its key is set); the key itself is never hashed.
                    "literature_sources": literature_sources.resolve_order(
                        c.literature_sources
                    ),
                    "resolve_venues": c.resolve_venues is not False,
                },
                path_inputs=[
                    "outline",
                    "idea",
                    "experimental_log",
                    "template",
                    "guidelines",
                ],
                outputs=lambda: (
                    ["outline.json"]
                    + [osp.join("literature_agent_output", f) for f in lit_files]
                ),
                run=self.run_literature,
            ),
        ]
        if c.use_plotting:
            stages.append(
                Stage(
                    "plotting",
                    inputs=lambda: {
                        "outline": self.outline_v0,
                        "raw_materials": self.materials_dir,
                        # Figures are sized for the template's text width.
                        "template": self.template_tex,
                        "model": c.plotting_model_name,
                        "backend": self._backend(c.plotting_model_name),
                        "image_model": (
                            str(c.image_model_name)
                            if c.image_model_name is not False
                            else None
                        ),
                        "image_backend": self._backend(c.image_model_name),
                        "reference_dir": c.reference_dir,
                        # Only used when there is no image model, but part
                        # of the hash either way (it is cheap to rerun).
                        "diagram_renderer": c.diagram_renderer,
                        "max_critic_rounds": c.plotting_max_critic_rounds,
                        # [plotting] sandbox is deliberately not here: the
                        # isolation level does not change the rendered bytes.
                    },
                    path_inputs=["outline", "raw_materials", "template"],
                    outputs=self.plotting_outputs,
                    run=self.run_plotting,
                    record=lambda: {"figure_code_isolation": used_isolation()},
                )
            )
        figure_inputs = (
            {
                "plotting_results": self.plotting_results,
                "plots": osp.join(self.base_dir, "figures"),
            }
            if c.use_plotting
            else {"raw_figures": osp.join(self.materials_dir, "figures")}
        )
        stages += [
            Stage(
                "section_writing",
                inputs=lambda: {
                    "literature_output": self.lit_dir,
                    "template_dir": c.latex_template_dir,
                    "idea": self.idea_path,
                    "experimental_log": self.log_path,
                    **figure_inputs,
                    "model": c.writer_model_name,
                    "backend": self._backend(c.writer_model_name),
                    "use_plotting": c.use_plotting,
                },
                path_inputs=[
                    "literature_output",
                    "template_dir",
                    "idea",
                    "experimental_log",
                    *figure_inputs,
                ],
                outputs=lambda: [osp.join("latex_writeup", "raw_draft_paper.tex")],
                run=self.run_section_writing,
            ),
            Stage(
                "refinement",
                inputs=lambda: {
                    "latex_writeup": self.latex_writeup_dir,
                    "experimental_log": self.log_path,
                    "citation_map": osp.join(self.lit_dir, "citation_map.json"),
                    "model": c.reflection_model_name,
                    "backend": self._backend(c.reflection_model_name),
                    "max_reflections": c.max_reflections,
                    "refinement_patience": c.refinement_patience,
                },
                path_inputs=["latex_writeup", "experimental_log", "citation_map"],
                outputs=lambda: [
                    osp.join("content_refinement_workdir", "final_refined_paper.pdf"),
                    osp.join("content_refinement_workdir", "final_refined_paper.tex"),
                ],
                run=self.run_refinement,
            ),
            Stage(
                "compile",
                inputs=lambda: {"refined_pdf": self.refined_pdf},
                path_inputs=["refined_pdf"],
                outputs=lambda: ["final_paper.pdf"],
                run=self.run_compile,
            ),
        ]
        return stages

    def plotting_outputs(self) -> List[str]:
        outputs = ["plotting_results.json"]
        try:
            with open(self.plotting_results, "r", encoding="utf-8") as f:
                results = json.load(f)
            for r in results:
                outputs += [
                    r[key]
                    for key in ("image_path", "preview_path", "source_path")
                    if r.get(key)
                ]
        except (OSError, ValueError):
            pass
        return outputs

    # -- stage bodies ---------------------------------------------------------

    def run_outline(self) -> None:
        c = self.config
        OutlineAgent(model_name=c.writer_model_name, cutoff_date=c.research_cutoff).run(
            idea_file=self.idea_path,
            experimental_log_file=self.log_path,
            latex_template_file=self.template_tex,
            conference_guidelines_file=self.guidelines,
            output_filepath=self.outline_v0,
        )
        # outline.json is what users and the frontend look at; the literature
        # stage replaces it with the version carrying citation candidates.
        shutil.copy(self.outline_v0, self.outline_path)

    def run_literature(self) -> None:
        c = self.config
        print("[DEBUG] Starting run_literature_agent")
        HybridLiteratureAgent(
            idea_path=self.idea_path,
            experimental_log_path=self.log_path,
            latex_template_path=self.template_tex,
            conference_guidelines_path=self.guidelines,
            output_dir=self.lit_dir,
            model_name=c.writer_model_name,
            max_workers=3,
            discovery_model_name=c.fast_model_name,
            literature_sources=c.literature_sources,
            resolve_venues=c.resolve_venues is not False,
        ).run(outline_path=self.outline_v0, cutoff_date=c.research_cutoff)
        shutil.copy(osp.join(self.lit_dir, "outline_v1.json"), self.outline_path)
        print("[DEBUG] Finished run_literature_agent")

    def run_plotting(self) -> None:
        c = self.config
        print("[DEBUG] Starting run_plotting_agent")
        reset_used_isolation()
        geometry = probe_page_geometry(c.latex_template_dir)
        print(
            f"Figures sized for a {geometry.textwidth_cm:.1f} cm text width"
            + (
                f" and {geometry.columnwidth_cm:.1f} cm columns"
                if geometry.two_column
                else ""
            )
            + ("" if geometry.probed else " (default; the template was not measured)")
        )
        PlottingAgent(
            model_name=c.plotting_model_name,
            image_model_name=c.image_model_name,
            max_critic_rounds=c.plotting_max_critic_rounds,
            reference_dir=c.reference_dir,
            diagram_renderer=c.diagram_renderer,
            page_geometry=geometry,
        ).run(
            outline_json_path=self.outline_v0,
            raw_materials_dir=self.materials_dir,
            output_filepath=self.plotting_results,
        )
        print("[DEBUG] Finished run_plotting_agent")

    def _assemble_latex_writeup(self) -> None:
        """Builds latex_writeup/ from the template, the figures and the
        literature outputs (it is owned by this stage, so rebuilt from
        scratch each time the stage runs)."""
        c = self.config
        if osp.exists(self.latex_writeup_dir):
            shutil.rmtree(self.latex_writeup_dir)
        shutil.copytree(c.latex_template_dir, self.latex_writeup_dir)

        if c.use_plotting:
            os.makedirs(self.figures_dir, exist_ok=True)
            with open(self.plotting_results, "r", encoding="utf-8") as f:
                plot_results = json.load(f)
            figures_info = []
            for plot_obj in plot_results:
                if "image_path" in plot_obj:
                    src_plot = osp.join(self.base_dir, plot_obj["image_path"])
                    dst_plot = osp.join(self.latex_writeup_dir, plot_obj["image_path"])
                    if osp.exists(src_plot):
                        os.makedirs(osp.dirname(dst_plot), exist_ok=True)
                        shutil.copy(src_plot, dst_plot)
                        # A vector figure's raster preview (same stem, .jpg),
                        # which the section writer shows to the model.
                        if plot_obj.get("preview_path"):
                            src_prev = osp.join(self.base_dir, plot_obj["preview_path"])
                            if osp.exists(src_prev):
                                shutil.copy(
                                    src_prev,
                                    osp.join(
                                        self.latex_writeup_dir, plot_obj["preview_path"]
                                    ),
                                )
                        figures_info.append(
                            {
                                "name": osp.basename(dst_plot),
                                "caption": plot_obj.get("caption", ""),
                                # Drawn at this printed width: include it at
                                # its natural size (no width= scaling).
                                # placement "full" = text width (figure* in
                                # two-column templates), "column" = column.
                                "width_cm": plot_obj.get("printed_width_cm"),
                                "placement": plot_obj.get("placement"),
                            }
                        )
            with open(osp.join(self.figures_dir, "info.json"), "w") as f:
                json.dump(figures_info, f, indent=4)
        else:
            raw_figures = osp.join(self.materials_dir, "figures")
            if osp.exists(raw_figures):
                shutil.copytree(raw_figures, self.figures_dir, dirs_exist_ok=True)

        shutil.copy(
            osp.join(self.lit_dir, "updated_template.tex"),
            osp.join(self.latex_writeup_dir, "template.tex"),
        )
        shutil.copy(
            osp.join(self.lit_dir, "references.bib"),
            osp.join(self.latex_writeup_dir, "references.bib"),
        )

    def run_section_writing(self) -> None:
        c = self.config
        self._assemble_latex_writeup()
        SectionWritingAgent(
            outline_path=osp.join(self.lit_dir, "outline_v1.json"),
            template_path=osp.join(self.latex_writeup_dir, "template.tex"),
            idea_path=self.idea_path,
            experimental_log_path=self.log_path,
            citation_map_path=osp.join(self.lit_dir, "citation_map.json"),
            figures_info_path=osp.join(self.figures_dir, "info.json"),
            guidelines_path=osp.join(self.latex_writeup_dir, "guidelines.md"),
            model_name=c.writer_model_name,
        ).run(output_path=self.raw_draft)

    def run_refinement(self) -> None:
        c = self.config
        if osp.exists(self.refinement_dir):
            shutil.rmtree(self.refinement_dir)
        os.makedirs(self.refinement_dir, exist_ok=True)
        shutil.copytree(self.latex_writeup_dir, self.refinement_dir, dirs_exist_ok=True)
        output_pdf = ContentRefinementAgent(
            experimental_log_path=self.log_path,
            citation_map_path=osp.join(self.lit_dir, "citation_map.json"),
            guidelines_path=osp.join(self.latex_writeup_dir, "guidelines.md"),
            model_name=c.reflection_model_name,
            max_reflections=c.max_reflections,
            refinement_patience=c.refinement_patience,
            work_dir=self.refinement_dir,
        ).run(texfile_path=self.raw_draft)
        assert osp.exists(output_pdf), (
            f"Content Refinement Agent failed to produce final PDF at {output_pdf}!"
        )

    def run_compile(self) -> None:
        print(
            f" >> Copying final PDF from  {self.refined_pdf} to {self.final_pdf}...\n"
        )
        shutil.copy(self.refined_pdf, self.final_pdf)
        print(" >> Final PDF saved to:\n", self.final_pdf)


# --- the runner ----------------------------------------------------------------


def _stage_inputs(stage: Stage) -> tuple:
    raw = stage.inputs()
    material, summary = {}, {}
    for label, value in raw.items():
        if label in stage.path_inputs:
            h = hash_path(value)
            material[label] = h
            summary[label] = h[:12] if h else None
        else:
            material[label] = value
            summary[label] = value
    material["sources"] = _source_hash(STAGE_SOURCES[stage.name])
    return _digest(material), summary


def _output_hashes(base_dir: str, rel_paths: List[str]) -> Dict[str, Optional[str]]:
    return {rel: hash_path(osp.join(base_dir, rel)) for rel in rel_paths}


def _can_skip(state: RunState, stage: Stage, input_hash: str) -> bool:
    record = state.stage(stage.name)
    if record.get("status") != "done" or record.get("input_hash") != input_hash:
        return False
    recorded = record.get("outputs") or {}
    if not recorded:
        return False
    current = _output_hashes(state.base_dir, list(recorded))
    return all(h is not None for h in current.values()) and current == recorded


def _run_stage(state: RunState, stage: Stage, input_hash: str, summary: dict) -> str:
    """Runs one stage with retries. Returns its final status."""
    attempts = state.stage(stage.name).get("attempts", 0)
    for attempt in range(1, MAX_STAGE_ATTEMPTS + 1):
        started = time.time()
        state.update_stage(
            stage.name,
            status="running",
            input_hash=input_hash,
            inputs=summary,
            outputs={},
            attempts=attempts + attempt,
            started_at=started,
            finished_at=None,
            error=None,
        )
        print(
            f"\n=== Stage '{stage.name}' (attempt {attempt}/{MAX_STAGE_ATTEMPTS}) ==="
        )
        error = None
        try:
            stage.run()
        except llm.RunStopError as e:
            error = e
        except Exception as e:
            error = e
            print(f"[Stage {stage.name}] EXCEPTION:")
            print(traceback.format_exc())
        except BaseException as e:  # Ctrl-C and friends: record, then stop.
            state.update_stage(
                stage.name, status="interrupted", error=repr(e), finished_at=time.time()
            )
            raise

        finished = time.time()
        stop = llm.stop_error()
        if stop is not None:
            usage = isinstance(stop, llm.UsageLimitError)
            label = "Usage limit" if usage else "Stopped"
            state.update_stage(
                stage.name,
                status="interrupted",
                error=f"{label}: {stop}",
                finished_at=finished,
                duration_sec=finished - started,
            )
            state.update(stop={"reason": stop.reason, "message": str(stop)})
            if usage:
                print(f"[Stage {stage.name}] Stopped: usage limit reached ({stop}).")
            else:
                print(f"[Stage {stage.name}] Stopped: {stop}")
            return "interrupted"

        if error is None:
            outputs = _output_hashes(state.base_dir, stage.outputs())
            missing = [rel for rel, h in outputs.items() if h is None]
            if not missing:
                state.update_stage(
                    stage.name,
                    status="done",
                    outputs=outputs,
                    finished_at=finished,
                    duration_sec=finished - started,
                    **(stage.record() if stage.record else {}),
                )
                return "done"
            error = RuntimeError(f"stage outputs missing: {', '.join(missing)}")
            print(f"[Stage {stage.name}] {error}")

        state.update_stage(
            stage.name,
            status="failed",
            error=f"{type(error).__name__}: {error}",
            finished_at=finished,
            duration_sec=finished - started,
        )
        if isinstance(error, llm.RequestRefusedError):
            # The provider refused a prompt this stage sends; rerunning the
            # stage would send it again. The prompt has to change.
            print(
                f"[Stage {stage.name}] Not retrying: the model provider refused "
                f"a request this stage makes ({error})."
            )
            break
        if attempt < MAX_STAGE_ATTEMPTS:
            print(f"[Stage {stage.name}] Trying the stage again...")
    print(f"Stage '{stage.name}' failed after {attempt} attempt(s). Stop here.")
    return "failed"


def _prepare_run_dir(base_dir: str) -> RunState:
    state = RunState.load(base_dir)
    if state is None:
        # Fresh run (or an output dir from before run_state.json existed):
        # start clean, as the pipeline always did.
        for name in ("latex_writeup",):
            if osp.isdir(osp.join(base_dir, name)):
                shutil.rmtree(osp.join(base_dir, name))
        if osp.exists(osp.join(base_dir, "final_paper.pdf")):
            os.remove(osp.join(base_dir, "final_paper.pdf"))
        os.makedirs(base_dir, exist_ok=True)
        state = RunState.create(base_dir)
    else:
        print(f"Resuming the run recorded in {state.path}")
    return state


def run_paper(config: PaperConfig) -> bool:
    """Runs (or resumes) the pipeline for one paper. True on success.

    Returns False when a stage fails after its retries or the run stops on a
    usage limit; run_state.json then says which (status "failed" or
    "interrupted") and the run can be resumed by calling this again.
    """
    llm.reset_stop()
    llm.cache.start_session()
    llm_config = active_config()
    llm.set_max_concurrency(llm_config.max_concurrency)
    config = resolve_models(config, llm_config)
    state = _prepare_run_dir(config.base_dir)
    # Respect a SOURCE_DATE_EPOCH the user set; otherwise use this run's.
    if os.environ.get(_SDE_OWNER_VAR) == "1" or "SOURCE_DATE_EPOCH" not in os.environ:
        os.environ["SOURCE_DATE_EPOCH"] = str(state.data["source_date_epoch"])
        os.environ["FORCE_SOURCE_DATE"] = "1"
        os.environ[_SDE_OWNER_VAR] = "1"

    previous_image = (state.data.get("models") or {}).get("image")
    if config.use_plotting and previous_image and config.image_model_name is False:
        # E.g. a run started when the built-in defaults still generated
        # images implicitly: it does not keep doing so on resume.
        print(
            f"NOTICE: this run used image generation ({previous_image['model']}), "
            "but image generation is not configured now. The plotting stage and "
            "those after it run again, and figures planned as diagrams are "
            f"drawn from code ({config.diagram_renderer}). " + IMAGE_OPT_IN_HINT
        )

    pipeline = PaperPipeline(config)
    names = stages_for(config.use_plotting)
    state.data["config"] = _config_record(config)
    # The configuration the run used (paper-orchestra.toml after flags), so
    # the CLI can resume with it, and what each role resolved to.
    state.data["llm_config"] = llm_config.to_dict()
    state.data["models"] = {
        role: {"model": str(spec), "backend": PaperPipeline._backend(spec)}
        for role, spec in [
            ("writer", config.writer_model_name),
            ("reflection", config.reflection_model_name),
            ("plotting", config.plotting_model_name),
            ("fast", config.fast_model_name),
            ("image", config.image_model_name or None),
        ]
        if spec is not None
    }
    # Drop records of stages this configuration does not have (e.g. plotting
    # from an earlier run with plotting enabled).
    state.data["stages"] = {
        n: state.data["stages"][n] for n in names if n in state.data["stages"]
    }
    state.update(status="running", stop=None)

    try:
        pipeline.check_inputs()
    except AssertionError as e:
        print(f"EXCEPTION in perform_writeup: {e}")
        state.update(status="failed", error=str(e))
        return False

    problem = plotting_preflight(config)
    if problem:
        print(f"Error: {problem}")
        state.update(status="failed", error=problem)
        return False

    run_start = time.time()
    stages = {s.name: s for s in pipeline.stages()}
    order = [n for n in names if n in stages]
    rerun_from_here = False
    i = 0
    while i < len(order):
        # literature and plotting both depend only on the outline: run them
        # side by side, as the pipeline always did.
        group = [order[i]]
        if (
            order[i] == "literature"
            and i + 1 < len(order)
            and order[i + 1] == "plotting"
        ):
            group.append("plotting")

        to_run = []
        for name in group:
            stage = stages[name]
            input_hash, summary = _stage_inputs(stage)
            if not rerun_from_here and _can_skip(state, stage, input_hash):
                print(f"=== Stage '{name}': up to date, skipped ===")
                continue
            to_run.append((stage, input_hash, summary))

        if to_run:
            rerun_from_here = True
            if len(to_run) == 1:
                statuses = [_run_stage(state, *to_run[0])]
            else:
                with ThreadPoolExecutor(max_workers=len(to_run)) as executor:
                    futures = [
                        executor.submit(_run_stage, state, *args) for args in to_run
                    ]
                    statuses = [f.result() for f in futures]
            if "interrupted" in statuses:
                state.update(status="interrupted")
                return False
            if "failed" in statuses:
                state.update(status="failed")
                return False
        i += len(group)

    _write_time_breakdown(config.base_dir, state, order, run_start)
    state.update(status="done")
    return True


def _write_time_breakdown(base_dir: str, state: RunState, order, run_start) -> None:
    time_log = {"Start_Time_Absolute": run_start}
    for name in order:
        time_log[name] = state.stage(name).get("duration_sec")
    time_log["Total_Time_Span"] = time.time() - run_start
    with open(osp.join(base_dir, "time_breakdown.json"), "w") as f:
        json.dump(time_log, f, indent=4)


def _config_record(config: PaperConfig) -> dict:
    record = asdict(config)
    for key, value in record.items():
        if isinstance(value, llm.ModelSpec):
            record[key] = str(value)
    return record


def plotting_preflight(config: PaperConfig) -> Optional[str]:
    """What prevents the plotting stage from running here, or None.

    Checked once at start (cheap, cached) so that a missing TeX setup or an
    unavailable required sandbox fails the run before any model call,
    instead of degrading figures later.
    """
    if not config.use_plotting:
        return None
    level = active_config().sandbox_level()
    try:
        resolve_isolation(level)
    except SandboxUnavailableError as e:
        return str(e)
    if config.image_model_name is False and config.diagram_renderer == "tikz":
        missing = tikz_preflight(level)
        if missing:
            return (
                "diagrams are drawn with TikZ ([plotting] diagram_renderer = "
                f'"tikz", the default), but {missing}. Install a TeX '
                "distribution with pdflatex, the standalone class and TikZ "
                "(e.g. TeX Live or MacTeX), or set diagram_renderer = "
                '"matplotlib" in the [plotting] section of paper-orchestra.toml.'
            )
    return None
