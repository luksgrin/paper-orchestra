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

import argparse
import importlib.util
import sys
import os
import shutil
import shlex
from datetime import datetime
from pathlib import Path

from methods.run_state import (
    ALL_STAGES,
    CACHE_DIRNAME,
    hash_path,
    interrupted_stage,
    load_state,
    reset_run,
)
from utils.config import (
    CONFIG_FILENAME,
    ConfigError,
    OrchestraConfig,
    activate,
    apply_overrides,
    load_config,
)
from utils.llm.cache import CACHE_DIR_ENV_VAR as _CACHE_DIR_ENV_VAR

# Optional extras of the `paper-orchestra` package, keyed by the top-level
# module they provide. Used to turn a missing SDK into an install hint.
_EXTRA_FOR_MODULE = {
    "google": "gemini",
    "openai": "openai",
    "streamlit": "frontend",
}
_MODULE_FOR_EXTRA = {"gemini": "google.genai", "openai": "openai"}

# Where the LaTeX templates live: `templates/` in a repo checkout, or
# `paper_orchestra_templates/` next to this module in an installed wheel.
_TEMPLATE_ROOTS = [
    Path(__file__).resolve().parent / "templates",
    Path(__file__).resolve().parent / "paper_orchestra_templates",
]


def _install_hint(extra: str, module: str, reason: str = "", extras=None) -> str:
    extras = sorted(set(extras or []) | {extra})
    return (
        f"Error: the Python module '{module}' is not installed; it comes with the "
        f"'{extra}' extra of paper-orchestra.{reason}\n"
        "Install it with one of:\n"
        f"  uv sync {' '.join('--extra ' + e for e in extras)}    (repo checkout)\n"
        f"  uvx --from '.[{','.join(extras)}]' paper-orchestra ...    (one-off run from the repo)\n"
        f"  pip install -e '.[{','.join(extras)}]'    (pip, from the repo)"
    )


def _is_openai_model(model_name: str) -> bool:
    # Same routing heuristic as utils/llm_backend_utils.py.
    name = model_name.lower()
    return "gpt" in name or "o1" in name or "o3" in name


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _extra_for_model(model_name: str, backend=None):
    """The extra whose SDK a call with this model needs, or None.

    An explicit backend wins over the model-name heuristic, as in
    utils.llm.resolve_backend_name. Backends other than gemini/openai need
    no SDK extra.
    """
    if backend:
        return backend if backend in _MODULE_FOR_EXTRA else None
    return "openai" if _is_openai_model(model_name) else "gemini"


def _resolved_backend(spec) -> str:
    from utils.llm import resolve_backend_name

    return resolve_backend_name(str(spec), getattr(spec, "backend", None))


def _backend_extras(specs):
    return {
        e
        for e in (
            _extra_for_model(str(s), _resolved_backend(s)) for s in specs.values()
        )
        if e
    }


def _check_backend_extras(specs):
    """Exits with an install hint if a selected model's SDK is missing."""
    needed = _backend_extras(specs)
    for role, spec in specs.items():
        model = str(spec)
        extra = _extra_for_model(model, _resolved_backend(spec))
        if extra is None:
            continue
        module = _MODULE_FOR_EXTRA[extra]
        if not _module_available(module):
            print(
                _install_hint(
                    extra, module, f" Model '{model}' needs it.", extras=needed
                ),
                file=sys.stderr,
            )
            sys.exit(2)


def _resolve_llm_config(args, previous):
    """paper-orchestra.toml (or --config) with the command-line flags applied.

    A resumed run with no config file keeps the configuration it was started
    with (flags still apply on top), like it keeps its research cutoff.
    """
    try:
        config = load_config(args.config)
        if config.source == "defaults" and previous and previous.get("llm_config"):
            config = OrchestraConfig.from_dict(previous["llm_config"])
            print(
                f"Using the model configuration recorded for this run ({config.source})."
            )
        return apply_overrides(
            config,
            backend=args.backend,
            models={
                "writer": args.writer_model_name,
                "reflection": args.reflection_model_name,
                "plotting": args.plotting_model_name,
                "fast": args.fast_model_name,
            },
            image_model=args.image_model_name,
        )
    except ConfigError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)


def _role_specs(config, use_plotting: bool) -> dict:
    """Role -> ModelSpec for the roles this run uses."""
    roles = ["writer", "reflection", "fast"] + (["plotting"] if use_plotting else [])
    specs = {role: config.role(role) for role in roles}
    image = config.image_spec()
    if use_plotting and image is not None:
        specs["image"] = image
    return specs


def _check_role_backends(specs) -> None:
    """Exits with a clear message for an unknown backend or a missing model."""
    from utils.llm import available_backends, get_backend

    for role, spec in specs.items():
        backend = _resolved_backend(spec)
        if backend not in available_backends():
            print(
                f"Error: the {role} role uses backend '{backend}', which is not "
                f"available. Available: {', '.join(available_backends())}.",
                file=sys.stderr,
            )
            sys.exit(1)
        if not str(spec) and getattr(get_backend(backend), "requires_model", True):
            print(
                f"Error: no model is set for the {role} role, and the '{backend}' "
                "backend has no default model. Set it in paper-orchestra.toml or "
                "with the matching --*_model_name flag.",
                file=sys.stderr,
            )
            sys.exit(2)


def _print_roles(specs) -> None:
    print("Models by role:")
    for role, spec in specs.items():
        print(
            f"  {role:<10} {str(spec) or '(backend default)'}  [{_resolved_backend(spec)}]"
        )


def _import_write_single_paper(use_plotting: bool, models=()):
    """Imports the pipeline, turning a missing optional SDK into an install hint."""
    try:
        if use_plotting:
            from methods.paper_writer_with_plotting import write_single_paper
        else:
            from methods.paper_writer import write_single_paper
    except ModuleNotFoundError as e:
        top = (e.name or "").split(".")[0]
        extra = _EXTRA_FOR_MODULE.get(top)
        if extra is None:
            raise
        print(
            _install_hint(
                extra,
                e.name,
                "",
                extras=_backend_extras(dict(models)),
            ),
            file=sys.stderr,
        )
        sys.exit(2)
    return write_single_paper


def _resolve_template_dir(template_dir: str) -> str:
    """Returns template_dir if it exists, else the bundled template of that name.

    Lets `--latex_template_dir templates/cvpr2025` (or just `cvpr2025`) work
    when the CLI runs outside the repo, e.g. through `uvx`.
    """
    if os.path.isdir(template_dir):
        return template_dir
    name = Path(template_dir)
    if name.parts and name.parts[0] == "templates":
        name = Path(*name.parts[1:])
    if str(name) not in ("", "."):
        for root in _TEMPLATE_ROOTS:
            if (root / name).is_dir():
                return str(root / name)
    available = sorted(
        {
            p.name
            for root in _TEMPLATE_ROOTS
            if root.is_dir()
            for p in root.iterdir()
            if p.is_dir()
        }
    )
    print(
        f"Error: LaTeX template directory '{template_dir}' does not exist. "
        f"Bundled templates: {', '.join(available) or 'none found'}.",
        file=sys.stderr,
    )
    sys.exit(1)


def init_main(argv) -> int:
    """`paper-orchestra init`: write a commented starter paper-orchestra.toml."""
    from utils.config_templates import TEMPLATE_BACKENDS, render_template

    parser = argparse.ArgumentParser(
        prog="paper-orchestra init",
        description="Write a starter paper-orchestra.toml with suggested models "
        "per role for a backend. The suggestions are a starting point: choose "
        "the models that fit your plan and budget.",
    )
    parser.add_argument(
        "--backend",
        default="gemini",
        choices=TEMPLATE_BACKENDS,
        help="Backend to write suggestions for (default: gemini).",
    )
    parser.add_argument(
        "--output",
        default=CONFIG_FILENAME,
        metavar="PATH",
        help=f"Where to write the file (default: ./{CONFIG_FILENAME}).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite an existing file."
    )
    args = parser.parse_args(argv)
    if os.path.exists(args.output) and not args.force:
        print(
            f"Error: {args.output} already exists; use --force to overwrite it.",
            file=sys.stderr,
        )
        return 1
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(render_template(args.backend))
    print(
        f"Wrote {args.output} with suggested models for the '{args.backend}' "
        "backend. Review and adapt it: which models you use is your choice."
    )
    return 0


def main():
    # `paper-orchestra init ...` is the only subcommand; everything else is
    # the pipeline, exactly as before.
    if len(sys.argv) > 1 and sys.argv[1] == "init":
        sys.exit(init_main(sys.argv[2:]))

    parser = argparse.ArgumentParser(
        description="CLI for generating a single paper from the Paper Orchestra pipeline."
    )

    parser.add_argument(
        "--raw_materials_dir",
        required=True,
        help="Directory containing the raw materials (e.g. idea and experimental log).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to output the generated paper. If not specified, an automatic folder is created.",
    )
    parser.add_argument(
        "--latex_template_dir",
        required=True,
        help="Directory containing the LaTeX template (e.g. cvpr2025/iclr2025).",
    )
    parser.add_argument(
        "--idea_filename",
        default="idea_sparse.md",
        help="Filename of the idea document within raw_materials. Default: idea_sparse.md",
    )
    parser.add_argument(
        "--experimental_log_filename",
        default="experimental_log.md",
        help="Filename of the experimental log within raw_materials. Default: experimental_log.md",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help=f"Configuration file mapping roles to models. Default: ./{CONFIG_FILENAME} "
        "if it exists, else built-in defaults. Create one with "
        "`paper-orchestra init`.",
    )
    parser.add_argument(
        "--writer_model_name",
        default=None,
        help="Model for the writer role (outline, literature writing, section "
        "writing). Overrides the config file.",
    )
    parser.add_argument(
        "--reflection_model_name",
        default=None,
        help="Model for the reflection role (refinement loop and its "
        "reviewers). Overrides the config file.",
    )
    parser.add_argument(
        "--fast_model_name",
        default=None,
        help="Model for the fast role (literature discovery with web search, "
        "citation-title extraction). Overrides the config file.",
    )
    parser.add_argument(
        "--research_cutoff",
        default=None,
        help="Year-Month cutoff date for literature review (e.g., 2024-11). If not provided, defaults to current Year-Month.",
    )
    parser.add_argument(
        "--use_plotting",
        type=lambda x: str(x).lower() in ["true", "1", "yes"],
        default=False,
        help="Enable plotting agent workflow to generate figures from code.",
    )
    parser.add_argument(
        "--plotting_model_name",
        default=None,
        help="Model for the plotting role. Overrides the config file.",
    )
    parser.add_argument(
        "--image_model_name",
        default=None,
        help="Image-generation model for diagrams; turns image generation on "
        "(it is off unless configured here or in the [image] section of the "
        "config file, whatever the backend). Overrides the [image] model.",
    )
    parser.add_argument(
        "--plotting_max_critic_rounds",
        type=int,
        default=2,
        help="Maximum critic rounds per figure in the plotting agent (the "
        "critic stops earlier when it finds no material defect).",
    )
    parser.add_argument(
        "--max_reflections",
        type=int,
        default=1,
        help="Maximum content-refinement iterations (review, revise, re-review). "
        "Default: 1 (more iterations rarely changed the simulated review score; "
        "see PLAN.md, phase 8).",
    )
    parser.add_argument(
        "--refinement_patience",
        type=int,
        default=None,
        help="Stop refining early: after this many accepted iterations in a row "
        "without an overall-score gain, or when the refiner reports nothing it "
        "can address. Default: off (run all --max_reflections iterations).",
    )

    parser.add_argument(
        "--backend",
        default=None,
        help="Backend for every role (e.g. gemini, openai), overriding the "
        "config file (the [image] section keeps its own). Default: the config "
        "file, else the PAPER_ORCHESTRA_BACKEND environment variable, else "
        "chosen per model name (gpt/o1/o3 -> openai, otherwise gemini).",
    )
    restart_group = parser.add_mutually_exclusive_group()
    restart_group.add_argument(
        "--restart",
        action="store_true",
        help="Start over in an existing --output_dir: forget the recorded "
        "progress and the cached model calls. (By default, re-running with an "
        "existing --output_dir resumes the run.)",
    )
    restart_group.add_argument(
        "--restart-from",
        "--restart_from",
        dest="restart_from",
        default=None,
        choices=ALL_STAGES,
        metavar="STAGE",
        help="Rerun from STAGE on (with fresh model calls), keeping the "
        "earlier stages of the run in --output_dir. Stages, in order: "
        + ", ".join(ALL_STAGES)
        + ".",
    )

    args = parser.parse_args()

    # Load API keys from a .env in the current directory. The utils modules
    # also load the .env at the repo root, which is the same file when run
    # from a checkout; this makes .env work for installed/uvx runs too.
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.getcwd(), ".env"))

    if args.restart_from == "plotting" and not args.use_plotting:
        print(
            "Error: --restart-from plotting needs --use_plotting true.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not os.path.exists(args.raw_materials_dir):
        print(
            f"Error: Raw materials directory '{args.raw_materials_dir}' does not exist."
        )
        sys.exit(1)

    args.latex_template_dir = _resolve_template_dir(args.latex_template_dir)

    if args.output_dir:
        base_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = f"./paper_output_{timestamp}"

    os.makedirs(base_dir, exist_ok=True)

    # An existing output dir resumes its run unless asked otherwise.
    if args.restart:
        reset_run(base_dir)
    elif args.restart_from:
        if load_state(base_dir) is None:
            print(
                f"Note: no recorded run in {base_dir}; running every stage.",
                file=sys.stderr,
            )
        reset_run(base_dir, from_stage=args.restart_from)
    previous = load_state(base_dir)
    if previous is not None:
        print(f"Resuming the run in {base_dir} (use --restart to start over).")

    llm_config = _resolve_llm_config(args, previous)
    # Published through the environment, so worker processes and every
    # default model lookup see the same configuration.
    activate(llm_config)
    specs = _role_specs(llm_config, args.use_plotting)
    _check_role_backends(specs)
    _check_backend_extras(specs)
    write_single_paper = _import_write_single_paper(args.use_plotting, specs)
    _print_roles(specs)

    if args.research_cutoff is None:
        # A resumed run keeps the cutoff it started with, so that resuming in
        # a later month does not change every prompt.
        stored = (previous or {}).get("config", {}).get("research_cutoff")
        args.research_cutoff = stored or datetime.now().strftime("%Y-%m")

    # Model calls are cached in the output dir so an interrupted run can be
    # resumed without repeating them.
    os.environ[_CACHE_DIR_ENV_VAR] = os.path.abspath(
        os.path.join(base_dir, CACHE_DIRNAME)
    )

    target_raw_materials = os.path.join(base_dir, "raw_materials")
    if os.path.abspath(target_raw_materials) != os.path.abspath(args.raw_materials_dir):
        # Replace the copy only if the source changed, so a resumed run does
        # not touch it; changed materials are then detected by the stages.
        if hash_path(target_raw_materials) != hash_path(args.raw_materials_dir):
            if os.path.exists(target_raw_materials):
                shutil.rmtree(target_raw_materials)
            shutil.copytree(args.raw_materials_dir, target_raw_materials)

    if not args.use_plotting:
        has_figures = False
        figures_dir = os.path.join(args.raw_materials_dir, "figures")
        if os.path.exists(figures_dir):
            for f in os.listdir(figures_dir):
                if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
                    has_figures = True
                    break

        if not has_figures:
            print("\n" + "=" * 80)
            print(
                f"⚠️ WARNING: No figures (.pdf, .png, .jpg) detected in the {figures_dir} directory."
            )
            print(
                "Since you are running WITHOUT plotting, we are using the provided materials directly."
            )
            print(
                f"Please make sure you provide all necessary figures inside {figures_dir}."
            )
            print("If figures are missing, compilation may fail.")
            print(
                f"If you don't have figures, you can use the plotting agent to generate them by running with --use_plotting."
            )
            print("=" * 80 + "\n")

    if args.use_plotting:
        print(f"🚀 Starting Paper Generation (WITH PLOTTING) in {base_dir}")
        ok = write_single_paper(
            base_dir=base_dir,
            latex_template_dir=args.latex_template_dir,
            idea_filename=args.idea_filename,
            experimental_log_filename=args.experimental_log_filename,
            # Models come from the activated configuration.
            research_cutoff=args.research_cutoff,
            plotting_max_critic_rounds=args.plotting_max_critic_rounds,
            max_reflections=args.max_reflections,
            refinement_patience=args.refinement_patience,
        )
    else:
        provided_figures_dir = os.path.join(args.raw_materials_dir, "figures")
        print(
            f"🚀 Starting Paper Generation (WITHOUT PLOTTING), with figures stored in {provided_figures_dir}"
        )
        ok = write_single_paper(
            base_dir=base_dir,
            latex_template_dir=args.latex_template_dir,
            idea_filename=args.idea_filename,
            experimental_log_filename=args.experimental_log_filename,
            research_cutoff=args.research_cutoff,
            max_reflections=args.max_reflections,
            refinement_patience=args.refinement_patience,
        )

    if ok:
        return
    resume_command = _resume_command(sys.argv, base_dir)
    stage = interrupted_stage(base_dir)
    stop = (load_state(base_dir) or {}).get("stop") or {}
    if stage is not None and stop.get("reason") == "fatal":
        print(
            f"\nThe run stopped during the '{stage}' stage because of a problem "
            "that retrying cannot fix:\n\n"
            f"  {stop.get('message')}\n\n"
            f"Completed work is saved in {base_dir}. Fix the cause (for an "
            "agent-CLI backend: install the CLI, log in to it, or set a model "
            "it knows in paper-orchestra.toml), then resume with:\n\n"
            f"  {resume_command}\n",
            file=sys.stderr,
        )
        sys.exit(4)
    if stage is not None:
        print(
            f"\nThe run stopped during the '{stage}' stage because the model "
            "backend reported a usage limit. Completed work is saved in "
            f"{base_dir}. When the limit resets, resume with:\n\n  {resume_command}\n",
            file=sys.stderr,
        )
        sys.exit(3)
    print(
        f"\nThe run failed (see {os.path.join(base_dir, 'run_state.json')}). "
        f"After fixing the cause, resume with:\n\n  {resume_command}\n",
        file=sys.stderr,
    )
    sys.exit(1)


def _resume_command(argv, base_dir) -> str:
    """The command line that resumes this run: the same arguments, without
    --restart/--restart-from, and with --output_dir pointing at base_dir."""
    args, skip = [], False
    for i, arg in enumerate(argv[1:]):
        if skip:
            skip = False
            continue
        if arg == "--restart" or arg.startswith(("--restart-from=", "--restart_from=")):
            continue
        if arg in ("--restart-from", "--restart_from"):
            skip = True
            continue
        args.append(arg)
    if not any(a == "--output_dir" or a.startswith("--output_dir=") for a in args):
        args += ["--output_dir", base_dir]
    program = argv[0]
    prefix = [sys.executable, program] if program.endswith(".py") else [program]
    return shlex.join(prefix + args)


if __name__ == "__main__":
    main()
