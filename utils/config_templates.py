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

"""Starter paper-orchestra.toml files written by ``paper-orchestra init``.

The values are suggestions only: which model does which job is the user's
decision, since it is their plan and budget that pays for it.
"""

from typing import Dict, Optional

from utils.config import DEFAULT_IMAGE_MODEL, DEFAULT_MODELS

# Suggested model per role, by backend. None = no suggestion: the value is
# left empty for the user to fill in.
SUGGESTIONS: Dict[str, Dict[str, Optional[str]]] = {
    "gemini": dict(DEFAULT_MODELS),
    # No OpenAI model names are suggested: the project has not evaluated any.
    "openai": {role: None for role in DEFAULT_MODELS},
    "claude-code": {
        "writer": "opus",
        "reflection": "opus",
        "plotting": "sonnet",
        "fast": "haiku",
        "judge": "opus",
    },
    "codex": {role: "default" for role in DEFAULT_MODELS},
    "opencode": {role: "default" for role in DEFAULT_MODELS},
}

TEMPLATE_BACKENDS = list(SUGGESTIONS)

_BACKEND_NOTES = {
    "gemini": (
        "# These are the models the pipeline has always used with Gemini.\n"
        "# Needs GEMINI_API_KEY (or VERTEX_AI_PROJECT/VERTEX_AI_LOCATION)."
    ),
    "openai": (
        "# The project does not suggest OpenAI models: fill in the models you\n"
        "# want to use for each role (an empty value is an error for this\n"
        "# backend). Needs OPENAI_API_KEY. The OpenAI backend has no web search,\n"
        '# so give the "fast" role a backend that does (e.g. gemini).'
    ),
    "claude-code": (
        "# Runs every call through the Claude Code CLI you are logged in to.\n"
        '# Model aliases: "opus", "sonnet", "haiku", "fable"; or a full model\n'
        "# name. Bigger models cost more of your plan's usage."
    ),
    "codex": (
        "# Runs every call through the Codex CLI you are logged in to.\n"
        '# "default" uses the model Codex is configured with; set a model name\n'
        "# per role to choose explicitly."
    ),
    "opencode": (
        "# Runs every call through opencode, using the model opencode is\n"
        '# configured with ("default"); set a model name per role (in opencode\'s\n'
        "# provider/model form) to choose explicitly."
    ),
}


def _value(model: Optional[str]) -> str:
    if model is None:
        return '""  # fill in'
    return f'"{model}"'


def render_template(backend: str) -> str:
    """A commented starter config for ``backend``."""
    if backend not in SUGGESTIONS:
        raise ValueError(
            f"No template for backend {backend!r}. "
            f"Templates: {', '.join(TEMPLATE_BACKENDS)}."
        )
    s = SUGGESTIONS[backend]
    image_block = (
        f'[image]\nbackend = "gemini"\nmodel = "{DEFAULT_IMAGE_MODEL}"\n'
        if backend == "gemini"
        else (f'# [image]\n# backend = "gemini"\n# model = "{DEFAULT_IMAGE_MODEL}"\n')
    )
    return f"""# paper-orchestra.toml: which model does which job.
#
# These values are SUGGESTIONS. Which models to use is your decision: it is
# your plan and budget that pays for every call. Adapt them freely.
#
# A model of "default" (or "") means "the backend's own default model";
# only agent-CLI backends (claude-code, codex, opencode) have one.
# Command-line flags (--backend, --writer_model_name, ...) override this file.
{_BACKEND_NOTES[backend]}

# Backend used for every role unless a role names its own.
backend = "{backend}"

# Maximum number of model calls running at the same time (optional).
# Unset means unlimited for the API backends.
# max_concurrency = 2

[models]
# Writes the outline, the Introduction/Related Work and all other sections.
# The most important role for paper quality.
writer = {_value(s["writer"])}

# Refines the draft in a loop: the refining model, the simulated peer
# reviewers (several reviews per draft) and the formatting check.
reflection = {_value(s["reflection"])}

# Plans, styles, codes and critiques the figures, and writes their captions
# (only used with --use_plotting true).
plotting = {_value(s["plotting"])}

# Many small calls: literature discovery (needs a backend with web search)
# and citation-title extraction. A cheap, fast model fits.
fast = {_value(s["fast"])}

# Evaluation tools in autoraters/ (not part of the pipeline).
judge = {_value(s["judge"])}

# A role can use a different backend than the default:
# fast = {{ backend = "gemini", model = "{DEFAULT_MODELS["fast"]}" }}

# Image generation for method diagrams (only with --use_plotting true).
# Without an [image] section no images are generated: plots and diagrams
# are drawn from model-written code (see diagram_renderer below).
{image_block}
[plotting]
# Optional path to the PaperBanana reference data used as few-shot examples
# for figures (relative paths are relative to this file). Without it the
# figure agents work without examples.
# reference_dir = "../PaperBanana"
# How diagrams are drawn from code when there is no [image] section:
# "tikz" (default; compiled with pdflatex, needs the standalone class and
# TikZ from a TeX Live or MacTeX install) or "matplotlib".
# diagram_renderer = "tikz"
# Isolation of the model-written figure code: "auto" (default; OS sandbox
# when available: sandbox-exec on macOS, bwrap on Linux), "os" (required)
# or "process" (separate process only).
# sandbox = "auto"

[literature]
# Where the literature stage looks up paper metadata (title match, authors,
# date, venue, abstract, citation count), tried in this order. Sources:
# "semantic_scholar" (needs SEMANTIC_SCHOLAR_API_KEY in practice), "arxiv"
# and "openalex" (both keyless). Unset: Semantic Scholar first when the key
# is set, then arXiv, then OpenAlex.
# sources = ["arxiv", "openalex"]
# Papers still cited as arXiv preprints after the free lookups get a title
# search for a published version (Crossref, then one OpenAlex search each).
# resolve_venues = true
"""
