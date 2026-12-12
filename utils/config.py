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

"""paper-orchestra.toml: which model (and backend) does which job.

The user decides which models the pipeline spends their resources on; the
project only ships suggestions (``paper-orchestra init``). Lookup order for
the file: ``--config PATH``, then ``./paper-orchestra.toml``, then built-in
defaults (the original Gemini model names, backend chosen by the
model-name heuristic). Image generation is never on by default: it needs an
[image] section or --image_model_name.

Schema::

    backend = "gemini"            # optional: default backend for every role
    max_concurrency = 2           # optional: cap on simultaneous model calls

    [models]                      # optional; role -> model, or a table
    writer = "gemini-3.1-pro-preview"
    fast = { backend = "gemini", model = "gemini-3-flash-preview" }

    [image]                       # optional; absent = no image generation
    backend = "gemini"            # optional (default: chosen by model name)
    model = "gemini-3-pro-image-preview"

    [plotting]
    reference_dir = ""            # optional PaperBanana reference data
    diagram_renderer = "tikz"     # or "matplotlib": draws diagrams from code
                                  # when no [image] model is configured
    sandbox = "auto"              # or "os" / "process": isolation of figure code

    [literature]                  # optional; paper metadata sources, in order
    sources = ["arxiv", "openalex"]   # default: semantic_scholar first when
                                      # SEMANTIC_SCHOLAR_API_KEY is set
    resolve_venues = true             # look up venues of remaining preprints

A model of "" or "default" means "the backend's own default model" (only
backends that have one accept it).

Roles (see ``ROLES``): writer, reflection, plotting, fast, judge.

Precedence: command-line flags > the config file > built-in defaults. For a
role's backend: ``--backend`` > the role's own ``backend`` > the file's
top-level ``backend`` > the ``PAPER_ORCHESTRA_BACKEND`` environment variable
> the model-name heuristic.

The resolved configuration is published to the environment
(``PAPER_ORCHESTRA_CONFIG_JSON``) by ``activate``, so worker processes and
code paths that are not handed a model explicitly (``role_model``) see the
same configuration.
"""

import json
import os
import tomllib
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from utils.llm.registry import BACKEND_ENV_VAR, resolve_backend_name
from utils.llm.types import ModelSpec

CONFIG_FILENAME = "paper-orchestra.toml"
CONFIG_ENV_VAR = "PAPER_ORCHESTRA_CONFIG_JSON"

ROLES = {
    "writer": "outline, literature-review writing (Introduction and Related "
    "Work), section writing",
    "reflection": "content refinement loop: the refining model, its "
    "AgentReview reviewers and the formatting check",
    "plotting": "figure retrieval, planning, styling, plot code, critic and captions",
    "fast": "literature discovery (needs web search), citation-title extraction",
    "judge": "the autoraters (evaluation tools, not part of the pipeline)",
}

# Built-in defaults: the model names the pipeline always used.
DEFAULT_MODELS = {
    "writer": "gemini-3.1-pro-preview",
    "reflection": "gemini-3.1-pro-preview",
    "plotting": "gemini-3.1-pro-preview",
    "fast": "gemini-3-flash-preview",
    "judge": "gemini-3.1-pro-preview",
}
# Suggested in the gemini init template only; never used implicitly.
DEFAULT_IMAGE_MODEL = "gemini-3-pro-image-preview"

# How to turn image generation on, for warnings and notices.
IMAGE_OPT_IN_HINT = (
    "To generate diagrams, add to paper-orchestra.toml:\n"
    "    [image]\n"
    '    backend = "gemini"\n'
    f'    model = "{DEFAULT_IMAGE_MODEL}"\n'
    "(or start from `paper-orchestra init --backend gemini`, whose template "
    "has this section), or pass --image_model_name."
)

_TOP_KEYS = {
    "backend",
    "max_concurrency",
    "models",
    "image",
    "plotting",
    "literature",
}

# Renderers for code-drawn diagrams (utils/diagram_renderers.py).
DIAGRAM_RENDERERS = ("matplotlib", "tikz")
DEFAULT_DIAGRAM_RENDERER = "tikz"

# Isolation of figure code (utils/os_sandbox.py): OS sandbox when available
# ("auto"), required ("os"), or process-level only ("process").
SANDBOX_LEVELS = ("auto", "os", "process")
DEFAULT_SANDBOX_LEVEL = "auto"

# Paper metadata sources for the literature stage (utils/literature_sources.py).
LITERATURE_SOURCES = ("semantic_scholar", "arxiv", "openalex")


class ConfigError(ValueError):
    """paper-orchestra.toml is missing or invalid."""


@dataclass(frozen=True)
class Setting:
    model: str
    backend: Optional[str] = None


@dataclass(frozen=True)
class OrchestraConfig:
    backend: Optional[str] = None
    max_concurrency: Optional[int] = None
    models: Dict[str, Setting] = field(default_factory=dict)
    image: Optional[Setting] = None
    image_explicit: bool = False  # an [image] section (or flag) was given
    reference_dir: Optional[str] = None
    # None: DEFAULT_DIAGRAM_RENDERER (see diagram_renderer_name()).
    diagram_renderer: Optional[str] = None
    # None: DEFAULT_SANDBOX_LEVEL (see sandbox_level()).
    sandbox: Optional[str] = None
    # None: the default chain (depends on SEMANTIC_SCHOLAR_API_KEY).
    literature_sources: Optional[List[str]] = None
    # Look up published venues of papers still cited as preprints.
    resolve_venues: bool = True
    source: str = "defaults"  # path of the file, or "defaults"

    # -- resolution -----------------------------------------------------------

    def role(self, name: str) -> ModelSpec:
        """The model (and backend, if one is configured) for a role."""
        if name not in ROLES:
            raise KeyError(f"Unknown role {name!r}. Roles: {', '.join(ROLES)}.")
        setting = self.models.get(name)
        model = setting.model if setting is not None else DEFAULT_MODELS[name]
        backend = (setting.backend if setting is not None else None) or self.backend
        return ModelSpec(model, backend)

    def default_backend(self) -> Optional[str]:
        """The backend named for all roles, by this config or the environment."""
        return self.backend or os.environ.get(BACKEND_ENV_VAR, "").strip() or None

    def image_spec(self) -> Optional[ModelSpec]:
        """The image model, or None when image generation is off.

        Image generation is opt-in everywhere: it is on only when configured,
        by an [image] section or the --image_model_name flag. There is no
        built-in image model, whatever the backend.
        """
        if self.image is not None:
            return ModelSpec(self.image.model, self.image.backend)
        return None

    def diagram_renderer_name(self) -> str:
        """How diagrams are drawn from code when no image model is set."""
        return self.diagram_renderer or DEFAULT_DIAGRAM_RENDERER

    def sandbox_level(self) -> str:
        """Isolation of model-written figure code: auto, os or process."""
        return self.sandbox or DEFAULT_SANDBOX_LEVEL

    def resolved(self) -> dict:
        """Roles and image as (model, resolved backend): what runs."""

        def describe(spec):
            if spec is None:
                return None
            return {
                "model": str(spec),
                "backend": resolve_backend_name(str(spec), spec.backend),
            }

        return {
            "roles": {name: describe(self.role(name)) for name in ROLES},
            "image": describe(self.image_spec()),
            "max_concurrency": self.max_concurrency,
            "reference_dir": self.reference_dir,
            "diagram_renderer": self.diagram_renderer_name(),
            "sandbox": self.sandbox_level(),
            "literature_sources": self.literature_sources,
            "resolve_venues": self.resolve_venues,
            "source": self.source,
        }

    # -- (de)serialization --------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "max_concurrency": self.max_concurrency,
            "models": {
                k: {"model": v.model, "backend": v.backend}
                for k, v in self.models.items()
            },
            "image": (
                {"model": self.image.model, "backend": self.image.backend}
                if self.image
                else None
            ),
            "image_explicit": self.image_explicit,
            "reference_dir": self.reference_dir,
            "diagram_renderer": self.diagram_renderer,
            "sandbox": self.sandbox,
            "literature_sources": self.literature_sources,
            "resolve_venues": self.resolve_venues,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OrchestraConfig":
        return cls(
            backend=data.get("backend"),
            max_concurrency=data.get("max_concurrency"),
            models={
                k: Setting(v["model"], v.get("backend"))
                for k, v in (data.get("models") or {}).items()
            },
            image=(
                Setting(data["image"]["model"], data["image"].get("backend"))
                if data.get("image")
                else None
            ),
            image_explicit=bool(data.get("image_explicit")),
            reference_dir=data.get("reference_dir"),
            diagram_renderer=data.get("diagram_renderer"),
            sandbox=data.get("sandbox"),
            literature_sources=data.get("literature_sources"),
            resolve_venues=data.get("resolve_venues", True),
            source=data.get("source", "defaults"),
        )


# --- parsing -------------------------------------------------------------------


def _model_name(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where}: the model must be a string, got {value!r}.")
    value = value.strip()
    return "" if value.lower() == "default" else value


def _backend_name(value: Any, where: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: backend must be a non-empty string.")
    return value.strip()


def _check_keys(table: dict, allowed, where: str) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {', '.join(unknown)}. "
            f"Allowed: {', '.join(sorted(allowed))}."
        )


def parse_config(data: dict, source: str = "<config>") -> OrchestraConfig:
    """Validates a parsed TOML document."""
    _check_keys(data, _TOP_KEYS, source)
    backend = _backend_name(data.get("backend"), f"{source}: backend")

    max_concurrency = data.get("max_concurrency")
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ConfigError(
            f"{source}: max_concurrency must be a whole number of at least 1, "
            f"got {max_concurrency!r}."
        )

    models = {}
    table = data.get("models", {})
    if not isinstance(table, dict):
        raise ConfigError(f"{source}: [models] must be a table.")
    for role, value in table.items():
        where = f"{source}: models.{role}"
        if role not in ROLES:
            raise ConfigError(
                f"{source}: unknown role {role!r} in [models]. "
                f"Roles: {', '.join(ROLES)}."
            )
        if isinstance(value, dict):
            _check_keys(value, {"model", "backend"}, where)
            if "model" not in value:
                raise ConfigError(f'{where}: a table needs a model ("" for default).')
            models[role] = Setting(
                _model_name(value["model"], where),
                _backend_name(value.get("backend"), where),
            )
        else:
            models[role] = Setting(_model_name(value, where))

    image = None
    image_table = data.get("image")
    if image_table is not None:
        if not isinstance(image_table, dict):
            raise ConfigError(f"{source}: [image] must be a table.")
        _check_keys(image_table, {"model", "backend"}, f"{source}: [image]")
        if "model" not in image_table:
            raise ConfigError(f"{source}: [image] needs a model.")
        image = Setting(
            _model_name(image_table["model"], f"{source}: image"),
            _backend_name(image_table.get("backend"), f"{source}: image"),
        )

    plotting = data.get("plotting", {})
    if not isinstance(plotting, dict):
        raise ConfigError(f"{source}: [plotting] must be a table.")
    _check_keys(
        plotting,
        {"reference_dir", "diagram_renderer", "sandbox"},
        f"{source}: [plotting]",
    )
    reference_dir = plotting.get("reference_dir") or None
    if reference_dir is not None and not isinstance(reference_dir, str):
        raise ConfigError(f"{source}: plotting.reference_dir must be a string.")
    diagram_renderer = plotting.get("diagram_renderer")
    if diagram_renderer is not None and diagram_renderer not in DIAGRAM_RENDERERS:
        raise ConfigError(
            f"{source}: plotting.diagram_renderer must be one of "
            f"{', '.join(DIAGRAM_RENDERERS)}, got {diagram_renderer!r}."
        )
    sandbox = plotting.get("sandbox")
    if sandbox is not None and sandbox not in SANDBOX_LEVELS:
        raise ConfigError(
            f"{source}: plotting.sandbox must be one of "
            f"{', '.join(SANDBOX_LEVELS)}, got {sandbox!r}."
        )

    literature = data.get("literature", {})
    if not isinstance(literature, dict):
        raise ConfigError(f"{source}: [literature] must be a table.")
    _check_keys(literature, {"sources", "resolve_venues"}, f"{source}: [literature]")
    resolve_venues = literature.get("resolve_venues", True)
    if not isinstance(resolve_venues, bool):
        raise ConfigError(f"{source}: literature.resolve_venues must be true or false.")
    literature_sources = literature.get("sources")
    if literature_sources is not None:
        where = f"{source}: literature.sources"
        if (
            not isinstance(literature_sources, list)
            or not literature_sources
            or not all(isinstance(x, str) for x in literature_sources)
        ):
            raise ConfigError(f"{where} must be a non-empty list of source names.")
        unknown = [x for x in literature_sources if x not in LITERATURE_SOURCES]
        if unknown:
            raise ConfigError(
                f"{where}: unknown source(s) {', '.join(unknown)}. "
                f"Sources: {', '.join(LITERATURE_SOURCES)}."
            )
        if len(set(literature_sources)) != len(literature_sources):
            raise ConfigError(f"{where}: a source is listed twice.")

    return OrchestraConfig(
        backend=backend,
        max_concurrency=max_concurrency,
        models=models,
        image=image,
        image_explicit=image_table is not None,
        reference_dir=reference_dir,
        diagram_renderer=diagram_renderer,
        sandbox=sandbox,
        literature_sources=literature_sources,
        resolve_venues=resolve_venues,
        source=source,
    )


def find_config(path: Optional[str] = None, cwd: Optional[str] = None) -> Optional[str]:
    """The config file to use: ``path`` (must exist), else ./paper-orchestra.toml."""
    if path:
        if not os.path.isfile(path):
            raise ConfigError(f"Config file {path!r} does not exist.")
        return path
    candidate = os.path.join(cwd or os.getcwd(), CONFIG_FILENAME)
    return candidate if os.path.isfile(candidate) else None


def load_config(
    path: Optional[str] = None, cwd: Optional[str] = None
) -> OrchestraConfig:
    found = find_config(path, cwd)
    if found is None:
        return OrchestraConfig()
    try:
        with open(found, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{found}: not valid TOML: {e}") from e
    config = parse_config(data, source=os.path.abspath(found))
    if config.reference_dir and not os.path.isabs(config.reference_dir):
        # A relative reference_dir is relative to the config file.
        config = replace(
            config,
            reference_dir=os.path.join(
                os.path.dirname(os.path.abspath(found)), config.reference_dir
            ),
        )
    return config


def apply_overrides(
    config: OrchestraConfig,
    backend: Optional[str] = None,
    models: Optional[Dict[str, Optional[str]]] = None,
    image_model: Optional[str] = None,
) -> OrchestraConfig:
    """Applies command-line flags. ``backend`` replaces the backend of every
    text role (the [image] section keeps its own); ``models`` maps roles to
    model names; ``image_model`` turns image generation on with that model."""
    new_models = dict(config.models)
    if backend:
        new_models = {k: Setting(v.model, None) for k, v in new_models.items()}
    for role, model in (models or {}).items():
        if model is None:
            continue
        if role not in ROLES:
            raise ConfigError(f"Unknown role {role!r}.")
        current = new_models.get(role)
        new_models[role] = Setting(
            _model_name(model, f"--{role}_model_name"),
            current.backend if current else None,
        )
    image, image_explicit = config.image, config.image_explicit
    if image_model is not None:
        image = Setting(
            _model_name(image_model, "--image_model_name"),
            config.image.backend if config.image else None,
        )
        image_explicit = True
    return replace(
        config,
        backend=backend or config.backend,
        models=new_models,
        image=image,
        image_explicit=image_explicit,
    )


# --- the active configuration -----------------------------------------------------


def activate(config: OrchestraConfig) -> None:
    """Makes ``config`` the configuration of this process and its children."""
    os.environ[CONFIG_ENV_VAR] = json.dumps(config.to_dict())


def deactivate() -> None:
    os.environ.pop(CONFIG_ENV_VAR, None)


def active_config() -> OrchestraConfig:
    """The activated configuration, else ./paper-orchestra.toml, else defaults."""
    raw = os.environ.get(CONFIG_ENV_VAR)
    if raw:
        return OrchestraConfig.from_dict(json.loads(raw))
    return load_config()


def role_model(role: str) -> ModelSpec:
    """The configured model for ``role`` (used where no model is passed)."""
    return active_config().role(role)


def model_for(role: str, model=None):
    """``model`` if one was given (even an empty "backend default" spec),
    else the configured model for ``role``."""
    return model if model is not None else role_model(role)
