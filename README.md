# <div align="center">🎻 PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing</div>
<div align="center">Yiwen Song<sup>1</sup>, Yale Song<sup>1</sup>, Tomas Pfister<sup>1</sup>, and Jinsung Yoon<sup>1</sup></div>
<div align="center"><sup>1</sup>Google Cloud AI Research</div>
<br><br>

> **About this fork:** this repository is an independently maintained fork of [google-research/paper-orchestra](https://github.com/google-research/paper-orchestra), with modifications (coding-agent backends, resumable runs, uv packaging). It is not affiliated with or endorsed by Google. Like the original, it is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

PaperOrchestra is a multi-agent framework for automated AI research paper writing. It flexibly transforms unconstrained pre-writing materials (ideas and experimental logs) into submission-ready LaTeX manuscripts, including comprehensive literature synthesis and generated visuals, such as plots and conceptual diagrams.

Acting like an orchestrated team of specialized agents, it handles outline generation, literature review, section writing, content refinement, and plotting to close the gap between raw research materials and submission ready papers.

<div align="center">
  <img src="assets/overview.png" alt="PaperOrchestra Overview" width="90%"/>
</div>

## Key Features

- **Multi-Agent Pipeline**: Orchestrates specialized agents (Outline, Literature Review, Section Writing, Content Refinement, Plotting) for end-to-end paper generation.
- **Comprehensive Literature Synthesis**: Automatically searches, prioritizes, and integrates relevant literature into the manuscript.
- **Visuals Generation**: Generates plots and supports the inclusion of conceptual diagrams.
- **LaTeX Automation**: Produces submission-ready LaTeX manuscripts adhering to target conference templates.

## Installation

1.  **Environment Setup (uv, recommended)**: Install [uv](https://docs.astral.sh/uv/), then clone the repository and sync the environment. uv reads `pyproject.toml` and the pinned `uv.lock`, and creates `.venv/` with Python 3.11 (from `.python-version`).
    ```bash
    git clone https://github.com/luksgrin/paper-orchestra.git
    cd paper-orchestra
    uv sync --extra gemini
    ```

    The core install contains only what the pipeline needs regardless of the LLM provider. Provider SDKs and the other tools are optional extras:

    | Extra | Adds | Needed for |
    |---|---|---|
    | `gemini` | `google-genai` | Gemini models (the defaults) |
    | `openai` | `openai` | OpenAI models |
    | `frontend` | `streamlit` | The interactive demo in `frontend/` |
    | `all` | all of the above | Everything |

    Pass one `--extra` per extra (`uv sync --extra gemini --extra frontend`), or `uv sync --all-extras`. Dependencies are declared only in `pyproject.toml` and pinned in `uv.lock`.

    Without uv, `pip install -e ".[gemini]"` (Python 3.11+, in a virtual environment) also works and installs the `paper-orchestra` command; it resolves versions itself instead of using `uv.lock`.

2.  **Environment Variables**: Create a `.env` file in the root of the project (or in the directory you run `paper-orchestra` from) and add your API keys:
    ```env
    # Add keys if you have them, otherwise leave them empty
    # You need to specify related keys if you want to use the model
    # For example, if you want to use Gemini models, you need to specify either VERTEX_AI_PROJECT and VERTEX_AI_LOCATION, or GEMINI_API_KEY
    # If you want to use OpenAI models, you need to specify OPENAI_API_KEY
    
    # Optional literature-metadata keys (see "Literature sources" below)
    SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key
    OPENALEX_API_KEY=your_openalex_api_key
    OPENAI_API_KEY=your_openai_api_key
    VERTEX_AI_PROJECT=your_vertex_ai_project
    VERTEX_AI_LOCATION=your_vertex_ai_location
    GEMINI_API_KEY=your_gemini_api_key

    # if you want to run demo and send emails to yourself at the end, set these 2 fields as well
    SMTP_EMAIL=your_email
    SMTP_PASSWORD=your_password
    ```

    **Literature sources.** The literature agent verifies every candidate paper (title match, authors, date, venue, abstract) against paper-metadata services, tried in order. Without any key it uses [arXiv](https://info.arxiv.org/help/api/tou.html) (paced at one request every 3 seconds, abstracts but no citation counts) and then [OpenAlex](https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication) (citation counts; its keyless budget allows about 100 searches a day per IP address). Two keys are optional: with `SEMANTIC_SCHOLAR_API_KEY` set ([request one here](https://www.semanticscholar.org/product/api#api-key-form)), Semantic Scholar is tried first (without a key its requests are almost always rejected with HTTP 429, so it is not used); with `OPENALEX_API_KEY` set (a free key from an [OpenAlex account](https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication)), OpenAlex allows 10 times as many searches a day. A match must agree with the candidate title on title similarity alone; the publication year only ranks matches. A paper found as an arXiv preprint is cited as its conference or journal version when that version can be established and was published before the research cutoff, keeping the arXiv id: first from free lookups (OpenAlex by DOI, arXiv's journal reference), then by a title search on [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/) (public pool, one request per second) and, if that finds nothing, one OpenAlex search (`[literature] resolve_venues = false` turns the title searches off). Among several published versions the earliest peer-reviewed one is cited, and a main conference before a workshop of the same year. BibTeX titles keep the capitalization of acronyms and mixed-case names (ViT, BERT, ImageNet). Each paper records which source it came from, the log counts drops per reason and per source, and the order can be changed in `paper-orchestra.toml` (`[literature] sources = [...]`).

## Dataset

The dataset used for paper generation is **not included** in this code repository. It will be released separately at a later date.
Once available, you should download the dataset and place it under the `datasets/` directory.

## Usage

The pipeline is exposed as the `paper-orchestra` command (the console script for `paper_writing_cli.py`). You can run it with uv, with `uvx` without a persistent environment, through the provided bash script, or directly with Python.

### Using uv (recommended)
From the repository root, after `uv sync` (see Installation):
```bash
uv run paper-orchestra \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir templates/cvpr2025 \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting true
```

### Using uvx (no persistent environment)
`uvx` builds the package into a cached, throwaway environment and runs it, so it works from any directory. Name the extras in `--from`:
```bash
uvx --from "/path/to/paper-orchestra[gemini]" paper-orchestra \
  --raw_materials_dir ./raw_materials \
  --latex_template_dir templates/cvpr2025 \
  --use_plotting true
```
The LaTeX templates in `templates/` ship with the package: if the `--latex_template_dir` path does not exist relative to the current directory, `templates/<name>` (or just `<name>`, e.g. `cvpr2025`) resolves to the bundled template. API keys are read from the environment or from a `.env` file in the current directory.

### Using the Bash Script
```bash
./paper_writing_cli.sh
```
The script runs the CLI in the background with `uv run` and logs to `paper_writing_<PAPER_ID>.log`; set `PAPER_ID` in the script first.

### Using the Python CLI directly
In an activated environment (`source .venv/bin/activate`, or the environment you installed into with pip):
```bash
python paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir /path_to_your_latex_template/ \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting true
```

### Key Arguments
*   `--raw_materials_dir`: (Required) Directory containing the raw materials (e.g., idea and experimental log).
*   `--latex_template_dir`: (Required) Directory containing the LaTeX template (e.g., `templates/cvpr2025`, or a bundled template name such as `cvpr2025`).
*   `--output_dir`: Directory to output the generated paper. If not specified, an automatic folder with a timestamp is created.
*   `--use_plotting`: Enable the plotting agent workflow to generate figures from code (Default: `False`).
*   `--writer_model_name`: LLM for writer and literature agents.
*   `--reflection_model_name`: LLM for reflection agents.
*   `--backend`: LLM backend for every model call (`gemini`, `openai`, or an agent CLI: `claude-code`, `opencode`, `codex`). By default it is chosen per model name: names containing `gpt`, `o1` or `o3` go to OpenAI, everything else to Gemini. Can also be set with the `PAPER_ORCHESTRA_BACKEND` environment variable.
*   `--restart`: Start over in an existing `--output_dir`, discarding its recorded progress and cached model calls.
*   `--max_reflections`: Content-refinement iterations (review, revise, re-review, keep or revert). Default: `1`; the original pipeline used 3.
*   `--refinement_patience`: With more than one iteration, stop early after this many accepted iterations without an overall-score gain, or when the refiner reports nothing it can address. Default: off.
*   `--restart-from <stage>`: Rerun from one stage on with fresh model calls, keeping the earlier stages. Stages, in order: `outline`, `literature`, `plotting`, `section_writing`, `refinement`, `compile`.

### Choosing models: `paper-orchestra.toml`
Which model does which job is your decision: it is your plan and budget that pays for every call. The pipeline reads the mapping from roles to models from `paper-orchestra.toml` (or the file given with `--config PATH`). Without a file, the built-in defaults are the Gemini models the pipeline has always used.

Create a commented starter file with suggestions for your backend, then adapt it:
```bash
uv run paper-orchestra init --backend claude-code   # or gemini, openai, codex, opencode
```
`init` writes `./paper-orchestra.toml` (`--output PATH` to choose another place) and never overwrites an existing file unless you pass `--force`. The suggestions are only a starting point; the `openai` file leaves the models empty for you to fill in.

```toml
backend = "claude-code"     # backend for every role, unless a role names its own
max_concurrency = 2         # optional cap on simultaneous model calls

[models]
writer = "opus"             # outline, Introduction/Related Work, all other sections
reflection = "opus"         # refinement loop and its simulated reviewers
plotting = "sonnet"         # figure planning, plot code, critique, captions
fast = { backend = "gemini", model = "gemini-3-flash-preview" }  # literature discovery (web search), citation titles
judge = "opus"              # the autoraters (evaluation tools, not the pipeline)

[image]                     # optional: absent = no image generation
backend = "gemini"
model = "gemini-3-pro-image-preview"

[plotting]
reference_dir = "../PaperBanana"   # optional few-shot reference data for figures
diagram_renderer = "tikz"          # or "matplotlib": draws diagrams from code without [image]
sandbox = "auto"                   # or "os" / "process": isolation of model-written figure code
```

- A model of `"default"` (or `""`) lets an agent-CLI backend use its own default model; the `gemini` and `openai` backends need an explicit name.
- Command-line flags win over the file: `--writer_model_name`, `--reflection_model_name`, `--plotting_model_name`, `--fast_model_name`, `--image_model_name` (turns image generation on) and `--backend` (applies to every role; `[image]` keeps its own backend).
- Image generation is opt-in, whatever the backend: it runs only with an `[image]` section (the `paper-orchestra init --backend gemini` template has one) or `--image_model_name`. Without it, figures planned as diagrams are drawn from model-written code instead (see *Figures* below), like plots. This includes runs with no config file: the Gemini image model is no longer used implicitly, and a resumed run that used it is told so and redoes its plotting without it.
- The resolved models are printed at start and recorded in `run_state.json`. Changing a role's model or backend reruns the stages that use it when you resume; a resumed run without a config file keeps the configuration it started with.

### Running with a coding-agent CLI (no API key)
The pipeline can send every model call through a coding-agent CLI you are already logged in to, instead of an API key: the `claude-code`, `opencode` and `codex` backends. Each call starts a fresh, read-only, non-interactive session in a new temporary directory: the agent can read the files attached to that call and, for literature discovery only, search the web; it cannot edit files or run commands.

```bash
uv run paper-orchestra init --backend claude-code   # or opencode, codex
uv run paper-orchestra --raw_materials_dir <dir> --latex_template_dir cvpr2025 --output_dir out/
```

**Requirements.** The CLI on your `PATH` (or `PAPER_ORCHESTRA_CLAUDE_BIN`, `PAPER_ORCHESTRA_OPENCODE_BIN`, `PAPER_ORCHESTRA_CODEX_BIN`), installed and logged in: `claude` (Claude Code; tested with 2.1.337), `opencode` (tested with v2.2.5) or `codex`. Models come from `paper-orchestra.toml` like for any backend: the `claude-code` starter file suggests `opus` for the writer and reflection roles, `sonnet` for plotting and `haiku` for the `fast` role (aliases or full Claude model names both work); the `opencode` and `codex` files use `"default"`, the model the CLI is configured with (for opencode, any other model is written `provider/model`). A model name that belongs to another provider (e.g. `gemini-...` with `claude-code`) stops the run before any call.

| Backend | PDF input | Images | Web search (`fast` role) | Image generation | Status |
|---|---|---|---|---|---|
| `claude-code` | native | yes | yes (its WebSearch tool) | no | tested |
| `opencode` | pages rendered to PNG, plus the extracted text | yes, if the model has vision | yes (opencode's websearch tool) | no | tested |
| `codex` | pages rendered to PNG, plus the extracted text | yes (`--image`) | yes (`web_search = "live"`) | no | **unverified**: built from the documentation and never run |

**Limits.**
- Temperature is ignored. Each call starts a new agent session, which takes about 1 to 2.5 seconds before the model even starts.
- Each agent backend runs at most 2 calls at a time; `max_concurrency` in `paper-orchestra.toml` replaces that cap for the whole process. A call may take up to `PAPER_ORCHESTRA_AGENT_TIMEOUT` seconds (default 1800); a timeout is retried once.
- A full paper takes dozens of calls, all counted against your plan's usage.
- An answer that does not parse is asked for once more, with the parser's error.
- If the CLI reports a usage limit, the run stops and can be resumed when the limit resets (exit status 3). If the CLI is missing or not logged in, or rejects the model, the run stops with what to fix and the resume command (exit status 4). What a usage-limit error looks like was never observed for any CLI, so detecting it relies on assumptions documented in the backend code.
- With opencode, a model without PDF input still works, because PDFs are also given as page images and text.

**Subscription use.** This is a summary of what the vendors publish, not legal advice:
- The `claude-code` backend runs the unmodified `claude` binary with your own login. It is meant for your own runs, which you start and watch.
- Anthropic's documentation for headless use says that `--bare`, which accepts only an API key, will become the default for `claude -p` in a future release. When that happens, this keyless path may need an opt-out flag, or may stop working.
- Anthropic prohibits using a Claude subscription through opencode or other third-party tools. This project does not do that: its opencode backend uses whatever provider opencode itself is configured with.
- OpenAI's documentation recommends API keys for automated `codex exec` runs.
- The API-key backends (`gemini`, `openai`) are the stable alternative.

**Live check.** `PAPER_ORCHESTRA_LIVE_TESTS=1 uv run pytest tests/test_agent_cli_live.py` makes three small calls each through `claude` and `opencode`.

### Figures (`--use_plotting true`)
Plots are drawn from matplotlib code the plotting model writes, without a title of their own (the LaTeX caption is the title). Diagrams use the `[image]` model when one is configured; otherwise they are drawn from code too, by the renderer chosen with `[plotting] diagram_renderer`:

- `tikz` (default): a TikZ picture compiled with `pdflatex`. It needs the `standalone` class and TikZ, both in a standard TeX Live or MacTeX install, which the pipeline needs anyway. When plotting is on, the run checks this once at start and stops with what is missing if it does not work; `diagram_renderer = "matplotlib"` is the alternative.
- `matplotlib`: boxes, arrows and labels drawn with matplotlib.

Plots and code-drawn diagrams go into the paper as vector PDFs (`figures/<id>.pdf`, TrueType fonts embedded) with a JPEG preview, which the models look at, and their source code next to them. When the code fails, the error is shown to the plotting model, which then fixes it.

Figures are designed for the size they are printed at: the text width (diagrams) or column width (plots; 75% of the text width in single-column templates) read from your template, with a minimum printed text size of 7 pt. After rendering, the smallest text in the PDF is measured at that size; if it is too small, that is reported back to the plotting model like an error. `figures/info.json` records each figure's `width_cm` and `placement`. The critic checks fidelity, legibility at print size, overlaps and labels and stops when none has a material defect (at most `--plotting_max_critic_rounds`, default 2).

**Isolation of the generated code** (`[plotting] sandbox`):

- Always (`utils/plot_sandbox.py`): a separate process in a fresh scratch directory, a time limit that kills the process and its children, an environment without your API keys or tokens, CPU and file-size limits, and only the checked output file copied back. LaTeX runs without shell escape and cannot read or write files above its directory.
- OS sandbox (`utils/os_sandbox.py`), used by `auto` (the default) when available and required by `os`: on macOS `sandbox-exec`, on Linux `bwrap` (bubblewrap) if installed. It adds: no network; no writes outside the scratch directory; no reads outside the scratch directory, the Python and TeX installations and system libraries, fonts and time-zone data, so your home directory, keys, credential stores and the repository's `.env` cannot be read. Tested on macOS; the Linux `bwrap` variant is **unverified** (built from its documentation, never run). `sandbox-exec` is deprecated by Apple but works on current macOS.
- With `auto` and no OS sandbox available, a one-line warning says isolation is reduced; `process` skips the OS sandbox. At process level the code can read your files, write outside the scratch directory and use the network.

Neither level protects against a kernel or sandbox escape. Run the pipeline on materials you trust. The level used is recorded in `run_state.json` under the plotting stage.

### Reviewer scores and rubric versions
The refinement loop and the `autoraters/agent_review.py` autorater score papers with an AgentReview-style rubric. Every review records the rubric it used as `"RubricVersion"`:

- `agentreview-v1`: the original rubric. Overall 1-10, but anchored only at 1, 3, 5, 6, 8 and 10; sub-axes 1-4.
- `agentreview-v2` (the default): every Overall value from 1 to 10 has an anchor (the original anchors are unchanged), and the sub-axes are scored 1-10.

**Scores from the two versions are not comparable.** Do not compare or average reviews with different `RubricVersion` values, and do not compare v2 scores with results reported for the original PaperOrchestra. The original rubric remains available (`perform_review_agentreview(..., rubric_version="agentreview-v1")`).

### Resuming a run
A run records its progress in `<output_dir>/run_state.json` and caches every model call in `<output_dir>/.llm_cache/`. Re-running the same command with the same `--output_dir` resumes it: finished stages whose inputs are unchanged are skipped, and the interrupted stage replays its completed model calls from the cache instead of calling the model again. A stage is rerun (with every stage after it) when its inputs change: the raw materials, the template, a model name, the backend, or the agent and prompt code it uses. A resumed run keeps its original `--research_cutoff` unless you pass one.

Each stage is retried up to three times on errors. If the model backend reports a usage limit, the run stops instead of retrying, exits with status 3 and prints the command that resumes it. If a backend reports a problem that retrying cannot fix (an agent CLI that is missing or not logged in, or an unknown model), the run stops the same way with status 4 and says what to fix. Other failures exit with status 1.

### Interactive Demo

The `frontend/` directory holds the original project's Gemini-only Streamlit demo; it is not maintained in this fork and exposes none of its backends, settings or resuming, so the CLI is the supported interface. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

## Project Structure

*   `autoraters/`: Contains scripts for automated evaluation.
*   `methods/`: Core logic for agents and pipeline execution.
*   `templates/`: LaTeX templates for target conferences, you can add your own template by creating a new subfolder under this directory.
*   `utils/`: Utility functions for API calls, PDF handling, etc.

## Citation

If you find this repo or our paper helpful, please cite it as follows:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

# Disclaimer

This is not an officially supported Google product.
