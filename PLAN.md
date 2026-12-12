# Plan: run PaperOrchestra through a coding-agent session

Fork: `luksgrin/paper-orchestra`. All work lands in the fork through pull requests against its `main`; nothing is contributed back to `google-research/paper-orchestra`.

## Goal

Run the full paper-writing pipeline with no LLM API key, by routing every model call through a headless coding-agent CLI (Claude Code, Codex or opencode) that the user is already logged in to. The existing Gemini and OpenAI API paths keep working unchanged for anyone who has keys.

Success means this command produces a compiled PDF on a machine with no `GEMINI_API_KEY`, `OPENAI_API_KEY` or Vertex settings:

```bash
uvx --from . paper-orchestra \
  --backend claude-code \
  --raw_materials_dir <dir> --latex_template_dir templates/cvpr2025 \
  --use_plotting true
```

## Decisions already made

- **Stay in Python.** No Rust rewrite; the pipeline needs Python (matplotlib `exec`) and TeX at runtime regardless.
- **Use uv for packaging and running.** `pyproject.toml` + `uv.lock`, optional extras, a console entry point.
- **Adapter, not inversion.** The Python pipeline stays the orchestrator; the agent CLI is one more backend behind a provider interface.
- **Figures are code-rendered unless image generation is explicitly configured.** Image generation runs only when `paper-orchestra.toml` has an `[image]` section, `--image_model_name` is given, or a library caller passes an image model. There is no implicit default, not even with no config file and a Gemini backend (owner decision; the earlier exception for that case was removed).
- **The user chooses the models.** Which model does which job is the user's decision (their plan, their budget); the project only ships suggestions via `paper-orchestra init`.
- **Runs must be resumable.** An interrupted run continues from its intermediate files instead of starting over.
- **Prompts get revised for current models.** One backend-neutral prompt set, checked against the models people use today, not only Gemini 3.1 Pro.
- **Model-written plotting code runs in a subprocess** confined to a scratch directory.

## Non-goals

- Changing the pipeline stages or their order.
- Maintaining a separate prompt set per model.
- Making the coding agent the orchestrator (skills/subagents design).
- Porting the autoraters in the first pass (they move to the interface, but are only tested on API backends).
- Changing the Streamlit frontend beyond what the packaging split forces.

## Current state

| Area | Today | Problem for an agent backend |
|---|---|---|
| Call sites | Outline, literature, refinement and plotting agents call `call_gemini_with_contents` directly with `google.genai` `types.Part` | No seam to swap the backend |
| Routing | `utils/llm_backend_utils.py` picks OpenAI if the model name contains `gpt`/`o1`/`o3`, else Gemini | A third backend cannot be registered |
| Auth | Clients raise without an API key | Nothing can run keyless |
| Search | Literature discovery uses Gemini Google Search grounding (`literature_review_agent.py:87`) | Gemini-only tool |
| PDF and image input | Sent as inline bytes (`content_refinement_agent.py:295`, `call_gemini_with_images`) | Agent CLIs read files by path |
| Diagrams | `generate_figure_visuals` sends every non-plot figure to `gemini-3-pro-image-preview` | Agents cannot generate images |
| Resume | `write_single_paper` deletes `latex_writeup/` on start and reruns every stage; a failure retries the whole pipeline up to 3 times | A usage limit mid-run throws away all completed work |
| Concurrency | 5–10 threads per stage, 4 processes per batch | CLI sessions are slow to start and rate-limited |
| Packaging | Flat `requirements.txt` with 18 unpinned packages, including `streamlit` and both SDKs | Everything is installed for every use |

## Design

### 1. Provider interface (`utils/llm/`)

One call shape for the whole codebase:

```python
@dataclass
class Part:            # text | file path (pdf, image) with mime type
    ...

@dataclass
class LLMRequest:
    parts: list[Part]
    system: str | None = None
    temperature: float | None = None
    web_search: bool = False      # replaces the Gemini google_search tool
    parser: Callable[[str], Any]  # existing JSON / LaTeX parsers

class Backend(Protocol):
    name: str
    capabilities: set[str]        # {"pdf", "image_in", "web_search", "image_gen"}
    def generate(self, req: LLMRequest, model: str) -> dict: ...
```

- The return value keeps today's `{"raw_response", "parsed_response"}` shape so agent code changes stay mechanical.
- Retry with backoff moves out of `gemini_utils`/`openai_utils` into one shared wrapper.
- A registry resolves the backend from `--backend` (or `PAPER_ORCHESTRA_BACKEND`), falling back to today's model-name heuristic so existing commands behave the same.
- **Model configuration** (`utils/config.py`). `paper-orchestra.toml` (`--config PATH`, else `./paper-orchestra.toml`, else built-in Gemini defaults) maps roles to models, each optionally with its own backend: `writer` (outline, literature writing, section writing), `reflection` (refinement and its reviewers), `plotting` (figure agents), `fast` (literature discovery with web search, citation-title extraction), `judge` (autoraters), plus `[image]`, `max_concurrency` and `[plotting] reference_dir`. Precedence: flags > file > defaults; for a role's backend, `--backend` > the role's backend > the file's `backend` > `PAPER_ORCHESTRA_BACKEND` > heuristic. Each role resolves to a `ModelSpec` (a model-name string carrying its backend) that the pipeline passes down, so no call site names a model; code that is not handed one reads the active configuration, published to the environment for worker processes. A model of `"default"` means the backend's own default (agent CLIs only). `paper-orchestra init --backend NAME` writes a commented starter file.

### 2. Backends

| Backend | Transport | Files | Web search |
|---|---|---|---|
| `gemini` | existing SDK code, moved | inline bytes | Google Search grounding |
| `openai` | existing SDK code, moved | base64 images; PDF parts sent as delimited extracted text (so refinement runs on it) | not supported (as today) |
| `claude-code` | `claude -p`, one fresh session per call | read by path from a per-call temp dir | agent's own web search tool |
| `codex` | `codex exec` | same | agent's own web search tool |
| `opencode` | `opencode run` | same | depends on configured provider |

Agent-CLI backends share one base class:

- Writes the prompt and any attached files into a temp working directory and runs the CLI there, so the agent cannot touch the repo or the output directory.
- Restricts tools to read-only file access plus web search when `web_search=True`; no shell, no edits.
- Asks for machine-readable output where the CLI supports it, then applies the existing parsers. One repair retry on parse failure, sending the parser error back.
- Applies a per-call timeout and a global concurrency semaphore (default 2, configurable).

### 3. Agent migration

Each agent swaps `types.Part` construction and `call_gemini_*` for `LLMRequest` + `backend.generate`. Order, smallest first:

1. `outline_agent.py` (text only)
2. `section_writing_agent.py` (already on `llm_backend_utils`; text + images)
3. `content_refinement_agent.py` (PDF + page images)
4. `literature_review_agent.py` (web search; Semantic Scholar verification is untouched)
5. `plotting_agent.py` and `utils/paper_banana_utils.py`
6. `autoraters/*`

`utils/llm_backend_utils.py` becomes a thin shim over the new interface, then is removed once nothing imports it.

### 4. Plotting without image generation

- Explicit opt-in: the `[image]` section of `paper-orchestra.toml` (or `--image_model_name`). Absent means no image generation; until the code path below exists, figures planned as diagrams are then skipped with a warning (done).
- When absent, diagrams go down a code path as well (done): the model writes code for the diagram, drawn by the renderer chosen with `[plotting] diagram_renderer` (`tikz`, the default after the comparison, or `matplotlib`); both give a PDF for the paper and a JPEG for the critic and the section writer. Plots use the same PDF-plus-preview mechanism.
- The planner and stylist have code-oriented diagram variants that describe only drawable elements (done); the critic loop is unchanged because it only looks at the rendered image. A failed render's error goes to the critic and back into the next code request.
- The few-shot retrieval and styling steps stay as they are.
- Compare matplotlib against TikZ for diagrams on the synthetic fixture. TikZ compiles with the TeX install the pipeline already needs and matches the paper's fonts; the cost is a compile step per critic round and more fragile model output. Pick one as the default after the comparison.
- `execute_plot_code_worker` stops using in-process `exec` (done): generated code runs in a child Python process whose working directory is a fresh scratch folder, with a timeout that kills the process group, an allowlisted environment (no API keys), POSIX resource limits, seeded RNGs, and only the checked output image copied back. LaTeX runs the same way, with `-no-shell-escape` and kpathsea's paranoid file access.

### 5. Resumable runs

Two layers, so a run can stop at any point and continue:

- **Stage manifest.** `run_state.json` in the output directory records each stage (outline, literature, plotting, section writing, refinement, compile) with its status, output files and a hash of its inputs (input files, models, resolved backends, settings, and the source of the stage's agent and prompt modules). On start, a stage whose outputs exist unchanged and whose input hash matches is skipped; once a stage runs, every later stage runs too. `write_single_paper` no longer wipes `latex_writeup/`; the section-writing stage owns and rebuilds it. (Implemented in `methods/pipeline.py`, `methods/run_state.py`.)
- **Call cache.** `utils.llm.generate`/`generate_image` store each successful raw response on disk under `<output_dir>/.llm_cache` (when `PAPER_ORCHESTRA_CACHE_DIR` is set, which the CLI does), keyed by a hash of backend, model and full request content plus an occurrence number, so requests a run deliberately repeats (the review ensemble, discovery retries) stay distinct and replay in order. Re-running a half-finished stage replays its completed calls instantly, which gives per-figure, per-search-query and per-refinement-iteration resume without restructuring those agents. For replay to hit, prompts must be identical across runs: literature and plotting results are ordered independently of thread timing, Semantic Scholar lookups are cached alongside, and pdfTeX timestamps are pinned per run.

Behavior:

- Re-running the same command with an existing `--output_dir` resumes by default; `--restart` clears state and cache, and `--restart-from <stage>` reruns from one stage on with fresh calls (it clears the cache; earlier stages are kept).
- A `UsageLimitError` from a backend stops the run cleanly (exit status 3) with the resume command printed, instead of retrying. Timeouts are left to the agent backends to map onto it.
- The whole-pipeline retry loop is replaced by per-stage retries (3 attempts).

### 6. Prompt revision

The prompts in `methods/prompts/` and `autoraters/prompts/` were written for Gemini. Revise them once, after the backends work, so the same text behaves well across the backends' current default models (the current Claude, GPT and Gemini families).

- **Audit.** Find Gemini-specific assumptions: system text passed as a leading user part, reliance on Google Search grounding phrasing, implicit output formats, instructions that assume inline PDF vision.
- **Explicit output contracts.** Every prompt states its exact output format (JSON schema or a single fenced block) so the parsers do not depend on one model's habits. Use each backend's structured-output mode where it has one.
- **Proper system/user split.** Move role and rules into `system`, and task inputs into clearly delimited user sections.
- **Agent-CLI framing.** For agent backends, a short wrapper tells the agent it is answering a single request, must not edit files, and must return only the requested output.
- **Measure, do not guess.** For each revised prompt, run the synthetic fixture on each backend and compare with the autoraters plus parse-failure rate and compile success. A revision is kept only if it does not regress the Gemini baseline.

### 7. Packaging with uv

- `pyproject.toml` with a `paper-orchestra` console script wrapping `paper_writing_cli.py`.
- Core dependencies: only what an agent-backend text run imports.
- Extras: `gemini` (`google-genai`), `openai` (`openai`), `frontend` (`streamlit`), `all`. (An `eval` extra for `joblib` existed until `joblib` was replaced with `concurrent.futures`; the autoraters need only the core install plus a backend.)
- SDK imports become lazy inside their backend modules so a missing extra raises a clear "install `paper-orchestra[gemini]`" error instead of an `ImportError` at startup.
- Audit and drop unused or overlapping packages (`pyOpenSSL`, `joblib`, `thefuzz`, the three PDF libraries, `opencv-python`).
- Commit `uv.lock`; dependencies live only in `pyproject.toml` / `uv.lock` (`requirements.txt` removed).
- README: replace the conda instructions with `uv sync` / `uvx`; for non-uv users, `pip install -e ".[gemini]"`.

### 8. Keyless literature metadata

Without a key, Semantic Scholar answered 1 of 48 requests (HTTP 429 otherwise), so the literature stage verified almost no candidates on a keyless machine. `utils/literature_sources.py` adds keyless sources behind one interface (a lookup per source returning the same normalized record or a miss reason, the shared title-similarity rule and cutoff filter, per-host pacing and retries from `utils/scholar_utils.py`):

- `arxiv` (export.arxiv.org, one request per 3 s, metadata CC0): abstracts always, no citation counts.
- `openalex` (api.openalex.org, keyless budget of about 100 searches a day per IP): abstracts usually, citation counts. Lookups by DOI are free, so an arXiv record gets its citation count from OpenAlex, marked as such.
- Order: with `SEMANTIC_SCHOLAR_API_KEY`, Semantic Scholar, arXiv, OpenAlex; without it, arXiv, then OpenAlex (unauthenticated Semantic Scholar is left out). Configurable in `[literature] sources`, part of the literature stage's input hash.
- Records carry their source; a paper's arXiv id and DOI collapse preprint and published versions into one entry; unknown citation counts stay unknown (null), never zero; successes are cached per source.
- BibTeX: special characters escaped; arXiv preprints as `@misc` with `eprint`; compiled against the bundled `.bst` files in the tests.
- Title match (all sources): title similarity alone above 70, and every content word of each title's core in the other (an acronym prefix or subtitle may differ); the year only ranks matches. Chosen on hand-labelled real results: it removed both wrong matches seen (Tiny ImageNet accepted as ILSVRC; a different journal paper) at the cost of two dubious-or-renamed titles.
- Published versions: an arXiv record is cited as its conference or journal version when OpenAlex (by arXiv DOI, free) has a published location, or arXiv's DOI or journal-ref names one, with matching titles and a publication before the cutoff. The cutoff filter keeps using the earliest public date (arXiv v1); the arXiv id stays as `eprint`. Papers still cited as preprints get a title search: Crossref first (free), then one OpenAlex search; DBLP, which would cover ICLR, currently answers automated clients with a bot challenge (Anubis), so it is not used. Among several published versions: the earliest year, then a main conference or journal over a workshop, then a conference over a journal (ConViT: ICML 2021 over its J. Stat. Mech. 2022 republication, when both are known; RandAugment: NeurIPS 2020 over CVPR Workshops 2020).
- BibTeX titles: words whose capitalization a style would lose are braced (acronyms, mixed case such as ViT or bert2BERT, a capital after "?" or "!"); titles that arrive in all capitals or all lowercase are left to the style.
- Venue names: a table of ML/CV/NLP venues maps verbose or doubled names to one canonical name; unknown venues keep theirs. "Last, First" author names become "First Last".
- `OPENALEX_API_KEY` (optional, free) raises the OpenAlex budget 10x; sent as a bearer header, never logged or hashed.

## Phases

Status:
- **Done:** 0 (spike), 1 (packaging), 2 (provider interface), 3 (resumable runs), 4–5 (`claude-code` backend, with web search and file input), 7 (`opencode` and `codex` backends; `codex` is built from its documentation and has never been run).
- **In review:** 6. Built: the plot sandbox (`utils/plot_sandbox.py`) with an OS-level layer (`utils/os_sandbox.py`: `sandbox-exec` on macOS, `bwrap` on Linux, `[plotting] sandbox`), code-rendered diagrams with two renderers (`utils/diagram_renderers.py`; TikZ by default, owner decision after comparing samples, with a startup preflight; matplotlib as the alternative), plots and diagrams as vector PDFs with JPEG previews, render errors fed back to the model. Open: the full keyless `--use_plotting true` run; the Linux `bwrap` sandbox has never been run.
- **Phase 8, figure half (in review):** figures are designed for their printed size (text or column width probed from the template, a 7 pt minimum, a label budget, clamped aspect ratios), drawn at that size (TikZ in a fixed preamble with the paper's font, matplotlib at the printed figsize), measured after rendering (smallest text at print size, fed back like a compile error, one fix attempt per rendering), and judged by a critic with explicit criteria that answers "No changes needed." when nothing is material; a revision that is worse than its predecessor is discarded; default critic rounds 2. On the evaluation harness (`spikes/figure_eval/`, claude-code + sonnet): smallest printed text went from 2-6 pt to 7-8.5 pt, critic rounds from 3 to 1, calls per figure from about 10 to about 5. The section writer should include figures at their natural size using `width_cm`/`placement` from `figures/info.json` (text half of phase 8).
- **Phase 8, text half (in review):** Built: a brace/environment check and one bounded repair call (find/replace edits, with the checker's findings or the pdflatex errors) for every full paper the refiner or format fixer returns (`utils/latex_checks.py`); a revised text prompt set with role and rules in the system text, labelled input sections, an explicit output contract per prompt, the template's packages and macros in every LaTeX-writing prompt, figure rules for the section writer (only the given figures; generated figures at natural size, scaling stripped by a post-check); per-point status in the refiner's worklog; an optional early stop (`--refinement_patience`, default off) and `--max_reflections`. Measured by stage replays on the synthetic run (claude-code, opus; `spikes/prompt_eval/`): no parse or compile regressions; side-by-side judgments within noise (a first rewrite of the refinement prompt lost and was reverted to the original strategies). Owner decisions applied afterwards: one refinement iteration by default (`--max_reflections`, was 3; the reviewer score saturated at 5 and re-reviews of an unchanged draft scored 5 where its first review scored 4), honest scoping instead of "never state a limitation", and a finer reviewer rubric (`agentreview-v2`, recorded as `RubricVersion` in every review; not comparable with v1 scores). Measured on the synthetic run (opus, single reviewer calls): Overall stayed 5 for the initial and the refined draft under both rubrics (6/6 each) and dropped to 4 for a damaged draft (v1: 1 of 3; v2: 3 of 3); the v2 sub-axes separate refined from initial (sum 40.7 +/- 0.8 vs 35.5 +/- 1.4 over 7 axes, a second refined draft 39), where v1 gives identical sub-axes; side-by-side preferred the refined draft 6 of 6 times.
- **Remaining:** 9 (docs).

| # | Deliverable | Verified by |
|---|---|---|
| 0 | Spike: confirm exact headless flags, output formats, tool restriction and file-reading behavior for `claude`, `codex`, `opencode` | One script per CLI that returns parsed JSON from a prompt with an attached PDF |
| 1 | `pyproject.toml`, extras, lazy SDK imports, `uv.lock` | `uv sync` with no extras imports the CLI; existing Gemini run still works with `--extra gemini` |
| 2 | Provider interface + `gemini`/`openai` backends; all agents and autoraters migrated | Unit tests with a fake backend; one Gemini run on the synthetic fixture matches pre-refactor behavior |
| 3 | Resumable runs: stage manifest, call cache, `--restart` flags | Kill a fake-backend run at each stage; re-running finishes with no repeated calls |
| 4 | `claude-code` backend | Text-only run on the fixture (`--use_plotting false`) with no API keys produces a PDF |
| 5 | Web search and PDF/image input through the agent backend | Literature review returns verified citations; refinement loop completes |
| 6 | Sandboxed plot execution; code-rendered diagrams (matplotlib vs TikZ comparison); image generation behind explicit opt-in | `--use_plotting true` keyless run produces all planned figures; generated code cannot write outside its scratch folder |
| 7 | `codex` and `opencode` backends | Same end-to-end run on each |
| 8 | Prompt revision | Autorater scores, parse-failure rate and compile success per backend, with no regression on Gemini |
| 9 | README | Docs reviewed |

Phases 1–3 do not depend on any agent CLI. Each phase lands as its own pull request in the fork.

## Test data

`tests/fixtures/synthetic_paper/` holds a fabricated paper ("WarmStart-KD", distillation for small ViTs): an idea file, an experimental log with three result tables, and one pre-rendered figure with `info.json`. The topic is a real, well-published area so the literature agent finds real papers; the method and every number are invented and labeled as such. It is the input for every end-to-end check above.

## Risks and open questions

- **Quality drift.** Output quality on non-Gemini models is unknown until phase 4. Phase 8 addresses it, but the autoraters are themselves LLM judges, so cross-model scores need a fixed judge model to be comparable.
- **Throughput.** A paper is dozens of calls. At concurrency 2 on a subscription, a run may take much longer than the API path and can hit usage limits mid-run. Resumability (phase 3) makes this survivable, not fast.
- **Parse reliability.** Agent CLIs add prose around answers. The repair retry may not be enough for the large LaTeX-in-JSON responses in the refinement loop until the prompts are revised.
- **Subscription use** (what the vendors publish; not legal advice). The `claude-code` backend runs the unmodified `claude` binary with the user's own login and is meant for personal runs that the user starts and watches. Anthropic's headless documentation says `--bare`, which accepts only an API key, will become the default for `claude -p` in a future release; the keyless path may then need an opt-out flag, or may stop working. Anthropic prohibits using a Claude subscription through opencode or other third-party tools, and this project does not do that. OpenAI's documentation recommends API keys for automated `codex exec`. The API-key backends (`gemini`, `openai`) are the stable alternative.
- **Cache staleness.** The call cache keys on the full request, so a prompt edit invalidates only the affected calls; the stage manifest must hash prompts too, or an edited prompt would be skipped.
- **Keyless metadata limits.** OpenAlex's keyless budget (about 100 searches a day per IP address, shared with anyone browsing openalex.org from it) runs out after about one paper's worth of arXiv misses; arXiv covers preprints only. Both services may change their terms.
- **Sandbox strength.** Process level (always): a subprocess with a scratch directory, allowlisted environment, timeout and resource limits; on its own the code can still read the user's files, write outside its scratch folder and use the network, and macOS does not enforce a memory limit. OS level (`auto` when available, or `os`): `sandbox-exec` (macOS) or `bwrap` (Linux) additionally deny the network, writes outside the scratch folder and reads outside the scratch folder, the Python and TeX installations and system paths; on macOS the child can still `stat` the directories above the allowed paths. Neither protects against a kernel or sandbox escape. `sandbox-exec` is deprecated by Apple (if removed, `auto` falls back with a warning); the `bwrap` variant is untested.
