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

"""Shared base for backends that run a coding-agent CLI headless.

Each call runs one fresh, non-interactive agent session:

1. A new working directory from ``tempfile.mkdtemp()`` (never inside the
   repo or the output directory). The CLI runs there with ``PWD`` set to it
   (opencode takes its project directory from ``$PWD``, not the process cwd).
2. File parts are written into it and the prompt refers to them by relative
   name at the position the part had in the request. Backends without
   native PDF input also get each PDF as page images plus extracted text.
3. The text parts go on stdin (prompts are tens of KB; nothing large goes on
   the command line). The system text is the agent framing plus
   ``request.system`` (or nothing more when it is None).
4. Tools are limited to reading files, plus web search only when
   ``request.web_search`` is set. Subclasses translate that policy into
   their CLI's flags or config.
5. The final answer text is extracted from the CLI's machine-readable output,
   then the request's parser is applied exactly as the API backends do
   (``utils.llm.retry.parse_response``). On a parse failure the backend asks
   once more, sending back the parser's error and the previous answer.
6. Failures are classified: ``AgentCLIFatalError`` (not logged in, unknown
   model, missing binary) is raised at once; ``UsageLimitError`` is never
   retried (``utils.llm.api`` then stops the run); anything else
   (timeouts, garbage output, transient API errors) is retried by
   ``utils.llm.retry.call_with_retries``.
7. A per-process bounded semaphore caps concurrent CLI sessions (default 2,
   ``PAPER_ORCHESTRA_AGENT_CONCURRENCY``).

Process execution goes through ``self.runner`` so tests can replace it with
a fake that never starts a real CLI.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from utils.llm.parsers import parse_gemini_json_results
from utils.llm.retry import call_with_retries, parse_response
from utils.llm.types import (
    BackendUnavailableError,
    CapabilityError,
    ImageRequest,
    LLMRequest,
    Part,
)

CONCURRENCY_ENV_VAR = "PAPER_ORCHESTRA_AGENT_CONCURRENCY"
TIMEOUT_ENV_VAR = "PAPER_ORCHESTRA_AGENT_TIMEOUT"
KEEP_WORKDIR_ENV_VAR = "PAPER_ORCHESTRA_AGENT_KEEP_WORKDIR"
MAX_ATTEMPTS_ENV_VAR = "PAPER_ORCHESTRA_AGENT_MAX_ATTEMPTS"

DEFAULT_CONCURRENCY = 2
# A single writer call drafts a whole paper section, or rewrites the whole
# paper in the refinement loop; that can take many minutes.
DEFAULT_TIMEOUT_SEC = 1800
# Each attempt is a full agent session, so the API default of 5 attempts is
# capped. A parse failure costs one extra (repair) call inside an attempt.
DEFAULT_MAX_ATTEMPTS = 3

# Always sent. The request's own system text (if any) follows it.
AGENT_FRAMING = (
    "You are answering exactly one request from an automated pipeline; no "
    "human will read your intermediate messages and there is no follow-up "
    "turn. Any files attached to the request are in the current working "
    "directory and are named in the request; read them with your file-reading "
    "tool when the request refers to them. Do not create, edit or delete any "
    "file, and do not run commands. Reply with only the requested output, in "
    "exactly the requested format, with no preamble or commentary."
)

REPAIR_TEMPLATE = (
    "\n\n--- FORMAT CORRECTION ---\n"
    "Your previous answer to the request above could not be parsed by the "
    "program that consumes it.\n"
    "Parser error: {error}\n\n"
    "Your previous answer was:\n<<<PREVIOUS ANSWER\n{previous}\nPREVIOUS ANSWER>>>\n\n"
    "Answer the request again, complete, in exactly the format it asks for."
)

# Rendering of PDFs for CLIs without native PDF input.
PDF_RENDER_DPI = 110
PDF_MAX_RENDERED_PAGES = 40

_IMAGE_EXT_BY_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}

# Model names that clearly belong to another provider family.
_GEMINI = r"gemini|gemma|imagen|veo|models/"
_OPENAI = r"gpt|chatgpt|o\d|codex|dall-e|text-|davinci"
_ANTHROPIC = r"claude|sonnet|opus|haiku|fable|us\.anthropic|anthropic\."


# --- errors ------------------------------------------------------------------


class AgentCLIError(RuntimeError):
    """A CLI call failed in a way that may succeed when retried."""


class AgentCLIFatalError(RuntimeError):
    """A CLI call failed in a way retrying cannot fix (raised at once).

    Examples: the CLI is not logged in, the model does not exist, the
    model name belongs to another provider.
    """


class AgentCLINotFoundError(BackendUnavailableError):
    """The CLI executable is not installed (or not on PATH)."""


# --- process execution -----------------------------------------------------------


@dataclass
class ProcessResult:
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool = False
    seconds: float = 0.0


Runner = Callable[..., ProcessResult]


def run_process(
    argv: Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    stdin: str,
    timeout: float,
) -> ProcessResult:
    """Runs a CLI in its own process group; kills the whole group on timeout."""
    started = time.monotonic()
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        timed_out = True
    return ProcessResult(
        returncode=proc.returncode,
        stdout=out or "",
        stderr=err or "",
        timed_out=timed_out,
        seconds=time.monotonic() - started,
    )


# --- concurrency ------------------------------------------------------------------

_semaphore_lock = threading.Lock()
_semaphore: Optional[threading.BoundedSemaphore] = None
_semaphore_size: Optional[int] = None


def concurrency_limit() -> int:
    raw = os.environ.get(CONCURRENCY_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_CONCURRENCY
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(
            f"{CONCURRENCY_ENV_VAR} must be an integer, got {raw!r}."
        ) from None
    if value < 1:
        raise ValueError(f"{CONCURRENCY_ENV_VAR} must be at least 1, got {value}.")
    return value


def call_slot() -> threading.BoundedSemaphore:
    """The process-wide semaphore shared by every agent-CLI backend.

    Sized from ``PAPER_ORCHESTRA_AGENT_CONCURRENCY`` when first used (and
    re-sized if the variable changed while no call is waiting on it).
    """
    global _semaphore, _semaphore_size
    size = concurrency_limit()
    with _semaphore_lock:
        if _semaphore is None or _semaphore_size != size:
            _semaphore = threading.BoundedSemaphore(size)
            _semaphore_size = size
        return _semaphore


def reset_call_slots() -> None:
    """Forgets the semaphore (tests)."""
    global _semaphore, _semaphore_size
    with _semaphore_lock:
        _semaphore = None
        _semaphore_size = None


# --- per-call context ------------------------------------------------------------


@dataclass
class Attachment:
    """A file part written into the working directory."""

    part: Part
    name: str  # relative to the working directory
    kind: str  # "image" | "pdf"
    page_images: List[str] = field(default_factory=list)  # rendered PDF pages
    text_name: Optional[str] = None  # extracted PDF text
    page_count: Optional[int] = None


@dataclass
class CallContext:
    request: LLMRequest
    model: Optional[str]  # None: the CLI's default model
    workdir: str
    ctldir: str  # our own files (outputs, configs); not visible by name to the agent
    prompt: str
    system: str
    attachments: List[Attachment]
    timeout: float
    session_id: Optional[str] = None  # set by parse_output when the CLI reports one

    @property
    def web_search(self) -> bool:
        return self.request.web_search

    @property
    def image_paths(self) -> List[str]:
        """Absolute paths of every image the model should see (incl. PDF pages)."""
        paths = []
        for a in self.attachments:
            if a.kind == "image":
                paths.append(os.path.join(self.workdir, a.name))
            paths += [os.path.join(self.workdir, p) for p in a.page_images]
        return paths


@dataclass
class Invocation:
    argv: List[str]
    env: Dict[str, str]
    stdin: str


@dataclass
class CallOutcome:
    """What a backend extracted from one CLI run."""

    text: Optional[str]
    session_id: Optional[str] = None
    denied_tools: List[str] = field(default_factory=list)


# --- helpers ---------------------------------------------------------------------------


def _image_ext_from_bytes(head: bytes) -> Optional[str]:
    if head.startswith(b"\x89PNG"):
        return ".png"
    if head.startswith(b"\xff\xd8"):
        return ".jpg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    return None


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return stem[:60] or "file"


def parse_error_message(error: Exception) -> str:
    if isinstance(error, AssertionError) and str(error).startswith(
        "Parsed response is None"
    ):
        return "no output in the expected format was found (the parser returned None)."
    return f"{type(error).__name__}: {str(error)[:2000]}"


def matches(pattern: str, text: Optional[str]) -> bool:
    return bool(text) and re.search(pattern, text, re.IGNORECASE) is not None


# Message patterns shared by the error classifiers. They are deliberately
# broad: the exact wording of usage-limit errors was never observed live.
USAGE_LIMIT_PATTERN = (
    r"usage limit|rate[ _-]?limit|limit reached|hit your (usage )?limit|"
    r"quota|too many requests|\b429\b|limit (will )?resets?|resets? at|"
    r"out of (credits|usage)|weekly limit|session limit|exceeded your"
)
AUTH_PATTERN = (
    r"not logged in|please run /login|\blogin\b|log in|authenticat|unauthori[sz]ed|"
    r"\b401\b|invalid api key|invalid x-api-key|no credential|credentials|"
    r"oauth token|token (has )?expired"
)


# --- the base class ----------------------------------------------------------------------


class AgentCLIBackend:
    """Implements ``utils.llm.types.Backend`` on top of a coding-agent CLI.

    Subclasses set ``name``, ``capabilities``, ``binary_name`` and
    ``native_pdf``, and implement ``build_invocation`` and ``parse_output``.
    They may override ``prepare`` (write config files), ``clean_env``,
    ``foreign_model_pattern`` and ``after_call``.
    """

    name: str = "agent-cli"
    capabilities: Set[str] = set()
    binary_name: str = ""
    binary_env_var: str = ""  # e.g. PAPER_ORCHESTRA_CLAUDE_BIN
    extra_binary_paths: Sequence[str] = ()
    native_pdf: bool = False
    foreign_model_pattern: Optional[str] = None
    default_parser = staticmethod(parse_gemini_json_results)

    def __init__(
        self,
        runner: Optional[Runner] = None,
        *,
        timeout: Optional[float] = None,
        max_attempts: Optional[int] = None,
        binary: Optional[str] = None,
    ):
        self.runner: Runner = runner or run_process
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._binary = binary

    # -- configuration ----------------------------------------------------------

    @property
    def timeout(self) -> float:
        if self._timeout is not None:
            return self._timeout
        raw = os.environ.get(TIMEOUT_ENV_VAR, "").strip()
        return float(raw) if raw else DEFAULT_TIMEOUT_SEC

    @property
    def max_attempts(self) -> int:
        if self._max_attempts is not None:
            return self._max_attempts
        raw = os.environ.get(MAX_ATTEMPTS_ENV_VAR, "").strip()
        return int(raw) if raw else DEFAULT_MAX_ATTEMPTS

    def find_binary(self) -> str:
        """Absolute path of the CLI, or AgentCLINotFoundError naming it."""
        candidates = []
        if self._binary:
            candidates.append(self._binary)
        if self.binary_env_var and os.environ.get(self.binary_env_var):
            candidates.append(os.environ[self.binary_env_var])
        candidates.append(self.binary_name)
        candidates += [os.path.expanduser(p) for p in self.extra_binary_paths]
        for candidate in candidates:
            found = shutil.which(candidate)
            if found:
                return found
        hint = f" or set {self.binary_env_var}" if self.binary_env_var else ""
        raise AgentCLINotFoundError(
            f"The {self.name!r} backend needs the `{self.binary_name}` CLI, which "
            f"was not found on PATH{hint}. Install it and log in, or choose "
            "another backend with --backend / PAPER_ORCHESTRA_BACKEND."
        )

    def resolve_model(self, model: Optional[str]) -> Optional[str]:
        """None for the CLI's default model; the name unchanged otherwise.

        Raises AgentCLIFatalError for a name of another provider's model.
        """
        if model is None or model.strip() in ("", "default"):
            return None
        if self.foreign_model_pattern and re.match(
            self.foreign_model_pattern, model.strip(), re.IGNORECASE
        ):
            raise AgentCLIFatalError(
                f"The {self.name!r} backend was asked for model {model!r}, which "
                f"is not a model this CLI runs. Set the models for the "
                f"{self.name!r} backend in your configuration (use 'default' for "
                "the CLI's own default model)."
            )
        return model

    def clean_env(self, env: Dict[str, str]) -> Dict[str, str]:
        return env

    def build_env(self, workdir: str) -> Dict[str, str]:
        env = self.clean_env(dict(os.environ))
        env["PWD"] = workdir
        return env

    # -- prompt assembly -----------------------------------------------------------------

    def build_system(self, request: LLMRequest) -> str:
        if request.system:
            return AGENT_FRAMING + "\n\n" + request.system
        return AGENT_FRAMING

    def materialize(self, request: LLMRequest, workdir: str) -> List[Attachment]:
        attachments = []
        file_index = 0
        for part in request.parts:
            if not part.is_file:
                continue
            file_index += 1
            attachments.append(self._write_part(part, workdir, file_index))
        return attachments

    def _write_part(self, part: Part, workdir: str, index: int) -> Attachment:
        data = part.read_bytes()
        if part.path:
            stem, ext = os.path.splitext(os.path.basename(part.path))
        else:
            stem, ext = f"{part.kind}", ""
        ext = ext.lower()
        if part.kind == "pdf":
            ext = ".pdf"
        elif ext not in _IMAGE_EXTS:
            ext = (
                _IMAGE_EXT_BY_MIME.get((part.mime_type or "").lower())
                or _image_ext_from_bytes(data[:16])
                or ".png"
            )
        name = f"{index:02d}_{_safe_stem(stem)}{ext}"
        with open(os.path.join(workdir, name), "wb") as fh:
            fh.write(data)
        attachment = Attachment(part=part, name=name, kind=part.kind)
        if part.kind == "pdf" and not self.native_pdf:
            self._render_pdf(attachment, workdir)
        return attachment

    def _render_pdf(self, attachment: Attachment, workdir: str) -> None:
        """Page images (for figures and layout) and extracted text (for exact
        wording and long PDFs) for CLIs whose models cannot read PDFs."""
        import pymupdf  # core dependency; imported here to keep import light

        stem = os.path.splitext(attachment.name)[0]
        with pymupdf.open(os.path.join(workdir, attachment.name)) as doc:
            attachment.page_count = doc.page_count
            texts = []
            for i, page in enumerate(doc):
                texts.append(f"--- page {i + 1} ---\n{page.get_text()}")
                if i < PDF_MAX_RENDERED_PAGES:
                    image_name = f"{stem}_page{i + 1:02d}.png"
                    page.get_pixmap(dpi=PDF_RENDER_DPI).save(
                        os.path.join(workdir, image_name)
                    )
                    attachment.page_images.append(image_name)
        attachment.text_name = f"{stem}.txt"
        with open(
            os.path.join(workdir, attachment.text_name), "w", encoding="utf-8"
        ) as fh:
            fh.write("\n".join(texts))

    def describe_attachment(self, attachment: Attachment) -> str:
        if attachment.kind == "image":
            return (
                f"[Attached image: ./{attachment.name} - look at this image file; "
                "it is part of the request at this point.]"
            )
        if self.native_pdf:
            return (
                f"[Attached PDF: ./{attachment.name} - read this PDF file; it is "
                "part of the request at this point.]"
            )
        pages = ", ".join(f"./{p}" for p in attachment.page_images)
        skipped = ""
        if attachment.page_count and attachment.page_count > len(
            attachment.page_images
        ):
            skipped = (
                f" Only the first {len(attachment.page_images)} of "
                f"{attachment.page_count} pages are rendered; use the text for the rest."
            )
        return (
            f"[Attached PDF: ./{attachment.name} ({attachment.page_count} pages). "
            f"Its pages are rendered as images: {pages}. Its extracted text is in "
            f"./{attachment.text_name}. Look at the page images for figures, tables "
            f"and layout, and read the text file for exact wording.{skipped} It is "
            "part of the request at this point.]"
        )

    def build_prompt(
        self,
        request: LLMRequest,
        attachments: List[Attachment],
        repair: Optional[tuple] = None,
    ) -> str:
        pieces = []
        files = iter(attachments)
        for part in request.parts:
            if part.is_file:
                pieces.append(self.describe_attachment(next(files)))
            elif part.text is not None:
                pieces.append(part.text)
        prompt = "\n\n".join(pieces)
        if repair is not None:
            previous, error = repair
            prompt += REPAIR_TEMPLATE.format(error=error, previous=previous)
        return prompt

    # -- subclass hooks ---------------------------------------------------------------------

    def prepare(self, ctx: CallContext) -> None:
        """Writes per-call config files (into ctx.workdir or ctx.ctldir)."""

    def build_invocation(self, ctx: CallContext, binary: str) -> Invocation:
        raise NotImplementedError

    def parse_output(self, result: ProcessResult, ctx: CallContext) -> CallOutcome:
        """Returns the final answer, or raises a classified error."""
        raise NotImplementedError

    def after_call(
        self, ctx: CallContext, outcome: Optional[CallOutcome], binary: str
    ) -> None:
        """Best-effort cleanup of CLI-side state (e.g. stored sessions)."""

    # -- one CLI run ------------------------------------------------------------------------

    def run_once(
        self,
        request: LLMRequest,
        model: Optional[str],
        binary: str,
        repair: Optional[tuple] = None,
    ) -> str:
        """Runs one fresh agent session and returns its final text."""
        with call_slot():
            workdir = os.path.realpath(tempfile.mkdtemp(prefix=f"po-{self.name}-"))
            ctldir = os.path.realpath(tempfile.mkdtemp(prefix=f"po-{self.name}-ctl-"))
            outcome = None
            ctx = None
            try:
                attachments = self.materialize(request, workdir)
                ctx = CallContext(
                    request=request,
                    model=model,
                    workdir=workdir,
                    ctldir=ctldir,
                    prompt=self.build_prompt(request, attachments, repair),
                    system=self.build_system(request),
                    attachments=attachments,
                    timeout=self.timeout,
                )
                self.prepare(ctx)
                invocation = self.build_invocation(ctx, binary)
                result = self.runner(
                    invocation.argv,
                    cwd=workdir,
                    env=invocation.env,
                    stdin=invocation.stdin,
                    timeout=ctx.timeout,
                )
                if result.returncode == 127 and not result.stdout.strip():
                    # The shell convention for "command not found", e.g. a
                    # wrapper script whose real binary is missing.
                    raise AgentCLINotFoundError(
                        f"The {self.name!r} backend could not start `{binary}` "
                        f"(exit code 127): {result.stderr.strip()[-300:]}"
                    )
                if result.timed_out:
                    raise AgentCLIError(
                        f"{self.name} timed out after {ctx.timeout:.0f}s "
                        f"(set {TIMEOUT_ENV_VAR} to change the limit)."
                    )
                outcome = self.parse_output(result, ctx)
                if outcome.text is None or not outcome.text.strip():
                    raise AgentCLIError(
                        f"{self.name} returned no answer text (exit code "
                        f"{result.returncode}). stderr: {result.stderr.strip()[-500:]}"
                    )
                return outcome.text
            finally:
                if ctx is not None:
                    try:
                        self.after_call(ctx, outcome, binary)
                    except Exception as e:  # never mask the real result
                        print(f"Warning: {self.name} cleanup failed: {e}")
                if os.environ.get(KEEP_WORKDIR_ENV_VAR) != "1":
                    shutil.rmtree(workdir, ignore_errors=True)
                    shutil.rmtree(ctldir, ignore_errors=True)

    # -- Backend protocol -----------------------------------------------------------------------

    def generate(self, request: LLMRequest, model: str) -> Dict[str, Any]:
        resolved_model = self.resolve_model(model)
        missing = request.required_capabilities() - set(self.capabilities)
        if missing:
            raise CapabilityError(
                f"The {self.name!r} backend does not support {', '.join(sorted(missing))}."
            )
        binary = self.find_binary()

        def attempt():
            raw = self.run_once(request, resolved_model, binary)
            try:
                return parse_response(raw, request, self.default_parser)
            except Exception as error:
                print(
                    f"Warning: {self.name} answer could not be parsed "
                    f"({parse_error_message(error)[:200]}). Asking once more."
                )
                repair = (raw, parse_error_message(error))
                raw = self.run_once(request, resolved_model, binary, repair=repair)
                return parse_response(raw, request, self.default_parser)

        max_attempts = max(1, min(request.max_retries, self.max_attempts))
        result = call_with_retries(
            attempt,
            max_retries=max_attempts,
            base_interval_sec=request.base_interval_sec,
            failure_message=lambda i, e: (
                f"Warning: {self.name} call (model={model or 'default'}) failed on "
                f"attempt {i + 1} of {max_attempts}. Error: {str(e)[:1000]}"
            ),
            is_fatal=lambda e: isinstance(
                e, (AgentCLIFatalError, AgentCLINotFoundError, CapabilityError)
            ),
            fatal_message=f"{self.name}: not retrying (configuration or login problem).",
        )
        if result is None:
            return {"raw_response": None, "parsed_response": None}
        return result

    def generate_image(self, request: ImageRequest, model: str) -> Optional[str]:
        raise CapabilityError(f"The {self.name!r} backend cannot generate images.")
