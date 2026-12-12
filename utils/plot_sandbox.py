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

"""Running model-written figure code (matplotlib, or LaTeX/TikZ) out of process.

What this does:

* Every run gets a fresh scratch directory as its working directory, removed
  afterwards. Only the expected output file is read back, after checking it
  is a real image (or PDF) of sane size; anything else the code writes,
  inside or outside the scratch directory, is never copied anywhere.
* The child gets an allowlisted environment: no API keys, tokens, proxies or
  ``PYTHON*`` variables from the parent. ``HOME`` and ``TMPDIR`` point into
  the scratch directory, matplotlib uses the Agg backend and a private
  ``MPLCONFIGDIR``.
* Python runs as ``python -s -P`` (no user site-packages, no script directory
  on ``sys.path``). ``-I`` would also work, but it ignores ``PYTHONHASHSEED``,
  which is set to 0 here so that output does not depend on hash order.
* No stdin; stdout and stderr are captured and truncated.
* A wall-clock timeout kills the whole process group (child processes the
  code started included).
* POSIX resource limits are set in the child before the code runs: CPU
  seconds, size of any file written, no core dumps, and (on Linux) address
  space. macOS does not enforce RLIMIT_AS, so memory is not capped there.
* Rendering is deterministic: Python's ``random`` and NumPy's global RNG are
  seeded, ``SOURCE_DATE_EPOCH`` is fixed, and LaTeX runs with
  ``FORCE_SOURCE_DATE``. A resumed run then renders identical bytes and its
  critic calls hit the call cache.
* LaTeX runs with ``-no-shell-escape`` and kpathsea's paranoid file access
  (``openin_any=p``, ``openout_any=p``: no reading or writing of dot files or
  files above the working directory by absolute or ``..`` paths).

On top of this, an OS-level sandbox (``utils.os_sandbox``: ``sandbox-exec``
on macOS, ``bwrap`` on Linux) is used when available, per ``[plotting]
sandbox``. The levels:

* ``process`` (everything above, nothing more): the code runs as the same
  user, can read any file that user can read (Python code; LaTeX is limited
  as above), can write files outside the scratch directory, and has full
  network access. It keeps secrets out of the child's environment and stops
  accidents; it does not stop deliberate misuse.
* OS sandbox (``auto`` when available, or ``os``): additionally no network,
  no writes outside the scratch directory, and no reads outside the scratch
  directory, the Python and TeX installations and system libraries, fonts
  and time-zone data, so the user's home directory, keys, credential stores
  and the repository's ``.env`` are out of reach. It does not protect against
  a kernel exploit or a sandbox escape, and on macOS the child can still
  learn whether paths above the allowed ones exist.
"""

import base64
import io
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

from utils import os_sandbox

DEFAULT_TIMEOUT_SEC = 120
OUTPUT_TAIL_CHARS = 4000
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_SIDE_PX = 20000
MIN_IMAGE_SIDE_PX = 16
MAX_FILE_BYTES = 200 * 1024 * 1024  # RLIMIT_FSIZE
LINUX_ADDRESS_SPACE_BYTES = 4 * 1024 * 1024 * 1024  # RLIMIT_AS (Linux only)
FIXED_SOURCE_DATE_EPOCH = "0"

# Variables copied from the parent environment if set (everything else is
# dropped). Locale only; no credentials can be among them.
_INHERITED_VARS = ("LANG", "LC_ALL", "LC_CTYPE")

# Run inside the child: apply resource limits, then exec the real program.
_LIMITS_LAUNCHER = """
import os, sys
try:
    import resource
    cpu, fsize, aspace = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    def cap(kind, value):
        try:
            soft, hard = resource.getrlimit(kind)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(kind, (value, hard))
        except (ValueError, OSError):
            pass
    cap(resource.RLIMIT_CPU, cpu)
    cap(resource.RLIMIT_FSIZE, fsize)
    cap(resource.RLIMIT_CORE, 0)
    if aspace > 0:
        cap(resource.RLIMIT_AS, aspace)
except ImportError:
    pass
os.execv(sys.argv[4], sys.argv[4:])
"""

# The matplotlib runner: seeds RNGs, runs the user code, saves the current
# figure (as the original in-process worker did: JPEG, 300 dpi, tight box;
# optionally also a PDF).
_MPL_RUNNER = r"""
import random, runpy, sys, traceback
random.seed(0)
try:
    import numpy
    numpy.random.seed(0)
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.close("all")
plt.rcdefaults()
plt.show = lambda *a, **k: None
# The figure is saved after the code runs: code that saves and closes its
# own figure would otherwise leave nothing to save.
import matplotlib.figure as _mfig
_save_plt, _save_fig, _close = plt.savefig, _mfig.Figure.savefig, plt.close
plt.savefig = lambda *a, **k: None
_mfig.Figure.savefig = lambda self, *a, **k: None
plt.close = lambda *a, **k: None
try:
    runpy.run_path("figure_code.py", run_name="__main__")
except SystemExit:
    pass
except BaseException:
    traceback.print_exc()
    sys.exit(1)
plt.savefig, _mfig.Figure.savefig, plt.close = _save_plt, _save_fig, _close
if not plt.get_fignums():
    print("The code ran but created no matplotlib figure.", file=sys.stderr)
    sys.exit(3)
plt.savefig("output.jpg", format="jpeg", bbox_inches="tight", dpi=300)
if "--pdf" in sys.argv:
    # TrueType (Type 42) fonts, embedded and subset: venues reject Type 3.
    plt.rcParams["pdf.fonttype"] = 42
    plt.savefig("output.pdf", format="pdf", bbox_inches="tight")
plt.close("all")
"""


@dataclass
class SandboxRun:
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float
    isolation: str = "process"


@dataclass
class RenderResult:
    """A rendered figure, or why there is none."""

    image_b64: Optional[str] = None  # JPEG raster (what the critic sees)
    pdf_bytes: Optional[bytes] = None  # vector version, when produced
    error: Optional[str] = None  # for the model: what went wrong
    source: Optional[str] = None  # the code that was run
    seconds: float = 0.0
    isolation: str = "process"  # "sandbox-exec", "bwrap" or "process"
    # Measured at print size after rendering (utils.figure_metrics); a
    # rendering with defects is usable but should be fixed.
    defects: List[str] = field(default_factory=list)
    metrics: Optional[object] = None

    @property
    def ok(self) -> bool:
        return self.image_b64 is not None

    @property
    def problem(self) -> Optional[str]:
        """What to tell the model: the error, or the measured defects."""
        if self.error:
            return self.error
        if self.defects:
            return "The code rendered, but: " + " ".join(self.defects)
        return None


def _tail(text: str, limit: int = OUTPUT_TAIL_CHARS) -> str:
    text = text or ""
    return text if len(text) <= limit else "...[truncated]...\n" + text[-limit:]


_used_lock = threading.Lock()
_used_isolation: Set[str] = set()


def reset_used_isolation() -> None:
    with _used_lock:
        _used_isolation.clear()


def used_isolation() -> List[str]:
    """The isolation kinds used since the last reset (for the stage log)."""
    with _used_lock:
        return sorted(_used_isolation)


def configured_isolation_level() -> str:
    from utils.config import active_config

    return active_config().sandbox_level()


def sandbox_env(scratch: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The child's whole environment (an allowlist, not a copy minus secrets)."""
    home = os.path.join(scratch, "home")
    tmp = os.path.join(scratch, "tmp")
    mpl = os.path.join(scratch, "mplconfig")
    for d in (home, tmp, mpl):
        os.makedirs(d, exist_ok=True)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": home,
        "TMPDIR": tmp,
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": mpl,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
        # The pipeline pins this per run; otherwise a fixed value.
        "SOURCE_DATE_EPOCH": os.environ.get(
            "SOURCE_DATE_EPOCH", FIXED_SOURCE_DATE_EPOCH
        ),
    }
    for name in _INHERITED_VARS:
        if os.environ.get(name):
            env[name] = os.environ[name]
    env.update(extra or {})
    return env


def run_sandboxed(
    argv: Sequence[str],
    *,
    cwd: str,
    env: Dict[str, str],
    timeout: float = DEFAULT_TIMEOUT_SEC,
    isolation: str = "process",
    read_paths: Iterable[str] = (),
) -> SandboxRun:
    """Runs ``argv`` (argv[0] an absolute path) with resource limits, no
    stdin, captured output, in its own process group, killed at ``timeout``.

    ``isolation``: "process", or an OS sandbox kind from
    ``os_sandbox.resolve_isolation`` ("sandbox-exec", "bwrap"), which then
    allows reads of the Python installation, ``read_paths`` and ``cwd`` (the
    scratch directory, also the only writable place).
    """
    aspace = LINUX_ADDRESS_SPACE_BYTES if sys.platform.startswith("linux") else 0
    launcher = [
        sys.executable,
        "-s",
        "-P",
        "-c",
        _LIMITS_LAUNCHER,
        str(int(timeout) + 5),
        str(MAX_FILE_BYTES),
        str(aspace),
        *argv,
    ]
    launcher = os_sandbox.wrap(
        launcher,
        isolation,
        cwd,
        [*os_sandbox.python_read_paths(), *read_paths],
    )
    with _used_lock:
        _used_isolation.add(isolation)
    started = time.monotonic()
    proc = subprocess.Popen(
        launcher,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        timed_out = True
    return SandboxRun(
        returncode=proc.returncode,
        stdout=_tail(out),
        stderr=_tail(err),
        timed_out=timed_out,
        seconds=time.monotonic() - started,
        isolation=isolation,
    )


def _scratch(prefix: str) -> str:
    # The real path: sandbox profiles match resolved paths (/var is a
    # symlink to /private/var on macOS).
    return os.path.realpath(tempfile.mkdtemp(prefix=prefix))


# --- output checks -----------------------------------------------------------


def check_image(path: str) -> bytes:
    """The file's bytes if it is a real raster image of sane size, else raises."""
    if not os.path.isfile(path):
        raise ValueError("no output image was produced")
    size = os.path.getsize(path)
    if size == 0 or size > MAX_IMAGE_BYTES:
        raise ValueError(f"output image has an unreasonable size ({size} bytes)")
    from PIL import Image

    with open(path, "rb") as f:
        data = f.read()
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
    except Exception as e:
        raise ValueError(f"output is not a valid image: {e}") from e
    if not (
        MIN_IMAGE_SIDE_PX <= width <= MAX_IMAGE_SIDE_PX
        and MIN_IMAGE_SIDE_PX <= height <= MAX_IMAGE_SIDE_PX
    ):
        raise ValueError(f"output image has unreasonable dimensions {width}x{height}")
    return data


def check_pdf(path: str) -> bytes:
    if not os.path.isfile(path):
        raise ValueError("no output PDF was produced")
    size = os.path.getsize(path)
    if size == 0 or size > MAX_IMAGE_BYTES:
        raise ValueError(f"output PDF has an unreasonable size ({size} bytes)")
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(b"%PDF-"):
        raise ValueError("output is not a PDF")
    return data


def pdf_to_jpeg(pdf_bytes: bytes, dpi: int = 200) -> bytes:
    """First page of a PDF as a JPEG (the raster the critic looks at)."""
    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        if doc.page_count < 1:
            raise ValueError("the PDF has no pages")
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("jpeg")


# --- code extraction -----------------------------------------------------------------


def extract_code(answer: str, languages: Sequence[str]) -> str:
    """The first fenced code block in one of ``languages`` (e.g. ```python),
    else the first fenced block of any kind, else the whole answer."""
    text = answer or ""
    for lang in languages:
        match = re.search(rf"```{lang}[ \t]*\n?(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
    match = re.search(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


# --- matplotlib ----------------------------------------------------------------------


def run_matplotlib(
    code: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    want_pdf: bool = False,
    isolation: Optional[str] = None,
) -> RenderResult:
    """Runs matplotlib code in the sandbox; returns the current figure.

    ``isolation``: "auto", "os" or "process"; None = [plotting] sandbox.
    """
    kind = os_sandbox.resolve_isolation(isolation or configured_isolation_level())
    scratch = _scratch("po-plot-")
    try:
        with open(os.path.join(scratch, "figure_code.py"), "w", encoding="utf-8") as f:
            f.write(code)
        with open(os.path.join(scratch, "runner.py"), "w", encoding="utf-8") as f:
            f.write(_MPL_RUNNER)
        argv = [sys.executable, "-s", "-P", "runner.py"] + (
            ["--pdf"] if want_pdf else []
        )
        run = run_sandboxed(
            argv,
            cwd=scratch,
            env=sandbox_env(scratch),
            timeout=timeout,
            isolation=kind,
        )
        if run.timed_out:
            return RenderResult(
                error=f"The code did not finish within {timeout:.0f} seconds and "
                "was stopped.",
                source=code,
                seconds=run.seconds,
                isolation=kind,
            )
        if run.returncode != 0:
            detail = run.stderr.strip() or run.stdout.strip() or "no output"
            if run.returncode is not None and run.returncode < 0:
                detail = f"killed by signal {-run.returncode}. {detail}"
            return RenderResult(
                error=f"The code failed:\n{detail}",
                source=code,
                seconds=run.seconds,
                isolation=kind,
            )
        try:
            image = check_image(os.path.join(scratch, "output.jpg"))
            pdf = check_pdf(os.path.join(scratch, "output.pdf")) if want_pdf else None
        except ValueError as e:
            return RenderResult(
                error=str(e), source=code, seconds=run.seconds, isolation=kind
            )
        return RenderResult(
            image_b64=base64.b64encode(image).decode("utf-8"),
            pdf_bytes=pdf,
            source=code,
            seconds=run.seconds,
            isolation=kind,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# --- LaTeX / TikZ ----------------------------------------------------------------------

TIKZ_PREAMBLE = r"""\documentclass[tikz,border=6pt]{standalone}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc,shapes.geometric,shapes.misc,decorations.pathreplacing}
\usepackage{amsmath,amssymb}
"""


def tikz_document(code: str) -> str:
    """A compilable standalone document from a full document or a body."""
    if "\\documentclass" in code:
        return code
    body = code
    if "\\begin{tikzpicture}" not in body:
        body = "\\begin{tikzpicture}\n" + body + "\n\\end{tikzpicture}"
    return TIKZ_PREAMBLE + "\\begin{document}\n" + body + "\n\\end{document}\n"


def latex_log_tail(log: str, limit: int = 3000) -> str:
    """The error lines of a LaTeX log ("! ..." and a few lines after), or its tail."""
    lines = (log or "").splitlines()
    picked = []
    for i, line in enumerate(lines):
        if line.startswith("!"):
            picked.extend(lines[i : i + 4])
    text = "\n".join(picked) if picked else "\n".join(lines[-40:])
    return _tail(text, limit)


def find_pdflatex() -> Optional[str]:
    return shutil.which("pdflatex")


def run_tikz(
    code: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    isolation: Optional[str] = None,
) -> RenderResult:
    """Compiles a TikZ picture with pdflatex in the sandbox; PDF plus JPEG.

    ``isolation``: "auto", "os" or "process"; None = [plotting] sandbox.
    """
    pdflatex = find_pdflatex()
    if pdflatex is None:
        return RenderResult(error="pdflatex is not installed.", source=code)
    kind = os_sandbox.resolve_isolation(isolation or configured_isolation_level())
    document = tikz_document(code)
    scratch = _scratch("po-tikz-")

    def result(**kw):
        return RenderResult(source=document, isolation=kind, **kw)

    try:
        with open(os.path.join(scratch, "diagram.tex"), "w", encoding="utf-8") as f:
            f.write(document)
        env = sandbox_env(
            scratch,
            {
                "PATH": os.path.dirname(pdflatex) + ":/usr/bin:/bin",
                "openin_any": "p",
                "openout_any": "p",
                "shell_escape": "f",
                "FORCE_SOURCE_DATE": "1",
            },
        )
        argv = [
            pdflatex,
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "diagram.tex",
        ]
        run = run_sandboxed(
            argv,
            cwd=scratch,
            env=env,
            timeout=timeout,
            isolation=kind,
            read_paths=os_sandbox.tex_read_paths(pdflatex),
        )
        if run.timed_out:
            return result(
                error=f"pdflatex did not finish within {timeout:.0f} seconds.",
                seconds=run.seconds,
            )
        log_path = os.path.join(scratch, "diagram.log")
        log = ""
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8", errors="replace") as f:
                log = f.read()
        if run.returncode != 0:
            return result(
                error="LaTeX compilation failed:\n"
                + (latex_log_tail(log) or run.stderr.strip() or run.stdout.strip()),
                seconds=run.seconds,
            )
        try:
            pdf = check_pdf(os.path.join(scratch, "diagram.pdf"))
            jpeg = pdf_to_jpeg(pdf)
            jpeg_path = os.path.join(scratch, "preview.jpg")
            with open(jpeg_path, "wb") as f:
                f.write(jpeg)
            check_image(jpeg_path)
        except Exception as e:
            return result(error=str(e), seconds=run.seconds)
        return result(
            image_b64=base64.b64encode(jpeg).decode("utf-8"),
            pdf_bytes=pdf,
            seconds=run.seconds,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# --- preflight ------------------------------------------------------------------------

PREFLIGHT_TIKZ = r"""\documentclass[tikz,border=2pt]{standalone}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc,shapes.geometric,shapes.misc,decorations.pathreplacing}
\usepackage{amsmath,amssymb}
\begin{document}
\begin{tikzpicture}\node[draw] (a) {$x$}; \node[draw, right=of a] (b) {b}; \draw[-{Stealth}] (a) -- (b);\end{tikzpicture}
\end{document}
"""

_preflight_lock = threading.Lock()
_preflight_cache: Dict[str, Optional[str]] = {}


def tikz_preflight(isolation: Optional[str] = None) -> Optional[str]:
    """None if TikZ diagrams can be compiled here, else what is missing.

    Compiles a tiny standalone TikZ document the way diagrams are compiled
    (same sandbox, same packages and libraries); cached per process.
    """
    level = isolation or configured_isolation_level()
    with _preflight_lock:
        if level in _preflight_cache:
            return _preflight_cache[level]
    if find_pdflatex() is None:
        problem = "pdflatex was not found on PATH (install TeX Live or MacTeX)"
    else:
        result = run_tikz(PREFLIGHT_TIKZ, timeout=60, isolation=level)
        if result.ok:
            problem = None
        else:
            missing = re.findall(r"File `([^']+)' not found", result.error or "")
            problem = (
                "missing LaTeX file(s): " + ", ".join(sorted(set(missing)))
                if missing
                else "a test TikZ picture did not compile: "
                + (result.error or "")[-800:]
            )
    with _preflight_lock:
        _preflight_cache[level] = problem
    return problem
